"""Shared retrospective static-map diagnostics; NOT either official leaderboard.

All GT operations live in evaluation. No mapper imports this module. Frequency
weighted instance IoU is explicitly a custom size-weighted matched-region metric.
"""
import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment

from .kitti360 import _row_majority
from .instance_partition import instance_iou_matrix, instance_partition_diagnostics
from .semantic_kitti import _confusion, semantic_metrics_from_confusion


class FiveNeighborProjector:
    """One index, independent semantic/ID votes, including unknown as a vote.

    Neighbors beyond radius do not vote. Equal votes choose smallest label.
    Exact kth-distance ties choose canonical coordinate/label/ID order, not
    input ordering. Native instance IDs are not compacted or regenerated.
    """
    def __init__(self, xyz, semantic, instances):
        xyz = np.asarray(xyz, np.float64)
        semantic, instances = np.asarray(semantic), np.asarray(instances)
        if xyz.shape != (len(semantic), 3) or instances.shape != semantic.shape:
            raise ValueError("aligned Nx3/labels/IDs required")
        if not np.isfinite(xyz).all() or np.any(semantic < 0) or np.any(instances < 0):
            raise ValueError("finite coordinates, nonnegative IDs required")
        order = np.lexsort((instances, semantic, xyz[:, 2], xyz[:, 1], xyz[:, 0]))
        self.xyz = xyz[order]
        self.semantic, self.instances = semantic[order], instances[order]
        self.tree = cKDTree(self.xyz) if len(xyz) else None

    def neighbors(self, query):
        query = np.asarray(query, np.float64)
        if query.ndim != 2 or query.shape[1] != 3 or not np.isfinite(query).all():
            raise ValueError("finite Nx3 query required")
        if self.tree is None:
            return np.full((len(query), 5), np.inf), np.zeros((len(query), 5), np.int64)
        distances, ids = self.tree.query(query, k=6, workers=2)
        for row in np.flatnonzero(np.isfinite(distances[:, 4]) & (distances[:, 4] == distances[:, 5])):
            candidates = np.asarray(self.tree.query_ball_point(query[row], np.nextafter(distances[row, 4], np.inf)))
            exact = np.linalg.norm(self.xyz[candidates] - query[row], axis=1)
            chosen = np.lexsort((candidates, exact))[:5]
            ids[row, :5], distances[row, :5] = candidates[chosen], exact[chosen]
        return distances[:, :5], ids[:, :5]

    def decode(self, neighbors, radius):
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("positive finite radius required")
        distances, ids = neighbors
        if self.tree is None:
            return np.zeros(len(ids), np.int64), np.zeros(len(ids), np.uint32)
        valid = distances <= radius
        safe = np.minimum(ids, len(self.xyz) - 1)
        return (_row_majority(self.semantic[safe], valid),
                _row_majority(self.instances[safe], valid))


def static_mask(raw, instances, moving_raw_ids, ever_moving_ids):
    """Do not exclude ID zero globally when any unlabeled moving return exists."""
    return (~np.isin(raw, moving_raw_ids)
            & ~np.isin(instances, [int(i) for i in ever_moving_ids if int(i) > 0]))


def region_metrics(gt, pred, minimum_points=50):
    """One-to-one maximum sum IoU, missed GT=0, GT size weighting.

    FP not directly penalized by matched mIoU: report precision/F1 alongside.
    No GT regions => undefined (None), never silently zero or perfect.
    """
    gt, pred = np.asarray(gt, np.uint32), np.asarray(pred, np.uint32)
    gi, pi, overlaps = instance_iou_matrix(gt, pred, minimum_points)
    matched = np.zeros(len(gi), float)
    if overlaps.size:
        rows, cols = linear_sum_assignment(-overlaps)
        matched[rows] = overlaps[rows, cols]
    areas = np.array([np.count_nonzero(gt == i) for i in gi], np.int64)
    diagnostic = instance_partition_diagnostics(gt, pred, minimum_region_vertices=minimum_points)
    return dict(miou=float(matched.mean()) if len(gi) else None,
        f_miou=float(np.dot(matched, areas) / areas.sum()) if len(gi) else None,
        gt_objects=len(gi), predicted_objects=len(pi), gt_object_points=int(areas.sum()),
        matched_iou_sum=float(matched.sum()), size_weighted_iou_sum=float(np.dot(matched, areas)),
        precision_recall_f1=diagnostic['metrics'],
        fragment_merge=diagnostic['fragmentation_merge'],
        unlabeled_thing_fraction=float(np.mean(pred[gt > 0] == 0)) if np.any(gt > 0) else None)


def score_packet(packet, pred_semantic, pred_instance, taxonomy, things, native_instances=True):
    gt, ranges = packet['gt_semantic'], packet['ranges_m']
    support = packet['observed_mask'] & packet['static_mask'] & np.isin(gt, list(taxonomy))
    scopes = {}
    for name, low, high in [('all', 0, 80), ('0-10m', 0, 10), ('10-20m', 10, 20),
                            ('20-40m', 20, 40), ('40-80m', 40, 80)]:
        mask = support & (ranges >= low) & ((ranges <= high) if high == 80 else (ranges < high))
        g, p = gt[mask], pred_semantic[mask]
        matrix = _confusion(p, g, list(taxonomy))
        sem = semantic_metrics_from_confusion(matrix, class_count=len(taxonomy))
        sem['miou_fixed_taxonomy'] = float(np.mean(sem['class_iou'])) if mask.any() else None
        sem['unlabeled_fraction'] = float(np.mean(~np.isin(p, list(taxonomy)))) if mask.any() else None
        row = dict(points=int(mask.sum()), semantic=sem, instance=None)
        if native_instances:
            gt_ids = np.where(np.isin(g, things), packet['gt_instance'][mask], 0)
            # Restrict candidate instances by their OWN predicted semantic type,
            # never by GT semantic class; support includes all valid stuff too.
            pred_ids = np.where(np.isin(p, things), pred_instance[mask], 0)
            row['instance'] = region_metrics(gt_ids, pred_ids)
            row['instance_by_class'] = {str(c): region_metrics(np.where(g == c, gt_ids, 0),
                np.where(p == c, pred_ids, 0)) for c in things}
        scopes[name] = row
    return scopes


def aggregate_packets(rows, class_count):
    result = {}
    for scope in rows[0]:
        values = [row[scope] for row in rows]
        cm = np.sum([v['semantic']['confusion'] for v in values], axis=0)
        semantic = semantic_metrics_from_confusion(cm, class_count=class_count)
        semantic['miou_fixed_taxonomy'] = float(np.mean(semantic['class_iou']))
        instance_values = [v['instance'] for v in values if v['instance'] is not None]
        instance = None
        if instance_values:
            n = sum(v['gt_objects'] for v in instance_values)
            size = sum(v['gt_object_points'] for v in instance_values)
            instance = dict(miou=sum(v['matched_iou_sum'] for v in instance_values)/n if n else None,
                f_miou=sum(v['size_weighted_iou_sum'] for v in instance_values)/size if size else None,
                gt_object_observations=n, gt_object_points=size,
                predicted_object_observations=sum(v['predicted_objects'] for v in instance_values),
                frame_macro_precision_recall_f1={k: float(np.mean([v['precision_recall_f1'][k] for v in instance_values]))
                    for k in instance_values[0]['precision_recall_f1']},
                frames_with_no_gt=sum(v['gt_objects'] == 0 for v in instance_values))
        result[scope] = dict(points=sum(v['points'] for v in values), semantic=semantic, instance=instance)
    return result
