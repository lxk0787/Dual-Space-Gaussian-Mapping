"""Dataset-independent metric kernel for frozen outdoor query packets.

Adapters must construct the same sensor/GT-only query packet for EVERY method.
This does not relabel existing results as a unified benchmark, construct GT,
or claim that retrospective snapshots are causal online predictions.
"""
from dataclasses import dataclass, asdict
import hashlib
import json

import numpy as np
from scipy.optimize import linear_sum_assignment

from .semantic_kitti import _confusion, semantic_metrics_from_confusion, SurfaceScanProjector
from .instance_partition import instance_iou_matrix, instance_partition_diagnostics


# A separate, disclosed common-ontology diagnostic. NEVER replace the full
# native taxonomy table with this intersection (parking/trunk/etc disappear).
COMMON_CLASS_NAMES = ("road", "sidewalk", "building", "fence", "pole", "traffic-sign",
                      "vegetation", "terrain", "car", "truck", "person", "bicycle", "motorcycle")
COMMON_TAXONOMY = {i+1:name for i,name in enumerate(COMMON_CLASS_NAMES)}
COMMON_RAW_IDS = {
    "kitti360": (7,8,11,13,17,20,21,22,26,27,24,33,32),
    "semantickitti": (40,48,50,51,80,81,70,72,10,18,30,11,15),
}


def common_semantic_ids(raw, dataset):
    """Map BOTH predictions and GT identically; unsupported prediction is 0.

    Static/dynamic filtering is independent. Humans riding bicycles or
    motorcycles are not relabeled as the vehicles themselves.
    """
    if dataset not in COMMON_RAW_IDS:
        raise ValueError("unsupported common-taxonomy dataset")
    raw = np.asarray(raw)
    if raw.dtype.kind not in "iu" or np.any(raw < 0):
        raise ValueError("nonnegative integer raw semantic IDs required")
    out = np.zeros(raw.shape,np.uint8)
    mapping = {source:index+1 for index,source in enumerate(COMMON_RAW_IDS[dataset])}
    if dataset == "semantickitti":
        mapping.update({252:9,258:10,254:11})  # moving car/truck/person, all-return diagnostic
    for source,target in mapping.items():
        out[raw == source] = target
    return out


@dataclass(frozen=True)
class OutdoorCommonProtocol:
    name: str = "outdoor-observed-static-development-v1"
    max_projection_distance_m: float = 0.5
    range_edges_m: tuple = (0., 10., 20., 40., 80.)
    minimum_instance_points: int = 50
    temporal_mode: str = "causal"

    def __post_init__(self):
        edges = np.asarray(self.range_edges_m, dtype=float)
        if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
                or edges[0] != 0 or np.any(np.diff(edges) <= 0)):
            raise ValueError("finite increasing range edges starting at zero required")
        if not np.isfinite(self.max_projection_distance_m) or self.max_projection_distance_m <= 0:
            raise ValueError("positive finite projection tolerance required")
        if type(self.minimum_instance_points) is not int or self.minimum_instance_points < 1:
            raise ValueError("positive instance support threshold required")
        if self.temporal_mode not in ("causal", "retrospective"):
            raise ValueError("explicit temporal mode required")


def _array_digest(arrays):
    h = hashlib.sha256()
    for name, array in sorted(arrays.items()):
        array = np.ascontiguousarray(array)
        h.update(json.dumps([name, array.dtype.str, array.shape]).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def evaluate_query_packet(*, query_xyz, ranges_m, gt_semantic, gt_instance,
                          observed_mask, static_mask, prediction_semantic,
                          prediction_instance, taxonomy, thing_ids, dataset,
                          sequence, frame_id, snapshot_last_frame,
                          protocol=OutdoorCommonProtocol()):
    """Score already aligned outputs; IDs are sequence-scoped, never GT matched.

    ``ranges_m`` is sensor Euclidean range, not camera z. ``observed_mask``
    includes occlusion/depth consistency and is generated once using sensor
    inputs only, not each method's depth or successful predictions. Static GT
    filtering is evaluator-only and must be explicit in the dataset adapter.
    Projection must be performed upstream at the SAME query coordinates and
    tolerance. This kernel cannot attest the origin of supplied masks/poses.
    """
    if (type(frame_id) is not int or type(snapshot_last_frame) is not int
            or frame_id < 0 or snapshot_last_frame < 0):
        raise ValueError("nonnegative integer selected-frame IDs required")
    if protocol.temporal_mode == "causal" and snapshot_last_frame > frame_id:
        raise ValueError("future snapshot cannot enter causal evaluation")
    classes = tuple(sorted(taxonomy))
    if not classes or any(type(c) is not int or c <= 0 for c in classes):
        raise ValueError("explicit positive taxonomy IDs required; zero is unknown")
    if not set(thing_ids).issubset(classes):
        raise ValueError("thing IDs outside frozen taxonomy")
    arrays = {k: np.asarray(v) for k,v in dict(
        query_xyz=query_xyz, ranges_m=ranges_m, gt_semantic=gt_semantic,
        gt_instance=gt_instance, observed_mask=observed_mask, static_mask=static_mask,
        prediction_semantic=prediction_semantic, prediction_instance=prediction_instance).items()}
    n = len(arrays["query_xyz"])
    if arrays["query_xyz"].shape != (n,3) or any(a.shape != (n,) for k,a in arrays.items() if k != "query_xyz"):
        raise ValueError("query packet arrays must align without dropping unknown predictions")
    for k in ("observed_mask", "static_mask"):
        if arrays[k].dtype.kind != "b":
            raise ValueError("explicit boolean query masks required")
    for k in ("query_xyz", "ranges_m"):
        if not np.isfinite(arrays[k]).all():
            raise ValueError("nonfinite query coordinates or ranges")
    if np.any(arrays["ranges_m"] < 0):
        raise ValueError("negative sensor range")
    for k in ("gt_semantic", "gt_instance", "prediction_semantic", "prediction_instance"):
        if arrays[k].dtype.kind not in "iu" or np.any(arrays[k] < 0) or np.any(arrays[k] > np.iinfo(np.uint32).max):
            raise ValueError("nonnegative uint32-compatible labels required")
    support = (arrays["observed_mask"] & arrays["static_mask"]
               & np.isin(arrays["gt_semantic"], classes))

    def score(mask):
        if not np.any(mask):
            return {"status": "no_eligible_queries", "evaluated_points": 0,
                    "semantic": None, "instance": None}
        pred, gt = arrays["prediction_semantic"][mask], arrays["gt_semantic"][mask]
        sem = semantic_metrics_from_confusion(_confusion(pred,gt,classes), class_count=len(classes))
        sem["miou_fixed_taxonomy"] = float(np.mean(sem["class_iou"]))
        sem["miou_gt_present_diagnostic"] = sem.pop("miou")
        sem["unknown_prediction_fraction"] = float(np.mean(~np.isin(pred,classes)))
        target_ids = np.where(np.isin(gt,thing_ids), arrays["gt_instance"][mask], 0)
        # Category-agnostic: a wrong class must not hide a predicted object FP.
        predicted_ids = arrays["prediction_instance"][mask]
        ins = instance_partition_diagnostics(target_ids,predicted_ids,
                minimum_region_vertices=protocol.minimum_instance_points)
        ids, _, overlaps = instance_iou_matrix(target_ids,predicted_ids,protocol.minimum_instance_points)
        rows, columns = linear_sum_assignment(-overlaps)
        ins["matched_instance_miou"] = float(overlaps[rows,columns].sum()/len(ids)) if len(ids) else None
        return {"status": "complete", "evaluated_points": int(mask.sum()), "semantic": sem, "instance": ins}

    edges = protocol.range_edges_m
    scopes = {"all": support & (arrays["ranges_m"] <= edges[-1])}
    for index, (low,high) in enumerate(zip(edges,edges[1:])):
        upper = arrays["ranges_m"] <= high if index == len(edges)-2 else arrays["ranges_m"] < high
        scopes[f"{low:g}-{high:g}m"] = support & (arrays["ranges_m"] >= low) & upper
    gt_packet = {k:v for k,v in arrays.items() if not k.startswith("prediction_")}
    return {"schema": "outdoor-common-query-metrics-v1", "dataset": dataset, "sequence": sequence,
            "frame_id": frame_id, "snapshot_last_frame": snapshot_last_frame,
            "protocol": asdict(protocol), "taxonomy": taxonomy, "thing_ids": list(thing_ids),
            "query_packet_sha256": _array_digest(gt_packet),
            "prediction_sha256": _array_digest({k:v for k,v in arrays.items() if k.startswith("prediction_")}),
            "prediction_alignment": "external_aligned_labels_not_verified_by_kernel",
            "scopes": {name:score(mask) for name,mask in scopes.items()},
            "ranked_ap_evaluated": False,
            "note": "F1 is not AP; native dataset AP/PQ and real-time resources remain separate contracts"}


def evaluate_surface_packet(*, surface_xyz, surface_semantic, surface_instance, **packet):
    """One common nearest-surface adapter, with unknown outside fixed radius."""
    return CommonSurfaceEvaluator(surface_xyz, surface_semantic, surface_instance).evaluate(**packet)


def _validate_surface(surface_xyz, surface_semantic, surface_instance):
    xyz = np.asarray(surface_xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("finite Nx3 surface required")
    for labels in (surface_semantic, surface_instance):
        labels = np.asarray(labels)
        if (labels.shape != (len(xyz),) or labels.dtype.kind not in "iu"
                or np.any(labels < 0) or np.any(labels > np.iinfo(np.uint32).max)):
            raise ValueError("aligned nonnegative surface IDs required")
    if np.any(np.asarray(surface_semantic) > np.iinfo(np.uint16).max):
        raise ValueError("semantic IDs exceed projector contract")


class CommonSurfaceEvaluator:
    """Own one immutable snapshot/index for repeated per-frame query packets."""

    def __init__(self, xyz, semantic, instance):
        _validate_surface(xyz, semantic, instance)
        arrays = {key: np.array(value, copy=True) for key, value in
                  dict(xyz=xyz, semantic=semantic, instance=instance).items()}
        for array in arrays.values(): array.setflags(write=False)
        self.surface_sha256 = _array_digest(arrays)
        self.surface_points = len(arrays["xyz"])
        self.projector = SurfaceScanProjector(arrays["xyz"], arrays["semantic"], arrays["instance"])
        self._query_key = None
        self._aligned = None

    def evaluate(self, *, semantic_mapping=None, **packet):
        protocol = packet.get("protocol", OutdoorCommonProtocol())
        # Radius and ontology sensitivity must not redo the same NN search.
        # Content-keyed rather than pointer-keyed: caller mutation cannot yield
        # a stale alignment. Cache holds only the most recent query frame.
        query_key = _array_digest({"xyz": packet["query_xyz"]})
        if query_key != self._query_key:
            self._aligned = self.projector.project(packet["query_xyz"], max_distance_m=np.inf,
                return_full_precision_distance=True)
            self._query_key = query_key
        sem, inst, distance = self._aligned
        accepted = distance <= protocol.max_projection_distance_m
        sem = np.where(accepted, sem, 0)
        inst = np.where(accepted, inst, 0)
        if semantic_mapping is not None: sem = np.asarray(semantic_mapping(sem),dtype=np.uint16)
        result = evaluate_query_packet(prediction_semantic=sem, prediction_instance=inst, **packet)
        result["prediction_alignment"] = {"rule": "nearest_surface", "k": 1,
                                          "radius_m": protocol.max_projection_distance_m}
        result["projection"] = {"surface_points": self.surface_points,
                                "queries_within_radius": int(np.count_nonzero(distance <= protocol.max_projection_distance_m)),
                                "surface_sha256": self.surface_sha256}
        return result


def assert_comparable(first, second):
    """Refuse paired deltas for different query masks, ontology or timing mode."""
    for key in ("schema", "dataset", "sequence", "frame_id", "snapshot_last_frame",
                "protocol", "taxonomy", "thing_ids", "query_packet_sha256", "prediction_alignment"):
        if first[key] != second[key]:
            raise ValueError(f"incomparable evaluation packets: {key}")
