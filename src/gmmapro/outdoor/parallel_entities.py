"""Geometry/identity mapping without an evaluation vocabulary.

Region vectors live in TrackLanguageBank only. Geometry integrates every valid
depth view; region proposals merely provide reversible identity evidence. This
is logical independence, not a claim of concurrent CUDA execution.
"""
from dataclasses import dataclass
import time
import numpy as np
from scipy.spatial import cKDTree

from .semantic_map import SemanticPrediction, depth_to_world
from .instance_tracks import OutdoorTrackObservation, OutdoorProjectionContext
from .object_language_bank import TrackLanguageObservation
from .proposals import lift_proposal_masks_to_world, rasterize_stable_proposal_entities


@dataclass(frozen=True)
class ParallelEntityConfig:
    maximum_proposals: int = 48
    residual_patch_pixels: int = 112
    minimum_depth_points: int = 3
    maximum_mask_pixels: int = 4096
    language_stride: int = 2
    support_radius_m: float = 1.0
    minimum_track_views: int = 2

    def __post_init__(self):
        if any(getattr(self, name) <= 0 for name in self.__dataclass_fields__):
            raise ValueError('parallel entity budgets and scales must be positive')


def entity_regions(masks, depth, config=ParallelEntityConfig()):
    """Disjoint small-mask-first objects, then residual image-patch regions.

    Residual regions are semantic support, not asserted GT thing instances.
    No class name, class score, or GT is read. No depth pixel is deleted from
    native mapping, including regions below the identity observation budget.
    """
    masks = np.asarray(masks, bool)
    depth = np.asarray(depth)
    if masks.ndim != 3 or masks.shape[1:] != depth.shape:
        raise ValueError('proposal masks and depth must align')
    valid = np.isfinite(depth) & (depth > 0)
    claimed = np.zeros(depth.shape, bool)
    regions = []
    sources = []
    order = sorted(range(len(masks)), key=lambda i: (int(masks[i].sum()), i))
    for i in order:
        mask = masks[i] & ~claimed
        if np.count_nonzero(mask & valid) < config.minimum_depth_points:
            continue
        regions.append(mask)
        sources.append('proposal')
        claimed |= mask
        if len(regions) >= config.maximum_proposals:
            break
    size = config.residual_patch_pixels
    for y in range(0, depth.shape[0], size):
        for x in range(0, depth.shape[1], size):
            mask = np.zeros(depth.shape, bool)
            mask[y:y+size, x:x+size] = ~claimed[y:y+size, x:x+size]
            if np.count_nonzero(mask & valid) >= config.minimum_depth_points:
                regions.append(mask)
                sources.append('residual_patch')
    return (np.asarray(regions, bool).reshape((-1, *depth.shape)), sources)


def query_track_labels(bank, text_features, label_ids, *, stable_language_only=True):
    """Post-map query; neither mutates tracks nor installs labels in the map."""
    text = np.asarray(text_features, np.float32)
    ids = np.asarray(label_ids, np.uint16)
    if text.ndim != 2 or len(ids) != len(text) or not len(ids) or len(set(ids)) != len(ids) or np.any(ids == 0):
        raise ValueError('positive unique labels and aligned text features required')
    if not np.all(np.isfinite(text)) or np.any(np.linalg.norm(text, axis=1) <= 0):
        raise ValueError('text features must be finite and nonzero')
    text = text / np.linalg.norm(text, axis=1, keepdims=True)
    result = {}
    for row in bank.records(stable_only=stable_language_only):
        feature = np.asarray(row['prototype'], np.float32)
        if len(feature) != text.shape[1]:
            raise ValueError('image/text embedding dimensions differ')
        scores = text @ (feature / max(float(np.linalg.norm(feature)), 1e-12))
        # Explicit tie rule independent of input vocabulary ordering.
        winner = min(range(len(ids)), key=lambda j: (-float(scores[j]), int(ids[j])))
        result[int(row['track_id'])] = (int(ids[winner]), float(scores[winner]))
    return result


def reattach_observed_tracks(points, support_points, support_ids, radius=1.0, chunk_size=100000):
    """Bounded observed-support readout; no component survival/view-count gate.

    The caller supplies a prefix-frozen occupied GMM surface and already stable
    tracks. This is a diagnostic alternative to historical parent evidence,
    NOT new tracking, semantic merging or full-map nearest-neighbor filling.
    Unobserved points beyond radius remain zero. Support coreset storage must
    be accounted for; this is not a pure Gaussian-only identity representation.
    """
    points=np.asarray(points,np.float32).reshape(-1,3)
    support_points=np.asarray(support_points,np.float32).reshape(-1,3)
    support_ids=np.asarray(support_ids,np.int64)
    if len(support_ids)!=len(support_points) or np.any(support_ids<=0):
        raise ValueError('positive stable track IDs and aligned support required')
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(support_points)) or radius<=0 or not np.isfinite(radius) or chunk_size<=0:
        raise ValueError('finite spatial support and positive budgets required')
    ids=np.zeros(len(points),np.int64);scores=np.zeros(len(points),np.float32)
    if not len(support_points):return ids,scores
    # Canonical order makes tree construction and exact-tie resolution repeatable.
    order=np.lexsort((support_ids,support_points[:,2],support_points[:,1],support_points[:,0]))
    support_points,support_ids=support_points[order],support_ids[order]
    tree=cKDTree(support_points)
    for begin in range(0,len(points),chunk_size):
        batch=points[begin:begin+chunk_size]
        distance,index=tree.query(batch,k=2,distance_upper_bound=radius)
        keep=np.isfinite(distance[:,0]);picked=index[:,0].copy()
        tied=keep & np.isclose(distance[:,0],distance[:,1],rtol=0,atol=1e-12)
        for i in np.flatnonzero(tied):
            candidates=np.asarray(tree.query_ball_point(batch[i],distance[i,0]+1e-12),np.int64)
            ds=np.linalg.norm(support_points[candidates].astype(np.float64)-batch[i],axis=1)
            choices=candidates[np.isclose(ds,distance[i,0],rtol=0,atol=1e-12)]
            if len(choices):picked[i]=choices[np.argmin(support_ids[choices])]
        ids[begin:begin+len(batch)][keep]=support_ids[picked[keep]]
        scores[begin:begin+len(batch)][keep]=np.exp(-.5*(distance[keep,0]/radius)**2)
    return ids,scores


def decode_local_entities(points, parents, support_rows, support_points, support_ids, radius):
    """Sparse parent hypotheses compete only near observed track support.

    A broad native Gaussian may output several IDs. Equal scores choose the
    smaller stable track ID. No semantic feature or target vocabulary enters.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('support radius must be positive')
    points = np.asarray(points, np.float32).reshape(-1, 3)
    parents = np.asarray(parents, np.uint64).reshape(-1)
    if len(points) != len(parents):
        raise ValueError('points and parent IDs must align')
    support_ids = np.asarray(support_ids, np.int64)
    support_points = np.asarray(support_points, np.float32).reshape(-1, 3)
    if len(support_ids) != len(support_points):
        raise ValueError('track support must align')
    support_order = np.argsort(support_ids, kind='stable')
    sorted_ids = support_ids[support_order]
    boundaries = np.r_[0, 1+np.flatnonzero(sorted_ids[1:] != sorted_ids[:-1]), len(sorted_ids)]
    trees = {int(sorted_ids[a]): cKDTree(support_points[support_order[a:b]])
             for a,b in zip(boundaries[:-1], boundaries[1:]) if b > a}
    candidates = {}
    for parent, track, weight in sorted(support_rows):
        if track in trees and weight > 0:
            candidates.setdefault(int(parent), []).append((int(track), float(weight)))
    result = np.zeros(len(points), np.int64)
    confidence = np.zeros(len(points), np.float32)
    order = np.argsort(parents, kind='stable')
    cuts = np.r_[0, 1+np.flatnonzero(parents[order][1:] != parents[order][:-1]), len(order)]
    for start, end in zip(cuts[:-1], cuts[1:]):
        index = order[start:end]
        if not len(index):
            continue
        best = np.zeros(len(index), np.float64)
        for track, weight in candidates.get(int(parents[index[0]]), ()):
            distance = trees[track].query(points[index], distance_upper_bound=radius)[0]
            score = weight * np.exp(-0.5*(distance / radius)**2)
            improve = score > best
            result[index[improve]] = track
            best[improve] = score[improve]
        confidence[index] = best
    return result, confidence


class ParallelEntityMap:
    """Single backend boundary: sensor -> geometry + tracks + object language."""
    def __init__(self, geometry, tracker, graph, language_bank, encoder, config=ParallelEntityConfig()):
        if not geometry.config.geometry_bounds_from_depth or geometry.config.entity_evidence_cache_policy != 'complete_geometry':
            raise ValueError('independent complete geometry domain required')
        self.geometry, self.tracker, self.graph = geometry, tracker, graph
        self.bank, self.encoder, self.config = language_bank, encoder, config

    def integrate(self, frame, proposal_masks, frame_index):
        if frame.ground_truth_labels is not None:
            raise ValueError('GT is forbidden in the mapping interface')
        clock = time.perf_counter
        start = clock()
        self.geometry.integrate(frame, SemanticPrediction(
            np.zeros(frame.depth_m.shape, np.uint16), np.zeros(frame.depth_m.shape, np.float32)))
        row = {'geometry_s': clock()-start}
        start = clock()
        regions, sources = entity_regions(proposal_masks, frame.depth_m, self.config)
        valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
        lifted = lift_proposal_masks_to_world(regions, valid, depth_to_world(frame),
            maximum_mask_pixels=self.config.maximum_mask_pixels, include_mask_pixels=True)
        assignments = self.tracker.update(frame_index,
            [OutdoorTrackObservation(p.entity_id, p.points_world, p.mask_pixels_rc) for p in lifted],
            OutdoorProjectionContext(frame.intrinsics, frame.world_from_camera, frame.depth_m))
        lookup = {a.entity_id: a.track_id for a in assignments}
        entities = rasterize_stable_proposal_entities(lifted, lookup, frame.depth_m.shape)
        row['tracking_s'] = clock()-start
        start = clock()
        self.graph.migrate_lineage_events(self.geometry.last_occupied_lineage_events())
        evidence, occupied = self.geometry.component_entity_evidence(frame, entities)
        self.graph.update(frame_index, evidence, occupied_component_ids=occupied)
        row['component_evidence_s'] = clock()-start
        start = clock()
        language = []
        if frame_index % self.config.language_stride == 0 and len(regions):
            features, indices = self.encoder.encode_regions(frame.rgb, regions)
            language = [TrackLanguageObservation(lookup[int(i)+1], feature)
                for i, feature in zip(indices, features) if int(i)+1 in lookup]
        self.bank.update_frame(frame_index, language)
        row.update(language_s=clock()-start, regions=len(regions), residual_regions=sources.count('residual_patch'),
            encoded_regions=len(language), assignments=len(assignments))
        return row

    def identity_surface(self):
        xyz, parents = self.geometry.occupied_surface()
        support, tracks, lifecycle = self.tracker.support(minimum_observation_frames=self.config.minimum_track_views)
        rows = self.graph.spatial_support_rows(np.unique(parents), np.unique(tracks))
        identities, confidence = decode_local_entities(xyz, parents, rows, support, tracks, self.config.support_radius_m)
        return dict(xyz=xyz, parent_ids=parents, instance_ids=identities, identity_confidence=confidence), lifecycle

    def observed_identity_surface(self):
        """Query the CURRENT causal prefix without a parent-survival gate.

        Same tracks and native geometry as identity_surface; no future frame,
        text, evaluator label or GT is available to this method.
        """
        xyz, parents = self.geometry.occupied_surface()
        support, tracks, lifecycle = self.tracker.support(minimum_observation_frames=self.config.minimum_track_views)
        identities, confidence = reattach_observed_tracks(xyz, support, tracks, self.config.support_radius_m)
        return dict(xyz=xyz,parent_ids=parents,instance_ids=identities,identity_confidence=confidence),lifecycle

    def query_surface(self, identity_surface, text_features, label_ids, *, stable_language_only=True, supported_only=False):
        table = query_track_labels(self.bank, text_features, label_ids, stable_language_only=stable_language_only)
        identities = identity_surface['instance_ids']
        labels = np.zeros(len(identities), np.uint16)
        confidence = np.zeros(len(identities), np.float32)
        # Group only once; avoid an object x all-surface-points scan.
        keys = np.asarray(sorted(table), np.int64)
        if len(keys):
            index = np.searchsorted(keys, identities)
            valid = (index < len(keys)) & (keys[np.minimum(index, len(keys)-1)] == identities)
            values = np.asarray([table[int(key)][0] for key in keys], np.uint16)
            scores = np.asarray([table[int(key)][1] for key in keys], np.float32)
            labels[valid] = values[index[valid]]
            confidence[valid] = np.clip((scores[index[valid]]+1)/2, 0, 1)  # cosine score, not calibrated probability
        publish = labels>0 if supported_only else np.ones(len(labels),bool)
        return dict(xyz=identity_surface['xyz'][publish], instance_ids=identities[publish], labels=labels[publish], confidence=confidence[publish])
