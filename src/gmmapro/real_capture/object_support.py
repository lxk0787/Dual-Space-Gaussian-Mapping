"""Whole/part retrieval and observed support of a frozen native GMMap.

Neither operation fits new Gaussians or merges track identities. Hierarchy is
category-agnostic 2D containment evidence; its use is an explicit query policy.
The support table is a non-exclusive query-time relation to existing occupied
component IDs, not a claim of a complete object mesh or an online mapping run.
"""
from collections import defaultdict
from dataclasses import dataclass, asdict

import numpy as np


@dataclass(frozen=True)
class WholePartConfig:
    containment: float = .9
    minimum_area_ratio: float = 1.5
    maximum_area_ratio: float = 15.
    minimum_coobservations: int = 3
    minimum_view_bins: int = 3
    agreement: float = .75
    position_bin_m: float = .3
    semantic_margin: float = .02
    visibility_conditioned: bool = False
    minimum_comparable_fraction: float = .5

    def __post_init__(self):
        if not (0 < self.containment <= 1 and 0 < self.agreement <= 1
                and self.minimum_area_ratio > 1 and self.maximum_area_ratio >= self.minimum_area_ratio
                and self.minimum_coobservations >= 2 and self.minimum_view_bins >= 2
                and self.position_bin_m > 0 and 0 <= self.semantic_margin <= .1
                and 0 < self.minimum_comparable_fraction <= 1):
            raise ValueError('Invalid whole/part query policy')


class WholePartEvidence:
    """No language, class IDs, GT, or permanent identity rewriting here."""
    def __init__(self, config=WholePartConfig()):
        self.config = config
        self.frames = defaultdict(set)
        self.positive = defaultdict(dict)
        self.comparable = defaultdict(set)
        self.last_frame = -1
        self.lookup = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1)

    def observe(self, frame_id, packed_masks, mask_shape, assignments, camera_position):
        if frame_id <= self.last_frame:
            raise ValueError('Frame order must be unique and increasing')
        self.last_frame = int(frame_id)
        shape = tuple(map(int, mask_shape)); p = np.asarray(packed_masks, np.uint8)
        if len(shape) != 3 or p.shape != (shape[0], (shape[1]*shape[2]+7)//8):
            raise ValueError('Packed mask shape mismatch')
        # Include only real online assignments; no category-based selection.
        entities = [int(r['entity_id']) for r in assignments]
        tracks = [int(r['track_id']) for r in assignments]
        if len(set(entities)) != len(entities) or len(set(tracks)) != len(tracks) or any(e < 1 or e > shape[0] for e in entities):
            raise ValueError('Expected one-to-one cached entity-track assignments')
        area = self.lookup[p].sum(1)
        view = tuple(np.floor(np.asarray(camera_position, float)/self.config.position_bin_m).astype(int))
        if len(view) != 3 or not np.isfinite(camera_position).all():
            raise ValueError('Invalid observation pose')
        for t in tracks:
            self.frames[t].add(int(frame_id))
        # Size gate before bitwise overlap. This retains nested regions rather
        # than rasterizing the small region over its containing parent.
        for child, ci in zip(tracks, np.asarray(entities)-1):
            if not area[ci]:
                continue
            for parent, pi in zip(tracks, np.asarray(entities)-1):
                ratio = area[pi]/area[ci]
                if not self.config.minimum_area_ratio <= ratio <= self.config.maximum_area_ratio:
                    continue
                self.comparable[(child, parent)].add(int(frame_id))
                overlap = int(self.lookup[np.bitwise_and(p[ci], p[pi])].sum())
                if overlap/area[ci] >= self.config.containment:
                    self.positive[(child, parent)][int(frame_id)] = view

    def relations(self, *, include_rejected=False):
        result = []
        for (child, parent), positive in sorted(self.positive.items()):
            co = self.frames[child] & self.frames[parent]
            comparable = self.comparable[(child,parent)]
            # If the proposed parent is itself only a tiny visible fragment,
            # absence of 2D containment is NOT evidence against part-of. Don't
            # count such an occluded view as an observed negative. Require at
            # least half of all co-views to remain genuinely testable.
            denominator = len(comparable) if self.config.visibility_conditioned else len(co)
            fraction = len(positive)/denominator
            views = len(set(positive.values()))
            accepted = (len(co) >= self.config.minimum_coobservations
                        and len(positive) >= self.config.minimum_coobservations
                        and views >= self.config.minimum_view_bins and fraction >= self.config.agreement
                        and (not self.config.visibility_conditioned or len(comparable)/len(co) >= self.config.minimum_comparable_fraction))
            if accepted or include_rejected:
                result.append(dict(child=child, parent=parent, accepted=accepted,
                    containing_frames=sorted(positive), coobservations=len(co), comparable_frames=len(comparable),
                    comparable_fraction=len(comparable)/len(co), agreement=fraction, view_bins=views))
        return result

    def state(self):
        return dict(config=asdict(self.config), relations=self.relations(),
                    candidate_pairs=len(self.positive), accepted_pairs=len(self.relations()),
                    processed_frames=self.last_frame+1,
                    scope='Multi-frame nested-mask relations, NOT an instance merge or proof of semantic part-of')


def whole_object_choice(ranked, relations, *, scope='whole_object', semantic_margin=.02):
    """Near-tied containing parent may replace a part for a WHOLE-object query.

    Must score the parent in its own saved language embedding. Never transfer
    the part's score, fabricate support, or apply the policy to part queries.
    """
    if not ranked or scope not in ('whole_object', 'part', 'region') or not 0 <= semantic_margin <= .1:
        raise ValueError('Invalid retrieval policy')
    top = ranked[0]; index = {int(r['object_id']): r for r in ranked}
    choices = []
    if scope == 'whole_object':
        for relation in relations:
            if relation['accepted'] and int(relation['child']) == int(top['object_id']):
                parent = index.get(int(relation['parent']))
                if parent is not None and parent['cosine'] >= top['cosine']-semantic_margin:
                    choices.append(parent)
    chosen = min(choices, key=lambda r: (-r['cosine'], int(r['object_id']))) if choices else top
    return dict(raw_top1_id=int(top['object_id']), selected_id=int(chosen['object_id']),
                raw_cosine=float(top['cosine']), selected_cosine=float(chosen['cosine']),
                promoted=int(chosen['object_id']) != int(top['object_id']), scope=scope,
                reason='multi-view containing region with near-tied OWN text score' if choices else 'unmodified text top1',
                identities_merged=False)


def lift_mask(mask, depth_m, pose, intrinsics, *, maximum_points=4096):
    """Use only real, sensor-valid depth pixels; no bbox filling or completion."""
    mask, depth = np.asarray(mask, bool), np.asarray(depth_m, float)
    if mask.shape != depth.shape or maximum_points < 1:
        raise ValueError('Mask/depth shape or sampling budget')
    rc = np.argwhere(mask & np.isfinite(depth) & (depth > .2) & (depth <= 12.))
    if len(rc) > maximum_points:
        rc = rc[np.linspace(0, len(rc)-1, maximum_points).astype(int)]
    z = depth[rc[:,0], rc[:,1]]; k = np.asarray(intrinsics, float); t = np.asarray(pose, float)
    xyz = np.column_stack(((rc[:,1]-k[0,2])*z/k[0,0], (rc[:,0]-k[1,2])*z/k[1,1], z))
    return xyz @ t[:3,:3].T+t[:3,3], rc


class ObservedNativeSupport:
    """Observed mask evidence -> EXISTING occupied support, independent of text.

    This diagnoses a sparse identity readout separately from geometric coverage.
    Free rows are rejected before indexing. No per-Gaussian embedding is stored.
    """
    def __init__(self, geometry, *, engine='native', minimum_views=2):
        from gmmapro.outdoor.field_support import GeometrySnapshot, EllipsoidSupportIndex
        free = np.asarray(geometry['is_free'], bool)
        select = np.flatnonzero(~free)
        select = select[np.argsort(geometry['component_ids'][select], kind='stable')]
        self.ids = np.asarray(geometry['component_ids'])[select]
        self.means = np.asarray(geometry['means'])[select]
        self.covariances = np.asarray(geometry['covariances'])[select]
        if minimum_views < 2:
            raise ValueError('At least two actual observations required')
        self.minimum_views = minimum_views
        self.index = EllipsoidSupportIndex(GeometrySnapshot(0, self.ids, self.means, self.covariances),
            sigma=3., regularizer=1e-5, minimum_likelihood=1e-4, engine=engine, threads=4)
        self.mass = defaultdict(float); self.views = defaultdict(set); self.frames = set(); self.coverage = []

    def observe(self, frame_id, points):
        if int(frame_id) in self.frames:
            raise ValueError('Duplicate observation cannot inflate support')
        self.frames.add(int(frame_id)); points = np.asarray(points, float).reshape(-1, 3)
        result = self.index.query(points, gradients=False)
        weights, _ = result.normalized()
        columns = result.columns
        totals = np.bincount(columns, weights=weights, minlength=len(self.ids))
        # Same .05 component evidence gate used by the frozen causal graph.
        for i in np.flatnonzero(totals >= .05):
            self.mass[int(i)] += float(totals[i]); self.views[int(i)].add(int(frame_id))
        covered3 = np.diff(result.indptr) > 0
        good2 = result.likelihood >= np.exp(-2.)
        covered2 = np.bincount(result.rows[good2], minlength=len(points)) > 0
        self.coverage.append(dict(frame_id=int(frame_id), points=len(points),
            covered_2sigma=int(covered2.sum()), covered_3sigma=int(covered3.sum())))

    def result(self):
        rows = np.array(sorted(i for i in self.mass if len(self.views[i]) >= self.minimum_views), int)
        views = [sorted(self.views[int(i)]) for i in rows]
        return dict(component_ids=self.ids[rows], means=self.means[rows], covariances=self.covariances[rows],
                    weights=np.asarray([self.mass[int(i)] for i in rows]),
                    view_counts=np.asarray([len(v) for v in views], np.int32),
                    view_indptr=np.r_[0,np.cumsum([len(v) for v in views])].astype(np.int64),
                    view_frame_ids=np.asarray([fid for v in views for fid in v],np.int32))

    def reset(self):
        self.mass.clear(); self.views.clear(); self.frames.clear(); self.coverage.clear()
