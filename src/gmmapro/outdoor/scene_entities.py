"""U16: overlapping object fragments, separate context, reversible re-ID.

Inspired by DAAAM's fragment/object separation, NOT a DAAAM reproduction.
Only text-free object vectors inform reconciliation; no evaluation vocabulary.
Native occupied/free geometry is independent. Context is semantic support and
never exported as an object instance. Fragment moments are retained so removing
an alias does not require reconstructing a destroyed language prototype.
"""
from dataclasses import dataclass, replace
import time
import numpy as np
from scipy.spatial import cKDTree

from .instance_tracks import CausalOutdoorInstanceTracker, OutdoorTrackObservation, OutdoorProjectionContext
from .object_language_bank import TrackLanguageObservation
from .parallel_entities import (ParallelEntityMap, ParallelEntityConfig, entity_regions,
                                reattach_observed_tracks, query_track_labels)
from .proposals import lift_proposal_masks_to_world, rasterize_stable_proposal_entities
from .semantic_map import SemanticPrediction, depth_to_world


@dataclass(frozen=True)
class SceneEntityConfig:
    reid_radius_m: float = 8.0
    reid_support_radius_m: float = 0.5
    reid_minimum_overlap: float = 0.5
    reid_minimum_cosine: float = 0.85
    reid_confirmations: int = 2
    reid_maximum_age: int = 100
    reid_maximum_candidates: int = 8
    minimum_view_weight: float = 0.1

    def __post_init__(self):
        for name in self.__dataclass_fields__:
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError('scene entity budgets must be finite and positive')
        if self.reid_minimum_overlap > 1 or self.reid_minimum_cosine > 1 or self.minimum_view_weight > 1:
            raise ValueError('invalid scene entity probability/weight gate')


def overlapping_regions(masks, depth, config):
    """Keep full proposal support. Pixel ownership is decided AFTER tracking."""
    masks = np.asarray(masks, bool)
    valid = np.isfinite(depth) & (depth > 0)
    if masks.ndim != 3 or masks.shape[1:] != depth.shape:
        raise ValueError('unaligned proposals')
    order = sorted(range(len(masks)), key=lambda i: (int(masks[i].sum()), i))
    keep = [i for i in order if np.count_nonzero(masks[i] & valid) >= config.minimum_depth_points]
    objects = masks[keep[:config.maximum_proposals]]
    claimed = objects.any(axis=0) if len(objects) else np.zeros(depth.shape, bool)
    residual_depth = np.where(claimed, 0, depth)
    residual, _ = entity_regions(np.empty((0, *depth.shape), bool), residual_depth, config)
    residual &= ~claimed
    return np.concatenate((objects, residual)), ['proposal']*len(objects)+['residual_patch']*len(residual)


class SceneEntityTracker:
    """Two identity lanes; odd IDs are proposals, even IDs are context.

    Alias edges are reversible. Interval overlap is a conservative cannot-link
    (stricter than co-visibility). Each re-ID edge needs independent observations,
    geometric support AND visual agreement. Broad Gaussian overlap alone cannot
    merge tracks. Reconciliation runs only on the current causal prefix.
    """
    def __init__(self, config, scene_config=SceneEntityConfig()):
        self.config, self.scene_config = config, scene_config
        self.lanes = [CausalOutdoorInstanceTracker(config), CausalOutdoorInstanceTracker(config)]
        self.sources = {}
        self.aliases, self.pending, self.events = {}, {}, []
        self.current_ids = set()
        self._frame = -1

    def root(self, value):
        value = int(value)
        while value in self.aliases:
            value = self.aliases[value]
        return value

    def remap(self, ids):
        ids = np.asarray(ids, np.int64)
        keys, inverse = np.unique(ids, return_inverse=True)
        return np.asarray([self.root(i) for i in keys], np.int64)[inverse].reshape(ids.shape)

    def spatial_records(self):
        return {2*i-1+lane: r for lane, tracker in enumerate(self.lanes)
                for i, r in tracker.spatial_records().items()}

    @staticmethod
    def _interval_conflict(a, b):
        return max(a['first'], b['first']) <= min(a['last'], b['last'])

    def _invalidate_conflicts(self, records, frame):
        # Validate all members, not just roots: transitive bridges must not
        # evade cannot-link. Roll back a conflicting alias group completely.
        groups = {}
        for i in records:
            groups.setdefault(self.root(i), []).append(i)
        for root, members in sorted(groups.items()):
            intervals = sorted((records[i]['first'], records[i]['last']) for i in members)
            conflict = any(b[0] <= a[1] for a, b in zip(intervals[:-1], intervals[1:]))
            if conflict:
                for i in members:
                    if i in self.aliases:
                        self.events.append(dict(frame=frame, event='rollback', source=i,
                                                target=self.aliases.pop(i), reason='interval_cannot_link'))

    def update(self, frame_index, observations, context):
        if frame_index <= self._frame:
            raise ValueError('frames must increase')
        result = []
        for lane, tracker in enumerate(self.lanes):
            selected = [o for o in observations if (self.sources[o.entity_id] != 'proposal') == bool(lane)]
            result.extend(replace(a, track_id=2*a.track_id-1+lane)
                          for a in tracker.update(frame_index, selected, context))
        self._frame = frame_index
        self.current_ids = {a.track_id for a in result}
        self._invalidate_conflicts(self.spatial_records(), frame_index)
        return tuple(sorted(result, key=lambda a: a.entity_id))

    def reconcile(self, bank, frame_index):
        cfg = self.scene_config
        records = self.spatial_records()
        eligible = {i: r for i, r in records.items() if i % 2 and r['views'] >= 2
                    and frame_index-r['last'] <= cfg.reid_maximum_age}
        self.pending = {key: val for key, val in self.pending.items()
                        if frame_index-val[1] <= cfg.reid_maximum_age}
        if not eligible:
            return
        ids = sorted(eligible)
        centers = np.asarray([eligible[i]['points'].mean(axis=0) for i in ids])
        tree = cKDTree(centers)
        features = {i: bank.prototype(i, stable_only=False) for i in ids}
        groups = {}
        for i in records:
            groups.setdefault(self.root(i), []).append(i)
        for current in sorted(self.current_ids & set(eligible)):
            if features[current] is None:
                continue
            record = eligible[current]
            nearby = tree.query_ball_point(record['points'].mean(axis=0), cfg.reid_radius_m)
            candidates = sorted((ids[j] for j in nearby if eligible[ids[j]]['last'] < record['first']),
                                key=lambda i: (float(np.linalg.norm(eligible[i]['points'].mean(axis=0)-record['points'].mean(axis=0))), i))
            accepted = []
            for old in candidates[:cfg.reid_maximum_candidates]:
                source, target = self.root(current), self.root(old)
                if source == target or features[old] is None:
                    continue
                if any(self._interval_conflict(records[a], records[b])
                       for a in groups[source] for b in groups[target]):
                    continue
                x, y = features[current].astype(np.float32), features[old].astype(np.float32)
                cosine = float(x @ y / max(np.linalg.norm(x)*np.linalg.norm(y), 1e-12))
                if cosine < cfg.reid_minimum_cosine:
                    continue
                # Symmetric support prevents a tiny fragment swallowing a wall.
                a, b = record['points'], eligible[old]['points']
                overlap = min(float(np.mean(cKDTree(a).query(b)[0] < cfg.reid_support_radius_m)),
                              float(np.mean(cKDTree(b).query(a)[0] < cfg.reid_support_radius_m)))
                if overlap >= cfg.reid_minimum_overlap:
                    accepted.append((overlap*cosine, old, source, target))
            if not accepted:
                continue
            _, old, source, target = min(accepted, key=lambda r: (-r[0], r[1]))
            key = (current, old)
            count, last = self.pending.get(key, (0, -1))
            if last == frame_index:
                continue
            self.pending[key] = (count+1, frame_index)
            if count+1 >= cfg.reid_confirmations:
                child, parent = max(source, target), min(source, target)
                self.aliases[child] = parent
                groups[parent] = groups[source]+groups[target]
                groups.pop(child)
                self.events.append(dict(frame=frame_index, event='merge', source=child, target=parent))
                self.pending.pop(key)

    def support(self, *, minimum_observation_frames=2):
        xyz, ids, records = [], [], []
        for lane, tracker in enumerate(self.lanes):
            points, keys, lifecycle = tracker.support(minimum_observation_frames=minimum_observation_frames)
            xyz.append(points); ids.append(self.remap(2*keys-1+lane))
            for r in lifecycle['records']:
                key = 2*r['track_id']-1+lane
                records.append(dict(r, track_id=key, object_id=self.root(key), role='context' if lane else 'proposal'))
        return np.concatenate(xyz), np.concatenate(ids), dict(self.statistics(), records=records, events=self.events)

    def fragment_support(self, *, minimum_observation_frames=2):
        xyz, ids = [], []
        for lane, tracker in enumerate(self.lanes):
            points, keys, _ = tracker.support(minimum_observation_frames=minimum_observation_frames)
            xyz.append(points); ids.append(2*keys-1+lane)
        return np.concatenate(xyz), np.concatenate(ids)

    def statistics(self):
        a, b = (t.statistics() for t in self.lanes)
        return dict(tracks_total=a['tracks_total']+b['tracks_total'], proposal_fragments=a['tracks_total'],
                    context_regions=b['tracks_total'], active_aliases=len(self.aliases), pending_aliases=len(self.pending),
                    merges=sum(e['event']=='merge' for e in self.events), rollbacks=sum(e['event']=='rollback' for e in self.events))

    def state(self):
        return dict(aliases=self.aliases, pending=[dict(source=k[0],target=k[1],count=v[0],last=v[1]) for k,v in sorted(self.pending.items())],
                    events=self.events, statistics=self.statistics())


class _QueryBank:
    def __init__(self, bank, tracker):
        self.bank, self.tracker = bank, tracker

    def records(self, *, stable_only=True):
        groups = {}
        for r in self.bank.moment_records():
            if stable_only and self.bank.prototype(r['track_id'], stable_only=True) is None:
                continue
            root = self.tracker.root(r['track_id'])
            # Pool additive FP32 moments, not normalized fragment averages.
            # Fragment moments stay intact so alias rollback is lossless.
            value = np.asarray(r['weighted_sum'], np.float32)
            groups[root] = groups.get(root, 0)+value
        return [dict(track_id=k, prototype=v/max(np.linalg.norm(v),1e-12)) for k,v in sorted(groups.items())]


class SceneEntityMap(ParallelEntityMap):
    """One backend boundary, with a distinct context vs object output contract."""
    def __init__(self, geometry, tracker, graph, language_bank, encoder,
                 config=ParallelEntityConfig(), scene_config=SceneEntityConfig()):
        super().__init__(geometry, tracker, graph, language_bank, encoder, config)
        self.scene_config = scene_config

    def observe_pixel_ownership(self, frame, entities, frame_index):
        """Optional geometric support consumer; legacy U16 intentionally no-op."""

    def integrate(self, frame, proposal_masks, frame_index):
        if frame.ground_truth_labels is not None:
            raise ValueError('GT is forbidden in the mapping interface')
        clock = time.perf_counter
        start = clock()
        self.geometry.integrate(frame, SemanticPrediction(np.zeros(frame.depth_m.shape,np.uint16),np.zeros(frame.depth_m.shape,np.float32)))
        row = dict(geometry_s=clock()-start)
        start = clock()
        regions, sources = overlapping_regions(proposal_masks, frame.depth_m, self.config)
        valid = np.isfinite(frame.depth_m) & (frame.depth_m > 0)
        lifted = lift_proposal_masks_to_world(regions,valid,depth_to_world(frame),maximum_mask_pixels=self.config.maximum_mask_pixels,include_mask_pixels=True)
        self.tracker.sources = {i+1: s for i,s in enumerate(sources)}
        assignments = self.tracker.update(frame_index,[OutdoorTrackObservation(p.entity_id,p.points_world,p.mask_pixels_rc) for p in lifted],
            OutdoorProjectionContext(frame.intrinsics,frame.world_from_camera,frame.depth_m))
        lookup = {a.entity_id:a.track_id for a in assignments}
        entities = rasterize_stable_proposal_entities(lifted,lookup,frame.depth_m.shape)
        row['tracking_s'] = clock()-start
        self.observe_pixel_ownership(frame,entities,frame_index)
        start = clock()
        self.graph.migrate_lineage_events(self.geometry.last_occupied_lineage_events())
        evidence, occupied = self.geometry.component_entity_evidence(frame,entities)
        self.graph.update(frame_index,evidence,occupied_component_ids=occupied)
        row['component_evidence_s'] = clock()-start
        start = clock()
        language = []
        if frame_index % self.config.language_stride == 0 and len(regions):
            features, indices = self.encoder.encode_regions(frame.rgb,regions)
            for i, feature in zip(indices,features):
                i = int(i)
                if i+1 not in lookup:
                    continue
                # Bounded visible area quality; no category/GT/depth-density bias.
                weight = max(self.scene_config.minimum_view_weight,float(np.tanh(regions[i].sum()/3000.)))
                language.append(TrackLanguageObservation(lookup[i+1],feature,weight))
        self.bank.update_frame(frame_index,language)
        row['language_s'] = clock()-start
        start = clock()
        if language:
            self.tracker.reconcile(self.bank,frame_index)
        row.update(reconciliation_s=clock()-start,regions=len(regions),residual_regions=sources.count('residual_patch'),
                   encoded_regions=len(language),assignments=len(assignments),**self.tracker.statistics())
        return row

    def identity_surface(self):
        xyz, parents = self.geometry.occupied_surface()
        support, ids, lifecycle = self.tracker.support(minimum_observation_frames=self.config.minimum_track_views)
        entities, confidence = reattach_observed_tracks(xyz,support,ids,self.config.support_radius_m)
        instances = np.where(entities % 2,entities,0)
        return dict(xyz=xyz,parent_ids=parents,entity_ids=entities,instance_ids=instances,identity_confidence=confidence),lifecycle

    def query_surface(self, identity_surface, text_features, label_ids, **kwargs):
        query_bank = _QueryBank(self.bank,self.tracker)
        table = query_track_labels(query_bank,text_features,label_ids,stable_language_only=False)
        keys = np.asarray(sorted(table),np.int64)
        identities = identity_surface['entity_ids']
        labels = np.zeros(len(identities),np.uint16)
        confidence = np.zeros(len(identities),np.float32)
        if len(keys):
            index = np.searchsorted(keys,identities)
            keep = (index<len(keys)) & (keys[np.minimum(index,len(keys)-1)]==identities)
            labels[keep] = np.asarray([table[k][0] for k in keys],np.uint16)[index[keep]]
            confidence[keep] = np.clip((np.asarray([table[k][1] for k in keys])[index[keep]]+1)/2,0,1)
        # No deletion of unlabeled geometry; identical evaluation query surface.
        return dict(xyz=identity_surface['xyz'],instance_ids=identity_surface['instance_ids'],labels=labels,confidence=confidence)
