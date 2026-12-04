"""Bounded world-coordinate evidence with reversible recent-frame receipts.

No language, classes or mutable tracker enter this module. Modes are support
units, not new object IDs. Native geometry remains the authoritative owner.
"""
from dataclasses import dataclass, field, asdict
import copy
import json

import numpy as np


@dataclass(frozen=True)
class FieldConfig:
    stage: str = 'F'
    object_query_policy: str = 'legacy'
    support_sigma: float = 3.
    covariance_regularizer: float = 1e-5
    minimum_likelihood: float = 1e-4
    top_k: int = 4
    max_modes: int = 4
    journal_frames: int = 8
    independent_views: int = 3
    maximum_view_receipts: int = 16
    translation_m: float = .75
    rotation_degrees: float = 15.
    cell_m: float = .5
    mode_floor_m: float = .2
    mode_sigma: float = 2.5
    mode_distance_m: float = 1.25
    mode_hellinger: float = .65
    mode_min_separation_m: float = .2
    support_points: int = 32
    support_radius_m: float = .5
    optimization_iterations: int = 3
    backtracks: int = 3
    optimizer_step: float = 1.
    ridge: float = .001
    complexity_penalty: float = .001
    activation_gain: float = .01
    override_confidence: float = .6
    override_margin: float = .1
    diffusion_lambda: float = .1
    diffusion_neighbors: int = 8
    diffusion_iterations: int = 3
    diffusion_radius_m: float = 1.25
    normal_cosine: float = .8
    plane_gap_m: float = .35
    rgb_sigma: float = .15
    unary_floor: float = .001
    erosion_pixels: int = 1
    depth_noise_m: float = .2
    depth_noise_relative: float = .01
    unknown_support: float = 1e-4
    device: str = 'cpu'
    support_engine: str = 'scipy'
    support_threads: int = 4
    maximum_support_pairs: int = 8000000
    query_chunk_points: int = 65536
    publication_stride: int = 50
    observation_consistency: bool = False
    consistency_metric: str = 'wasserstein'
    consistency_history_frames: int = 6
    consistency_max_patches: int = 512
    consistency_min_points: int = 6
    consistency_min_views: int = 2
    consistency_overlap_min: float = .8
    consistency_weight_floor: float = .5
    consistency_translation_m: float = .1
    consistency_rotation_degrees: float = 3.

    def __post_init__(self):
        if self.stage not in ('Q', 'R', 'F', 'D', 'O', 'S'):
            raise ValueError('unregistered field stage')
        for key, value in asdict(self).items():
            if key in ('stage', 'device','support_engine','object_query_policy','consistency_metric'):
                continue
            if not np.isfinite(value) or value < 0:
                raise ValueError('invalid field parameter: ' + key)
        for key in ('top_k', 'max_modes', 'journal_frames', 'independent_views', 'maximum_view_receipts', 'support_points',
                    'optimization_iterations', 'backtracks', 'diffusion_neighbors', 'publication_stride','support_threads','maximum_support_pairs','query_chunk_points'):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError('positive integer field budget required: ' + key)
        for key in ('support_sigma', 'covariance_regularizer', 'cell_m', 'mode_floor_m',
                    'mode_sigma', 'mode_distance_m', 'support_radius_m', 'unary_floor', 'rgb_sigma', 'unknown_support'):
            if getattr(self, key) <= 0:
                raise ValueError('positive field scale required: ' + key)
        if self.independent_views < 3 or self.top_k > 4 or self.max_modes > 4:
            raise ValueError('v1 requires >=3 views and budgets <=4; new budgets need new version')
        if self.maximum_view_receipts < self.independent_views:
            raise ValueError('view receipt capacity below activation requirement')
        if self.support_engine not in ('scipy','native'):raise ValueError('unregistered support engine')
        if self.support_engine=='native' and self.device!='cpu':
            raise ValueError('native support engine is CPU; do not label it as CUDA timing')
        if self.object_query_policy not in ('legacy','unified_causal'):
            raise ValueError('unregistered object query policy')
        if self.object_query_policy=='unified_causal' and (self.stage!='R' or self.support_engine!='native'):
            raise ValueError('unified_causal requires frozen R evidence and native CPU support')
        for key in ('consistency_history_frames', 'consistency_max_patches', 'consistency_min_points', 'consistency_min_views'):
            if not isinstance(getattr(self, key), int) or getattr(self, key) < 1:
                raise ValueError('positive integer consistency budget required: '+key)
        if not 0 < self.consistency_overlap_min <= 1 or not 0 < self.consistency_weight_floor <= 1:
            raise ValueError('consistency fractions must be in (0,1]')
        if (self.consistency_min_views > self.consistency_history_frames or self.consistency_min_points < 3
                or min(self.consistency_translation_m, self.consistency_rotation_degrees) <= 0):
            raise ValueError('invalid independent-view consistency settings')
        if not isinstance(self.observation_consistency, bool):
            raise ValueError('observation_consistency must be boolean')
        if self.consistency_metric not in ('wasserstein','common_depth'):
            raise ValueError('unregistered consistency metric')
        if self.observation_consistency and (self.stage != 'R' or self.depth_noise_m <= 0):
            raise ValueError('consistency v1 requires R stage and positive depth-noise scale')

    @classmethod
    def from_mapping(cls, value):
        unknown = set(value) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError('unknown field config keys: ' + str(sorted(unknown)))
        return cls(**value)


@dataclass
class Moment:
    weight: float = 0.
    total: np.ndarray = field(default_factory=lambda: np.zeros(3))
    outer: np.ndarray = field(default_factory=lambda: np.zeros((3, 3)))
    color: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def add(self, other, scale=1.):
        self.weight += scale * other.weight
        self.total += scale * other.total
        self.outer += scale * other.outer
        self.color += scale * other.color


@dataclass
class Mode:
    mode_id: int
    parent: int
    committed: dict = field(default_factory=dict)
    pending: dict = field(default_factory=dict)
    supports: dict = field(default_factory=dict)
    views: set = field(default_factory=set)
    active: bool = False
    committed_views: dict = field(default_factory=dict)

    def moments(self):
        result = copy.deepcopy(self.committed)
        for frame in sorted(self.pending):
            for entity, moment in self.pending[frame].items():
                result.setdefault(entity, Moment()).add(moment)
        return result

    def geometry(self, floor):
        total = Moment()
        for m in self.moments().values():
            total.add(m)
        mean = total.total / max(total.weight, 1e-12)
        cov = total.outer / max(total.weight, 1e-12) - np.outer(mean, mean)
        val, vec = np.linalg.eigh((cov + cov.T) * .5)
        cov = (vec * np.maximum(val, floor ** 2)) @ vec.T
        color = total.color / max(total.weight, 1e-12)
        return mean, cov, total.weight, color


class EvidenceLedger:
    def __init__(self, config=FieldConfig()):
        self.config = config
        self.modes = {}
        self.parents = {}
        self.next_id = 1
        self.latest_frame = -1
        self.frames = []
        self.poses = []
        self.frame_modes = {}
        self.revision = 0
        self.counters = dict(created=0, activated=0, rolled_back=0, removed=0,
                             lineage_migrations=0, discarded_mass=0., overflow_mass=0., observations=0)

    def view_key(self, pose):
        pose = np.asarray(pose, np.float64)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError('finite rigid pose required')
        if self.poses:
            previous=np.asarray(self.poses)
            angle=np.degrees(np.arccos(np.clip((np.einsum('nij,ij->n',previous[:,:3,:3],pose[:3,:3])-1)*.5,-1,1)))
            same=(np.linalg.norm(previous[:,:3,3]-pose[:3,3],axis=1)<self.config.translation_m)&(angle<self.config.rotation_degrees)
            if np.any(same):return int(np.flatnonzero(same)[0])
        self.poses.append(pose.copy())
        return len(self.poses) - 1

    def _drop(self, mid, reason):
        mode = self.modes.pop(mid)
        self.parents[mode.parent].discard(mid)
        if not self.parents[mode.parent]:
            del self.parents[mode.parent]
        self.counters['discarded_mass'] += sum(m.weight for m in mode.moments().values())
        self.counters[reason] += 1

    def migrate(self, events, snapshot):
        live = {int(cid): i for i, cid in enumerate(snapshot.ids)}
        touched = set()
        for op, target, sources in events:
            if op in (2, 'remove', 'Remove'):
                for source in sources:
                    for mid in sorted(self.parents.get(int(source), ())):
                        self._drop(mid, 'removed')
            elif op in (1, 'fuse', 'Fuse'):
                for source in sorted(set(map(int, sources)) - {int(target)}):
                    for mid in sorted(self.parents.pop(source, ())):
                        self.modes[mid].parent = int(target)
                        self.parents.setdefault(int(target), set()).add(mid)
                        self.counters['lineage_migrations'] += 1
                touched.add(int(target))
        for parent in sorted(touched):
            ids = sorted(self.parents.get(parent, ()))
            if parent not in live:
                for mid in ids:
                    self._drop(mid, 'removed')
                continue
            index = live[parent]
            inv = np.linalg.inv(snapshot.covariances[index] + np.eye(3) * self.config.covariance_regularizer)
            for mid in ids:
                mean = self.modes[mid].geometry(self.config.mode_floor_m)[0]
                d = mean - snapshot.means[index]
                if d @ inv @ d > self.config.support_sigma ** 2:
                    self._drop(mid, 'rolled_back')
                else:
                    # Local coordinates are recomputed from world moments; no
                    # old affine coefficients are carried through native fusion.
                    self.modes[mid].active = False
            ordered = sorted(self.parents.get(parent, ()), key=lambda mid: (-self.modes[mid].geometry(self.config.mode_floor_m)[2], mid))
            for mid in ordered[self.config.max_modes:]:
                self._drop(mid, 'rolled_back')
            # Fusion cannot multiply the parent's sparse identity budget.
            totals={}
            for mid in self.parents.get(parent,()):
                for e,m in self.modes[mid].moments().items():totals[e]=totals.get(e,0.)+m.weight
            keep=set(sorted(totals,key=lambda e:(-totals[e],e))[:self.config.top_k])
            for mid in list(self.parents.get(parent,())):
                mode=self.modes[mid]
                for e,m in mode.moments().items():
                    if e not in keep:self.counters['discarded_mass']+=m.weight
                mode.committed={e:m for e,m in mode.committed.items() if e in keep}
                mode.committed_views={e:v for e,v in mode.committed_views.items() if e in keep}
                mode.pending={f:{e:m for e,m in row.items() if e in keep} for f,row in mode.pending.items()}
                for row in mode.supports.values():
                    indices=[i for i,e in enumerate(row['entities']) if e in keep]
                    for k in ('points','entities','colors','point_views','weights'):
                        if k in row:row[k]=[row[k][i] for i in indices]
                if not mode.moments():self._drop(mid,'rolled_back')
        self.revision += 1

    def observe(self, frame, pose, parents, points, entities, weights, colors, *, occupied_ids):
        if frame <= self.latest_frame:
            raise ValueError('field evidence frames must strictly increase')
        parents, entities = np.asarray(parents, np.uint64), np.asarray(entities, np.int64)
        points, weights, colors = np.asarray(points, float), np.asarray(weights, float), np.asarray(colors, float)
        if not (len(parents) == len(points) == len(entities) == len(weights) == len(colors)):
            raise ValueError('aligned field observations required')
        if not np.isfinite(points).all() or not np.isfinite(weights).all() or not np.isfinite(colors).all() or np.any(weights < 0) or np.any(entities < 0):
            raise ValueError('invalid field observation')
        if not set(map(int, parents)) <= set(map(int, occupied_ids)):
            raise ValueError('free or unknown Gaussian cannot carry instance evidence')
        view = self.view_key(pose)
        # Group by parent, region and world ownership cell, not per pixel.
        cells=np.floor(points/self.config.cell_m).astype(np.int64)
        keys=np.rec.fromarrays([parents,entities,cells[:,0],cells[:,1],cells[:,2]],names='parent,entity,x,y,z')
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        order = np.argsort(inverse, kind='stable'); offsets = np.r_[0, np.cumsum(np.bincount(inverse, minlength=len(unique)))]
        touched = set()
        geometry_cache={}
        parent_entities={}
        for k, (parent, entity, *_cell) in enumerate(unique):
            sel = order[offsets[k]:offsets[k+1]]
            w = weights[sel]; mass = float(w.sum())
            if mass <= 0 or entity <= 0:
                continue
            if int(parent) not in parent_entities:
                parent_entities[int(parent)]={e for mid in self.parents.get(int(parent),()) for e in self.modes[mid].moments()}
            admitted=parent_entities[int(parent)]
            if int(entity) not in admitted and len(admitted)>=self.config.top_k:
                self.counters['overflow_mass']+=mass
                continue
            xyz = points[sel]; mean = (w[:, None] * xyz).sum(0) / mass
            candidates = []
            for mid in sorted(self.parents.get(int(parent), ())):
                mode = self.modes[mid]
                if mid not in geometry_cache:geometry_cache[mid]=mode.geometry(self.config.mode_floor_m)
                old, cov, _, _ = geometry_cache[mid]
                delta = mean - old
                mahal = float(delta @ np.linalg.solve(cov, delta))
                observation_cov=np.einsum('n,ni,nj->ij',w,xyz-mean,xyz-mean)/mass+np.eye(3)*self.config.mode_floor_m**2
                joint=.5*(cov+observation_cov)
                log_coefficient=.25*(np.linalg.slogdet(cov)[1]+np.linalg.slogdet(observation_cov)[1])-.5*np.linalg.slogdet(joint)[1]-.125*float(delta@np.linalg.solve(joint,delta))
                hellinger=np.sqrt(max(0.,1.-np.exp(min(0.,log_coefficient))))
                compatible=(mahal<=self.config.mode_sigma**2 and hellinger<=self.config.mode_hellinger)
                if np.linalg.norm(delta) <= self.config.mode_distance_m and (compatible or np.linalg.norm(delta)<self.config.mode_min_separation_m):
                    candidates.append((mahal, mid))
            if candidates:
                mid = min(candidates)[1]
            elif len(self.parents.get(int(parent), ())) < self.config.max_modes:
                mid = self.next_id; self.next_id += 1
                self.modes[mid] = Mode(mid, int(parent))
                self.parents.setdefault(int(parent), set()).add(mid)
                self.counters['created'] += 1
            else:
                self.counters['overflow_mass'] += mass
                continue
            mode = self.modes[mid]; touched.add(mid)
            existing = mode.moments()
            if entity not in existing and len(existing) >= self.config.top_k:
                self.counters['overflow_mass'] += mass
                continue
            # Cap repeated observation of this mode/object within a view. A
            # novel view, not repeated adjacent frames, grants new evidence.
            seen = sum(m.weight for f, row in mode.pending.items() for e, m in row.items()
                       if e == int(entity) and mode.supports.get(f, {}).get('view') == view)
            seen += mode.committed_views.get(int(entity),{}).get(view,0.)
            known_views = set(mode.committed_views.get(int(entity), {}))
            known_views.update(mode.supports[f]['view'] for f,row in mode.pending.items() if int(entity) in row)
            if view not in known_views and len(known_views) >= self.config.maximum_view_receipts:
                self.counters['overflow_mass'] += mass
                continue
            factor = min(1., max(0., 1. - seen) / mass)
            if factor <= 0:
                continue
            w = w * factor; mass = float(w.sum())
            moment = Moment(mass, (w[:, None] * xyz).sum(0),
                            np.einsum('n,ni,nj->ij', w, xyz, xyz), (w[:, None] * colors[sel]).sum(0))
            mode.pending.setdefault(int(frame), {}).setdefault(int(entity), Moment()).add(moment)
            admitted.add(int(entity))
            self.frame_modes.setdefault(int(frame), set()).add(mid)
            geometry_cache.pop(mid, None)
            support = mode.supports.setdefault(int(frame), dict(view=view, points=[], entities=[], colors=[], point_views=[], weights=[]))
            # Deterministic bounded geometric sample. This is not a language feature.
            support['points'].append(mean.tolist()); support['entities'].append(int(entity)); support['colors'].append((w[:, None] * colors[sel]).sum(0).tolist())
            support['point_views'].append(view)
            support['weights'].append(mass)
            if len(support['points']) > self.config.support_points:
                for name in ('points', 'entities', 'colors', 'point_views', 'weights'):
                    support[name] = support[name][:self.config.support_points]
            if len(mode.views)<16:mode.views.add(view)
            self.counters['observations'] += 1
        self.latest_frame = int(frame); self.frames.append(int(frame))
        while len(self.frames) > self.config.journal_frames:
            old = self.frames.pop(0)
            for mid in self.frame_modes.pop(old, ()):
                if mid not in self.modes:
                    continue
                mode = self.modes[mid]
                for entity, moment in mode.pending.pop(old, {}).items():
                    mode.committed.setdefault(entity, Moment()).add(moment)
                    key=mode.supports[old]['view']
                    caps=mode.committed_views.setdefault(entity,{})
                    # First independent views suffice for activation; retain
                    # capped receipt keys for exact repeated-view saturation.
                    caps[key]=caps.get(key,0.)+moment.weight
                old_support = mode.supports.pop(old, None)
                if old_support:
                    # Compact persistent observed support, bounded per mode.
                    base = mode.supports.setdefault(-1, dict(view=-1, points=[], entities=[], colors=[], point_views=[], weights=[]))
                    # Keep deterministic, view-stratified historical support.
                    combined = {key:base[key] + old_support[key] for key in ('points','entities','colors','point_views','weights')}
                    order = sorted(range(len(combined['points'])), key=lambda i:(combined['point_views'][i],i))
                    selected = []
                    groups = {}
                    for i in order:groups.setdefault(combined['point_views'][i],[]).append(i)
                    while groups and len(selected)<self.config.support_points:
                        for key in sorted(list(groups)):
                            selected.append(groups[key].pop(0))
                            if not groups[key]:del groups[key]
                            if len(selected)==self.config.support_points:break
                    for key in combined:base[key]=[combined[key][i] for i in selected]
        self.revision += 1
        return touched

    def rollback(self, frame):
        if frame not in self.frames:
            raise ValueError('rollback outside retained field journal')
        for mid in self.frame_modes.pop(frame, ()):
            if mid not in self.modes:
                continue
            mode = self.modes[mid]
            mode.pending.pop(frame, None); mode.supports.pop(frame, None)
            mode.active = False
            # View admission is reconstructed from retained support; committed
            # views are conservative (may delay reactivation, never fabricate one).
            mode.views = set(v for row in mode.committed_views.values() for v in row)
            mode.views.update(s['view'] for f,s in mode.supports.items() if f>=0)
            mode.views=set(sorted(mode.views)[:16])
            if not mode.moments():
                self._drop(mid, 'rolled_back')
        self.frames.remove(frame)
        self.counters['rolled_back'] += 1
        self.revision += 1

    def statistics(self):
        return dict(self.counters, modes=len(self.modes), active=sum(m.active for m in self.modes.values()),
                    tentative=sum(not m.active for m in self.modes.values()), parents=len(self.parents),
                    retained_frames=len(self.frames), latest_frame=self.latest_frame)

    def state(self):
        def moment(m):
            return dict(weight=m.weight, total=m.total.tolist(), outer=m.outer.tolist(), color=m.color.tolist())
        return dict(schema='field_evidence_v1', config=asdict(self.config), next_id=self.next_id,
                    latest_frame=self.latest_frame, frames=self.frames, poses=[p.tolist() for p in self.poses],
                    counters=self.counters, revision=self.revision, modes=[dict(mode_id=m.mode_id, parent=m.parent,
                    committed={str(e):moment(v) for e,v in m.committed.items()},
                    pending={str(f):{str(e):moment(v) for e,v in r.items()} for f,r in m.pending.items()},
                    supports={str(f):v for f,v in m.supports.items()}, views=sorted(m.views), active=m.active,
                    committed_views={str(e):{str(v):w for v,w in caps.items()} for e,caps in m.committed_views.items()}) for _,m in sorted(self.modes.items())])

    @classmethod
    def restore(cls, state):
        if state['schema'] != 'field_evidence_v1':
            raise ValueError('incompatible field state')
        obj = cls(FieldConfig.from_mapping(state['config']))
        def moments(values):
            return {int(e): Moment(float(v['weight']), np.array(v['total']), np.array(v['outer']), np.array(v['color'])) for e,v in values.items()}
        for r in state['modes']:
            m = Mode(r['mode_id'], r['parent'], moments(r['committed']),
                     {int(f):moments(v) for f,v in r['pending'].items()},
                     {int(f):v for f,v in r['supports'].items()}, set(r['views']), r['active'],
                     {int(e):{int(v):float(w) for v,w in caps.items()} for e,caps in r.get('committed_views',{}).items()})
            obj.modes[m.mode_id] = m; obj.parents.setdefault(m.parent, set()).add(m.mode_id)
            for f in m.pending:
                obj.frame_modes.setdefault(f, set()).add(m.mode_id)
        for key in ('next_id', 'latest_frame', 'frames', 'counters', 'revision'):
            setattr(obj, key, copy.deepcopy(state[key]))
        obj.poses = [np.array(p) for p in state['poses']]
        return obj
