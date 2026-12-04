"""Hashed, pickle-free causal observation cache. No GT, models or geometry integration."""
from dataclasses import dataclass, fields
import hashlib
import json
from pathlib import Path

import numpy as np

from .field_support import GeometrySnapshot


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + '\n')
    tmp.replace(path)


@dataclass(frozen=True)
class FieldObservation:
    index: int
    frame_id: int
    points: np.ndarray
    entities: np.ndarray
    colors: np.ndarray
    pixel_rc: np.ndarray
    boundary: np.ndarray
    depth: np.ndarray
    pose: np.ndarray
    intrinsics: np.ndarray
    entity_mask: np.ndarray
    native_components: np.ndarray
    native_likelihood: np.ndarray
    native_labels: np.ndarray
    feature_ids: np.ndarray
    features: np.ndarray
    feature_weights: np.ndarray
    feature_fresh: bool
    assignments_json: str

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, np.ndarray):
                a = np.array(value, copy=True)
                if f.name not in ('depth',) and a.dtype.kind == 'f' and not np.isfinite(a).all():
                    raise ValueError('nonfinite field observation ' + f.name)
                a.flags.writeable = False
                object.__setattr__(self, f.name, a)
        n = len(self.points)
        if self.points.shape != (n, 3) or self.colors.shape != (n, 3) or self.pixel_rc.shape != (n, 2):
            raise ValueError('invalid observation shape')
        for name in ('entities', 'boundary', 'native_components', 'native_likelihood', 'native_labels'):
            if getattr(self, name).shape != (n,):
                raise ValueError('unaligned observation ' + name)
        if self.entity_mask.shape != self.depth.shape or self.pose.shape != (4, 4) or self.intrinsics.shape != (3, 3):
            raise ValueError('invalid sensor arrays')
        if self.features.ndim != 2 or len(self.features) != len(self.feature_ids) or len(self.feature_weights) != len(self.feature_ids):
            raise ValueError('invalid object feature records')
        if not self.feature_fresh and len(self.features):
            raise ValueError('stale features cannot become new evidence')

    def arrays(self):
        return {f.name: np.asarray(getattr(self, f.name)) for f in fields(self)}


class ReplayWriter:
    schema = 'outdoor_field_observation_v1'

    def __init__(self, root, provenance, *, disk_budget_bytes=512 << 30):
        self.root = Path(root)
        if (self.root / 'manifest.json').exists():
            raise FileExistsError('use a new immutable replay capture directory')
        self.root.mkdir(parents=True, exist_ok=True)
        self.budget = disk_budget_bytes; self.bytes = 0; self.previous = None
        self.manifest = dict(schema=self.schema, status='recording', provenance=provenance, records=[],
                             disk_budget_bytes=disk_budget_bytes, gt_used=False, failures=[])
        self._publish()

    def _publish(self):
        self.manifest['bytes'] = self.bytes
        atomic_json(self.root / 'manifest.json', self.manifest)

    def append(self, observation, snapshot, lineage):
        if observation.index != len(self.manifest['records']) or snapshot.revision != observation.index:
            raise ValueError('replay indices/revisions must be consecutive')
        previous = self.previous
        if previous is None:
            changed = np.ones(len(snapshot.ids), bool); removed = np.empty(0, np.uint64)
        else:
            where = np.searchsorted(previous.ids, snapshot.ids)
            exists = where < len(previous.ids)
            positions = np.flatnonzero(exists)
            exists[positions] &= previous.ids[where[positions]] == snapshot.ids[positions]
            changed = ~exists
            positions = np.flatnonzero(exists)
            changed[positions] |= np.any(previous.means[where[positions]] != snapshot.means[positions], axis=1)
            changed[positions] |= np.any(previous.covariances[where[positions]] != snapshot.covariances[positions], axis=(1, 2))
            removed = np.setdiff1d(previous.ids, snapshot.ids)
        arrays = observation.arrays()
        arrays.update(geometry_ids=snapshot.ids[changed], geometry_means=snapshot.means[changed],
                      geometry_covariances=snapshot.covariances[changed], geometry_removed=removed,
                      lineage_json=np.asarray(json.dumps(lineage)))
        estimate = sum(a.nbytes for a in arrays.values())
        if self.bytes + estimate > self.budget:
            self.manifest['status'] = 'disk_budget_exceeded'; self._publish()
            raise RuntimeError('replay disk budget exceeded; no silent downsampling')
        path = self.root / f'{observation.index:06d}.npz'
        tmp = path.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **arrays); tmp.replace(path)
        self.bytes += path.stat().st_size
        self.manifest['records'].append(dict(index=observation.index, frame_id=observation.frame_id,
            file=path.name, sha256=digest(path), bytes=path.stat().st_size, geometry_sha256=snapshot.digest(),
            identity_sha256=hashlib.sha256(observation.assignments_json.encode()).hexdigest()))
        self.previous = snapshot
        self._publish()

    def close(self):
        self.manifest['status'] = 'complete'; self._publish()


class ReplayReader:
    def __init__(self, root, *, allow_partial=False, snapshot_engine='arrays'):
        if snapshot_engine not in ('arrays', 'dictionary'):
            raise ValueError('unregistered snapshot reconstruction engine')
        self.snapshot_engine = snapshot_engine
        self.root = Path(root); self.manifest = json.loads((self.root / 'manifest.json').read_text())
        if self.manifest['schema'] != ReplayWriter.schema or self.manifest.get('gt_used') is not False:
            raise ValueError('incompatible or GT-contaminated replay')
        if not allow_partial and self.manifest['status'] != 'complete':
            raise ValueError('incomplete replay')

    def __iter__(self):
        geometry = {}
        snap = None
        names = {f.name for f in fields(FieldObservation)}
        extra = {'geometry_ids', 'geometry_means', 'geometry_covariances', 'geometry_removed', 'lineage_json'}
        for index, rec in enumerate(self.manifest['records']):
            path = self.root / rec['file']
            if path.parent != self.root or rec['index'] != index or digest(path) != rec['sha256']:
                raise ValueError('replay hash/order/path mismatch')
            with np.load(path, allow_pickle=False) as z:
                if set(z.files) != names | extra:
                    raise ValueError('unexpected/missing replay fields (GT and final-map substitutions forbidden)')
                if self.snapshot_engine == 'arrays':
                    from .snapshot_delta import apply_snapshot_delta
                    snap = apply_snapshot_delta(snap, index, z['geometry_removed'], z['geometry_ids'],
                                                z['geometry_means'], z['geometry_covariances'])
                else:
                    # Explicit scalar reference for exactness and benchmarks.
                    for cid in z['geometry_removed']:
                        geometry.pop(int(cid), None)
                    for cid, mean, cov in zip(z['geometry_ids'], z['geometry_means'], z['geometry_covariances']):
                        geometry[int(cid)] = dict(component_id=int(cid), mean=mean.copy(), covariance=cov.copy(), is_free=False)
                    snap = GeometrySnapshot.from_records(geometry.values(), index)
                if snap.digest() != rec['geometry_sha256']:
                    raise ValueError('causal geometry delta mismatch')
                values = {k: z[k].copy() for k in names}
                for key in ('index', 'frame_id', 'feature_fresh', 'assignments_json'):
                    values[key] = values[key].item()
                observation = FieldObservation(**values)
                if observation.index != index or observation.frame_id != rec['frame_id']:
                    raise ValueError('observation order mismatch')
                yield observation, snap, json.loads(str(z['lineage_json']))
