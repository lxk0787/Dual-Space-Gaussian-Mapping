"""Lossless instance-query publication, not a full semantic field/checkpoint.

Inactive local solutions never participate in FieldDecoder.decode. Omit them
from this capability-restricted artifact while retaining original base IDs,
confidences, occupied geometry and object-level language prototypes exactly.
Native free geometry and hybrid semantic support must be counted separately.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .field_decoder import FieldDecoder
from .field_evidence import FieldConfig
from .field_replay import atomic_json, digest
from .field_snapshot import QuerySnapshot
from .field_support import GeometrySnapshot, EllipsoidSupportIndex


SCHEMA = 'outdoor_field_instance_query_v1'


def export_instance_query(source, destination):
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError('use a new immutable instance-query artifact')
    with np.load(source, allow_pickle=False) as z:
        meta = json.loads(str(z['metadata']))
        if meta.get('schema') != 'outdoor_field_query_v1' or meta['field']['stage'] not in ('F', 'D'):
            raise ValueError('only F/D instance queries can use this lossless compact contract')
        arrays = {key: z[key].copy() for key in z.files if key != 'metadata'}
    previous = len(meta['decoder'])
    meta['decoder'] = {p: row for p, row in meta['decoder'].items() if row['active']}
    meta.update(schema=SCHEMA, capabilities=['instance_decode', 'object_prototypes'],
                scope='instance-only queries; no spatial semantic probabilities or mapping resume',
                source_sha256=digest(source), omitted_inactive_parents=previous-len(meta['decoder']))
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix('.tmp.npz')
    np.savez_compressed(temporary,
        metadata=np.asarray(json.dumps(meta, sort_keys=True, allow_nan=False)), **arrays)
    temporary.replace(destination)
    receipt = dict(schema=SCHEMA, status='exported_unvalidated', source=str(source.resolve()), source_sha256=meta['source_sha256'],
        source_bytes=source.stat().st_size, bytes=destination.stat().st_size,
        active_parents=len(meta['decoder']), omitted_inactive_parents=meta['omitted_inactive_parents'],
        sha256=digest(destination), capabilities=meta['capabilities'],
        limitation='add native free map and actual semantic artifacts for total map bytes; not resumable')
    atomic_json(destination.with_suffix('.json'), receipt)
    return receipt


class InstanceQuerySnapshot(QuerySnapshot):
    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z['metadata']))
            if meta.get('schema') != SCHEMA or meta.get('capabilities') != ['instance_decode', 'object_prototypes']:
                raise ValueError('instance-query schema/capability mismatch')
            if meta['field']['stage'] not in ('F', 'D') or any(not r['active'] for r in meta['decoder'].values()):
                raise ValueError('invalid instance-query decoder state')
            obj = cls.__new__(cls)
            obj.config = FieldConfig.from_mapping(meta['field']); obj.latest = meta['latest']
            obj.snapshot = GeometrySnapshot(obj.latest, z['component_ids'], z['means'], z['covariance'])
            obj.index = EllipsoidSupportIndex(obj.snapshot, obj.config.support_sigma,
                obj.config.covariance_regularizer, obj.config.minimum_likelihood,
                engine=obj.config.support_engine, threads=obj.config.support_threads,
                maximum_pairs=obj.config.maximum_support_pairs)
            obj._base_ids = z['base_ids'].copy(); obj._base_confidence = z['base_confidence'].copy()
            obj.graph = SimpleNamespace(decode=lambda parents: obj._base(parents)[0])
            records = [dict(track_id=int(e), prototype=v.copy()) for e, v in zip(z['feature_ids'], z['features'])]
            obj.bank = SimpleNamespace(records=lambda stable_only=True: records)
        obj.ledger = SimpleNamespace(config=obj.config, parents={}, modes={})
        obj.decoder = FieldDecoder(obj.ledger)
        for row in meta['decoder'].values():
            row['modes'] = []
        obj.decoder.restore(meta['decoder']); obj.boundaries = {}
        return obj

    def probabilities(self, *args, **kwargs):
        raise NotImplementedError('instance-only archive; use the full field for spatial language probabilities')

    def query_text(self, *args, **kwargs):
        raise NotImplementedError('instance-only archive; use object prototypes or the full spatial semantic artifact')
