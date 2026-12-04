"""Query-only publication, excluding replay, journals and tracker history.

Float64 geometry/field values are lossless here. Compression ratio is measured,
not claimed. Native occupied/free geometry required by navigation must be counted
in addition to this field-only readout artifact.
"""
from dataclasses import asdict
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from .field_backend import FieldBackend
from .field_decoder import FieldDecoder
from .field_evidence import FieldConfig
from .field_support import GeometrySnapshot, EllipsoidSupportIndex


def save_query_snapshot(backend, path):
    backend.decoder.prepare()
    parents=backend.snapshot.ids
    ids=backend.graph.decode(parents)
    confidence=backend.base_confidence(parents,ids)
    state=backend.decoder.state()
    for row in state.values():row.pop('modes')
    records=backend.bank.records(stable_only=True)
    dimension=int(backend.bank.statistics().get('feature_dimension',0))
    vectors=np.asarray([r['prototype'] for r in records],np.float32).reshape(len(records),dimension)
    metadata=dict(schema='outdoor_field_query_v1',field=asdict(backend.config),decoder=state,
        latest=backend.latest,scope='occupied geometry + local field + object language; native free map excluded and separately accounted')
    extra={}
    if backend.config.object_query_policy=='unified_causal':
        query=backend.object_field_query();table=query.responsibilities
        metadata['shared_query']=dict(schema='sparse_object_responsibility_v1',
            top_k=backend.graph.config.top_k_instances_per_component,
            views=[[obj,sorted(views)] for obj,views in sorted(query.exclusion.views.items())])
        extra=dict(query_objects=table.object_ids,query_indptr=table.matrix.indptr,
            query_columns=table.matrix.indices,query_mass=table.matrix.data,
            query_owners=query.exclusion.owners)
    target=Path(path);target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,metadata=np.asarray(json.dumps(metadata,sort_keys=True,allow_nan=False)),
        component_ids=parents,means=backend.snapshot.means,covariance=backend.snapshot.covariances,
        base_ids=ids,base_confidence=confidence,feature_ids=np.array([r['track_id'] for r in records],np.int64),features=vectors,**extra)
    tmp.replace(target)
    return target.stat().st_size


class QuerySnapshot(FieldBackend):
    """Read-only instance and arbitrary text queries; cannot resume mapping."""
    @classmethod
    def load(cls, path):
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z['metadata']))
            if meta['schema']!='outdoor_field_query_v1':raise ValueError('query schema')
            obj=cls.__new__(cls);obj.config=FieldConfig.from_mapping(meta['field']);obj.latest=meta['latest']
            obj.snapshot=GeometrySnapshot(obj.latest,z['component_ids'],z['means'],z['covariance'])
            obj.index=EllipsoidSupportIndex(obj.snapshot,obj.config.support_sigma,obj.config.covariance_regularizer,obj.config.minimum_likelihood,
                engine=obj.config.support_engine,threads=obj.config.support_threads,maximum_pairs=obj.config.maximum_support_pairs)
            obj._base_ids=z['base_ids'].copy();obj._base_confidence=z['base_confidence'].copy()
            obj.graph=SimpleNamespace(decode=lambda parents:obj._base(parents)[0])
            records=[dict(track_id=int(e),prototype=v.copy()) for e,v in zip(z['feature_ids'],z['features'])]
            obj.bank=SimpleNamespace(records=lambda stable_only=True:records)
            if obj.config.object_query_policy=='unified_causal':
                from scipy.sparse import csr_matrix
                from gmmapro.core.object_responsibility import ObjectResponsibilityTable
                from gmmapro.core.gaussian_object_query import GaussianObjectQuery
                from gmmapro.core.causal_exclusion import CausalExclusion
                info=meta['shared_query']
                if info['schema']!='sparse_object_responsibility_v1':raise ValueError('shared query schema')
                table=ObjectResponsibilityTable(obj.snapshot.ids,z['query_objects'],csr_matrix(
                    (z['query_mass'],z['query_columns'],z['query_indptr']),
                    shape=(len(obj.snapshot.ids),len(z['query_objects']))),top_k=info['top_k'])
                obj._query=GaussianObjectQuery(obj.snapshot.ids,obj.snapshot.means,obj.snapshot.covariances,table,
                    support_sigma=obj.config.support_sigma,regularizer=obj.config.covariance_regularizer,
                    minimum_likelihood=obj.config.minimum_likelihood,threads=obj.config.support_threads,
                    exclusion=CausalExclusion(z['query_owners'],dict(info['views'])))
        obj.ledger=SimpleNamespace(config=obj.config,parents={},modes={})
        obj.decoder=FieldDecoder(obj.ledger)
        for row in meta['decoder'].values():row['modes']=[]
        obj.decoder.restore(meta['decoder'])
        obj.boundaries={}
        return obj

    def _base(self,parents):
        parents=np.asarray(parents,np.uint64)
        pos=np.searchsorted(self.snapshot.ids,parents)
        valid=pos<len(self.snapshot.ids)
        rows=np.flatnonzero(valid);valid[rows]&=self.snapshot.ids[pos[rows]]==parents[rows]
        ids=np.zeros(len(parents),np.int64);conf=np.zeros(len(parents))
        ids[valid]=self._base_ids[pos[valid]];conf[valid]=self._base_confidence[pos[valid]]
        return ids,conf

    def base_confidence(self, parents, ids):return self._base(parents)[1]

    def object_field_query(self):return self._query

    def update(self,*args,**kwargs):raise RuntimeError('query snapshot is not a resumable checkpoint')
    def save(self,*args,**kwargs):raise RuntimeError('read-only query snapshot')
