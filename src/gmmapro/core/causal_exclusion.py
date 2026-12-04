"""Local causal cannot-link veto for a shared continuous object query.

This is a committed-identity prior, not new identity formation. It never adds
object mass, changes geometry or derives supervision from an evaluation surface.
Co-visible *distinct frontend entities* remain exclusive near committed seeds.
"""
import numpy as np
from .object_responsibility import ObjectQuery


class CausalExclusion:
    def __init__(self, component_owners, object_views):
        self.owners=np.array(component_owners,np.int64,copy=True)
        if self.owners.ndim!=1 or np.any(self.owners<0):
            raise ValueError('nonnegative committed component owners required')
        self.views={int(obj):frozenset(map(int,views)) for obj,views in object_views.items()}
        if any(obj<=0 or any(view<0 for view in views) for obj,views in self.views.items()):
            raise ValueError('invalid causal entity visibility')
        self.owners.flags.writeable=False
        # Compact codes, not raw persistent IDs, allow a one-dimensional pair
        # reduction. Avoid the per-edge Nx2 table and structured row sort.
        self._owner_ids = np.unique(np.r_[0, self.owners])
        self._owner_codes = np.searchsorted(self._owner_ids, self.owners)
        self._cache={}

    def apply(self, query, geometric_owner_columns):
        columns=np.asarray(geometric_owner_columns,np.int64)
        if columns.shape!=(query.probabilities.shape[0],) or np.any(columns< -1) or np.any(columns>=len(self.owners)):
            raise ValueError('invalid geometric owner index')
        owner_codes=np.zeros(len(columns),np.int64)
        valid=columns>=0;owner_codes[valid]=self._owner_codes[columns[valid]]
        probabilities=query.probabilities.copy()
        rows=np.repeat(np.arange(len(columns)),np.diff(probabilities.indptr))
        count=len(query.object_ids)
        if not count or not len(rows):
            return ObjectQuery(query.object_ids,probabilities,np.ones(len(columns)))
        if len(self._owner_ids) > np.iinfo(np.int64).max // count:
            raise OverflowError('causal exclusion pair code capacity')
        keys,inverse=np.unique(owner_codes[rows]*count+probabilities.indices,return_inverse=True)
        accepted=[]
        for owner,donor in zip(self._owner_ids[keys//count], query.object_ids[keys%count]):
            key=(int(owner),int(donor))
            if key not in self._cache:
                self._cache[key]=bool(owner>0 and (owner==donor or
                    self.views.get(int(owner),frozenset()).isdisjoint(self.views.get(int(donor),frozenset()))))
            accepted.append(self._cache[key])
        if len(inverse):probabilities.data*=np.asarray(accepted,bool)[inverse]
        probabilities.eliminate_zeros()
        mass=np.asarray(probabilities.sum(axis=1)).ravel()
        return ObjectQuery(query.object_ids,probabilities,np.maximum(0.,1.-mass))
