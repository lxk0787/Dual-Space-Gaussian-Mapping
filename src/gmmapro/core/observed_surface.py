"""Finite local observed support underneath coarse occupied Gaussians.

An object may own many local patches. A region may carry language without a
thing identity. Free space is never accepted. No features are stored here.
This optional readout layer cannot rename or merge upstream tracks.
"""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class ObservedSupportConfig:
    cell_m: float = .5
    radius_m: float = .75
    normal_floor_m: float = .05
    planar_ratio: float = .02
    minimum_views: int = 2
    neighbors: int = 8
    minimum_score: float = .5
    odds: float = 2.
    maximum_cells: int = 500000
    require_observed_cell: bool = False
    candidate_policy: str = 'radius_knn'
    receipt_storage: str = 'dictionary'

    def __post_init__(self):
        if (not np.isfinite([self.cell_m,self.radius_m,self.normal_floor_m,self.planar_ratio,
                            self.minimum_score,self.odds]).all()
                or min(self.cell_m,self.radius_m,self.normal_floor_m) <= 0
                or not 0 < self.planar_ratio < 1 or not 0 < self.minimum_score <= 1
                or self.odds <= 1 or min(self.minimum_views,self.neighbors,self.maximum_cells) < 1):
            raise ValueError('invalid observed support configuration')
        if not isinstance(self.require_observed_cell,bool):
            raise ValueError('observed cell gate must be boolean')
        if self.candidate_policy not in ('radius_knn','observed_cell_knn') or (self.candidate_policy=='observed_cell_knn' and not self.require_observed_cell):
            raise ValueError('cell-first query requires observed-cell support')
        if self.receipt_storage not in ('dictionary','packed','packed_keys'):
            raise ValueError('unknown receipt storage')


class ObservedSurfaceBank:
    """Sparse reversible receipts, keyed by (entity, observed metric cell).

    A same-frame packet contributes once per cell, independently of point
    density. Replay adapters can retain causal entity IDs or resolve an existing
    lineage snapshot. No full evaluation surface is fitted as training data.
    """
    def __init__(self, config=ObservedSupportConfig()):
        self.config = config
        if config.receipt_storage in ('packed','packed_keys'):
            from .packed_receipts import PackedReceipts,ByteKeyPackedReceipts
            self.cells = ByteKeyPackedReceipts() if config.receipt_storage=='packed_keys' else PackedReceipts()
        else:
            self.cells = {}
        self.latest = -1
        self._index = None

    def update(self, frame, points, entities, *, weights=None, is_free=None):
        points, entities = np.asarray(points, float), np.asarray(entities)
        if (frame <= self.latest or points.shape != (len(entities),3) or entities.dtype.kind not in 'iu'
                or np.any(entities < 0) or not np.isfinite(points).all()):
            raise ValueError('causal finite observed occupied points required')
        if is_free is not None and np.any(np.asarray(is_free, bool)):
            raise ValueError('free space cannot carry surface identity or language')
        weights = np.ones(len(points)) if weights is None else np.asarray(weights, float)
        if weights.shape != entities.shape or np.any(weights < 0) or not np.isfinite(weights).all():
            raise ValueError('aligned nonnegative weights required')
        keep = (entities>0)&(weights>0)
        points, entities, weights = points[keep], entities[keep], weights[keep]
        keys = np.column_stack((entities, np.floor(points/self.config.cell_m).astype(np.int64)))
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        mass = np.bincount(inverse, weights=weights, minlength=len(unique))
        counts = np.bincount(inverse, minlength=len(unique))
        # Center on the cell origin to avoid cancellation at large world offsets.
        local = points-keys[:,1:]*self.config.cell_m
        local_sums = np.column_stack([np.bincount(inverse, weights=weights*local[:,d], minlength=len(unique)) for d in range(3)])
        outers = np.zeros((len(unique),3,3))
        for i in range(3):
            for j in range(3):
                outers[:,i,j] = np.bincount(inverse, weights=weights*local[:,i]*local[:,j], minlength=len(unique))
        new = sum(tuple(k) not in self.cells for k in unique)
        if len(self.cells)+new > self.config.maximum_cells:
            raise ValueError('observed support budget exceeded; never silently discard a scene')
        for n, key in enumerate(unique):
            key = tuple(map(int,key))
            # One frame/cell has at most unit mass; no near-camera multiplicity prior.
            scale = min(1.,float(mass[n]/counts[n]))
            packet = (scale, local_sums[n]/mass[n]*scale, outers[n]/mass[n]*scale, 1)
            old = self.cells.get(key)
            self.cells[key] = packet if old is None else tuple(a+b for a,b in zip(old,packet))
        self.latest = int(frame); self._index = None

    def resolve(self, mapping):
        """Explicit lineage commit/retract, including many-to-one aliases.

        Unmapped receipts remain retained but are not queryable; callers can
        later resolve them again. This is not irreversible evidence deletion.
        """
        self._index = self._build(mapping)
        return self._index

    def _build(self, mapping=None):
        entities, means, covariances, views = [], [], [], []
        # Packed mapping.items() detaches two arrays per entry. Sorting those
        # packets expands the ENTIRE receipt store before filtering low-view
        # entries. Sort logical keys instead and stream the original arithmetic.
        from .packed_receipts import PackedReceipts
        items = (self.cells.iter_sorted_items(minimum_views=int(self.config.minimum_views)) if isinstance(self.cells, PackedReceipts)
                 else ((key, self.cells[key]) for key in sorted(self.cells)))
        for key, (w,s,q,v) in items:
            entity = key[0] if mapping is None else int(mapping.get(key[0],0))
            if entity <= 0 or v < self.config.minimum_views or w <= 0:
                continue
            mu = s/w; covariance = q/w-np.outer(mu,mu)
            eig, axes = np.linalg.eigh((covariance+covariance.T)*.5)
            covariances.append((axes*np.maximum(eig,0.))@axes.T)
            means.append(mu+np.asarray(key[1:])*self.config.cell_m)
            entities.append(entity);views.append(v)
        return FiniteSurfaceQuery(entities,means,covariances,self.config,views=views)

    def query_index(self):
        if self._index is None:self._index=self._build()
        return self._index


class FiniteSurfaceQuery:
    """Conditional normal agreement within observed finite support only.

    Planar patches use normal residual and a finite tangent taper; irregular
    patches retain full 3-D Gaussian distance. Max pooling within a region
    prevents densely sampled surfaces from accumulating more prior mass.
    """
    def __init__(self, entities, means, covariances, config, *, views=None):
        self.config = config
        self.entities = np.asarray(entities,np.int64).reshape(-1)
        self.means = np.asarray(means,float).reshape(-1,3)
        self.covariances = np.asarray(covariances,float).reshape(-1,3,3)
        if (len(self.entities)!=len(self.means) or len(self.entities)!=len(self.covariances)
                or np.any(self.entities<=0) or not np.isfinite(self.means).all()
                or not np.isfinite(self.covariances).all()
                or not np.allclose(self.covariances,self.covariances.transpose(0,2,1))):
            raise ValueError('invalid observed occupied patches')
        eigen, axes = np.linalg.eigh(self.covariances)
        if np.any(eigen < -1e-9):raise ValueError('invalid observed covariance')
        self.normals = axes[:,:,0]
        self.planar = (eigen[:,0] <= config.planar_ratio*np.maximum(eigen[:,-1],1e-12)) & (eigen[:,1]>1e-10)
        self.normal_variance = np.maximum(eigen[:,0],config.normal_floor_m**2)
        self.inverse = np.linalg.inv(self.covariances + np.eye(3)*config.normal_floor_m**2)
        self.tree = cKDTree(self.means)
        self.observed_cells = np.floor(self.means/config.cell_m).astype(np.int64)
        if config.candidate_policy == 'observed_cell_knn':
            # Cell membership precedes kNN. Foreign-cell centers must not
            # exhaust the neighbor budget of a valid observed patch.
            self.cell_dtype=np.dtype([('x','<i8'),('y','<i8'),('z','<i8')])
            keys=self.observed_cells.copy().view(self.cell_dtype).ravel()
            self.cell_order=np.argsort(keys,kind='stable')
            self.cell_keys,self.cell_start,self.cell_count=np.unique(keys[self.cell_order],return_index=True,return_counts=True)
        self.objects, self.columns = np.unique(self.entities,return_inverse=True)
        self.views = np.full(len(self.entities),config.minimum_views) if views is None else np.asarray(views)

    def query(self, points):
        points=np.asarray(points,float).reshape(-1,3)
        if not np.isfinite(points).all():raise ValueError('finite query required')
        if not len(self.entities):
            return SurfaceScores(self.objects,coo_matrix((len(points),0)).tocsr())
        if self.config.candidate_policy=='observed_cell_knn':
            rows,ids,distance=self._cell_candidates(points)
        else:
            distance, ids = self.tree.query(points,k=min(self.config.neighbors,len(self.entities)),
                distance_upper_bound=self.config.radius_m,workers=1)
            if ids.ndim==1:distance,ids=distance[:,None],ids[:,None]
            rows=np.broadcast_to(np.arange(len(points))[:,None],ids.shape)
            keep=ids<len(self.entities);rows,ids,distance=rows[keep],ids[keep],distance[keep]
        delta=points[rows]-self.means[ids]
        normal=np.einsum('ni,ni->n',delta,self.normals[ids])
        tangent=np.maximum(0.,distance**2-normal**2)
        plane=normal**2/self.normal_variance[ids]+tangent/self.config.radius_m**2
        full=np.einsum('ni,nij,nj->n',delta,self.inverse[ids],delta)
        score=np.exp(-.5*np.where(self.planar[ids],plane,full))
        if self.config.require_observed_cell:
            # A finite ellipsoid/radius alone can still fill small holes. Only
            # the actually observed support cells may override the coarse map.
            cells=np.floor(points[rows]/self.config.cell_m).astype(np.int64)
            score*=np.all(cells==self.observed_cells[ids],axis=1)
        # Each distinct region votes once at its best supported local mode.
        columns=self.columns[ids]
        order=np.lexsort((columns,rows));r,c=rows[order],columns[order]
        if len(order):
            starts=np.r_[0,np.flatnonzero((r[1:]!=r[:-1])|(c[1:]!=c[:-1]))+1]
            maxima=np.maximum.reduceat(score[order],starts)
            matrix=coo_matrix((maxima,(r[starts],c[starts])),shape=(len(points),len(self.objects))).tocsr()
        else:
            matrix=coo_matrix((len(points),len(self.objects))).tocsr()
        matrix.eliminate_zeros()
        return SurfaceScores(self.objects,matrix)

    def _cell_candidates(self, points):
        keys=np.floor(points/self.config.cell_m).astype(np.int64).view(self.cell_dtype).ravel()
        positions=np.searchsorted(self.cell_keys,keys)
        valid=positions<len(self.cell_keys)
        selected=np.flatnonzero(valid)
        valid[selected]=self.cell_keys[positions[selected]]==keys[selected]
        rows=np.flatnonzero(valid);positions=positions[rows]
        counts=self.cell_count[positions]
        total=int(counts.sum())
        if total>2_000_000:
            # Bound temporary pairs without dropping candidates. One point
            # with huge cell occupancy uses an exact local nearest selection.
            if len(points)>1:
                middle=len(points)//2
                a=self._cell_candidates(points[:middle]);b=self._cell_candidates(points[middle:])
                return np.r_[a[0],b[0]+middle],np.r_[a[1],b[1]],np.r_[a[2],b[2]]
            ids=self.cell_order[self.cell_start[positions[0]]:self.cell_start[positions[0]]+counts[0]]
            distance=np.linalg.norm(points[0]-self.means[ids],axis=1)
            order=np.lexsort((ids,self.entities[ids],distance))[:self.config.neighbors]
            ids,distance=ids[order],distance[order];keep=distance<self.config.radius_m
            return np.zeros(np.count_nonzero(keep),np.int64),ids[keep],distance[keep]
        repeats=np.repeat(rows,counts)
        offsets=np.arange(total)-np.repeat(np.cumsum(counts)-counts,counts)
        ids=self.cell_order[np.repeat(self.cell_start[positions],counts)+offsets]
        distance=np.linalg.norm(points[repeats]-self.means[ids],axis=1)
        order=np.lexsort((ids,self.entities[ids],distance,repeats))
        repeats,ids,distance=repeats[order],ids[order],distance[order]
        starts=np.r_[0,np.flatnonzero(repeats[1:]!=repeats[:-1])+1] if total else np.empty(0,np.int64)
        rank=np.arange(total)-np.repeat(starts,np.diff(np.r_[starts,total]))
        keep=(rank<self.config.neighbors)&(distance<self.config.radius_m)
        return repeats[keep],ids[keep],distance[keep]

    def decode(self, points, *, chunk_size=8192):
        labels=np.zeros(len(points),np.int64);confidence=np.zeros(len(points));margin=np.zeros(len(points))
        for begin in range(0,len(points),chunk_size):
            result=self.query(points[begin:begin+chunk_size]);matrix=result.scores
            if not matrix.shape[1]:continue
            winner=result.labels(); first=matrix.max(axis=1).toarray().ravel()
            # CSR row-local second maximum; no dense points x objects allocation.
            cols=np.searchsorted(result.object_ids,winner)
            rr=np.repeat(np.arange(matrix.shape[0]),np.diff(matrix.indptr))
            other=np.where(matrix.indices==cols[rr],0.,matrix.data)
            second=np.zeros(matrix.shape[0]);np.maximum.at(second,rr,other)
            accepted=(first>=self.config.minimum_score)&(first>=self.config.odds*second)
            labels[begin:begin+len(winner)]=np.where(accepted,winner,0)
            confidence[begin:begin+len(winner)]=first
            margin[begin:begin+len(winner)]=first-second
        return labels,confidence,margin

    def save(self,path):
        np.savez_compressed(path,entities=self.entities,means=self.means,covariances=self.covariances,views=self.views)


@dataclass(frozen=True)
class SurfaceScores:
    """Unnormalized finite likelihoods, explicitly not calibrated probabilities."""
    object_ids: np.ndarray
    scores: object

    def labels(self):
        from .support_algebra import hard_sparse_support
        return hard_sparse_support(self.scores.indptr,self.scores.indices,
                                   self.scores.data,self.object_ids)[0].astype(np.int64)
