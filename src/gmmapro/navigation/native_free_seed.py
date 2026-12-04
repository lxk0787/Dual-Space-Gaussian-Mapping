"""Native GMMap free geometry proposes seeds; official obstacles retain veto.

No native occupied Gaussian is reinterpreted as a solid. This adapter changes
only initialization of an existing official planner, never its collision set
or optimizer. A missing/invalid free proposal falls back to original A*.
"""
import numpy as np
from scipy.spatial import cKDTree
from .ellipsoid_planner import shortest_path


class GridSegmentCheck:
    """Exact slab intersection with CLOSED blocked voxel boxes (roundoff pad)."""
    def __init__(self,blocked,origin,cell):
        self.blocked=np.asarray(blocked,bool);self.origin=np.asarray(origin,float);self.cell=np.asarray(cell,float)
        self.lower=self.origin-self.cell/2
        self.upper=self.origin+(np.array(self.blocked.shape)-.5)*self.cell

    def __call__(self,a,b):
        a=np.asarray(a,float);b=np.asarray(b,float)
        if not np.isfinite([a,b]).all() or np.any(np.minimum(a,b)<self.lower) or np.any(np.maximum(a,b)>self.upper):return False
        lo=np.maximum(0,np.floor((np.minimum(a,b)-self.lower)/self.cell-1e-8).astype(int))
        hi=np.minimum(self.blocked.shape,np.floor((np.maximum(a,b)-self.lower)/self.cell+1e-8).astype(int)+1)
        if np.prod(hi-lo)>1000000:return False # bounded work; conservative fallback
        ids=np.argwhere(self.blocked[tuple(slice(i,j) for i,j in zip(lo,hi))])+lo
        if not len(ids):return True
        centers=self.origin+ids*self.cell;lower=centers-self.cell/2-1e-10;upper=centers+self.cell/2+1e-10
        enter=np.zeros(len(ids));leave=np.ones(len(ids));d=b-a
        for axis in range(3):
            if abs(d[axis])<1e-15:
                outside=(a[axis]<lower[:,axis])|(a[axis]>upper[:,axis]);enter[outside]=2
            else:
                x=(lower[:,axis]-a[axis])/d[axis];y=(upper[:,axis]-a[axis])/d[axis]
                enter=np.maximum(enter,np.minimum(x,y));leave=np.minimum(leave,np.maximum(x,y))
        return not np.any(enter<=leave)


class NativeFreeSeed:
    def __init__(self,voxel,means,covariances,*,limit=2000,max_edge=.15):
        self.original=voxel.create_path;self.voxel=voxel;self.hits=0;self.fallbacks=0
        self.fallback_reasons={}
        self.max_edge=max_edge
        grid=voxel.grid_centers.cpu().numpy();blocked=voxel.non_navigable_grid.cpu().numpy()
        self.check=GridSegmentCheck(blocked,grid[0,0,0],voxel.cell_sizes.cpu().numpy())
        means=np.asarray(means,float);covariances=np.asarray(covariances,float)
        values,vectors=np.linalg.eigh(covariances)
        valid=np.isfinite(means).all(1)&np.isfinite(values).all(1)&(values.min(1)>0)
        means=means[valid];values=values[valid];vectors=vectors[valid]
        # Retain anisotropy in proposal coverage; these offsets are NOT certificates.
        offsets=np.swapaxes(vectors*np.sqrt(values)[:,None,:],1,2)*.75
        candidates=np.concatenate([means,*(means+offsets[:,k] for k in range(3)),
                                   *(means-offsets[:,k] for k in range(3))])
        candidates=np.array([p for p in candidates if self.check(p,p)]).reshape(-1,3)
        if len(candidates)>limit:candidates=candidates[np.linspace(0,len(candidates)-1,limit,dtype=int)]
        self.centers=candidates;self.tree=cKDTree(candidates);self.adj=[[] for _ in candidates]
        self.candidate_count=len(candidates);self.edge_count=0
        for i,p in enumerate(candidates):
            _,near=self.tree.query(p,k=min(21,len(candidates)))
            for j in np.atleast_1d(near):
                j=int(j);distance=float(np.linalg.norm(p-candidates[j]))
                if j>i and 1e-9<distance<=max_edge and self.check(p,candidates[j]):
                    self.adj[i].append((j,distance));self.adj[j].append((i,distance));self.edge_count+=1

    def _fallback(self, reason, start, goal):
        self.fallbacks += 1
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
        return self.original(start, goal)

    def __call__(self,start,goal):
        positions=[]
        for p in (start,goal):
            idx=self.voxel.get_indices(p)
            if bool(self.voxel.non_navigable_grid[tuple(idx)]):
                return self._fallback('endpoint_occupied',start,goal)
            positions.append(self.voxel.grid_centers[tuple(idx)].cpu().numpy())
        n=len(self.centers);adj=[list(a) for a in self.adj]+[[],[]]
        if not n:return self._fallback('no_free_candidates',start,goal)
        for node,p in zip((n,n+1),positions):
            _,near=self.tree.query(p,k=min(40,n))
            for i in np.atleast_1d(near):
                i=int(i);distance=float(np.linalg.norm(self.centers[i]-p))
                if distance<=self.max_edge and self.check(p,self.centers[i]):
                    adj[node].append((i,distance));adj[i].append((node,distance))
        ids=shortest_path(None,adj,n,n+1)
        if ids is None:return self._fallback('free_graph_disconnected',start,goal)
        path=np.vstack([self.centers,*positions])[ids]
        # Same grid verification for shortcuts. Never bypass upstream geometry.
        reduced=[path[0]];i=0
        while i<len(path)-1:
            j=len(path)-1
            while j>i+1 and not self.check(path[i],path[j]):j-=1
            reduced.append(path[j]);i=j
        self.hits+=1
        return np.asarray(reduced,dtype=positions[0].dtype)
