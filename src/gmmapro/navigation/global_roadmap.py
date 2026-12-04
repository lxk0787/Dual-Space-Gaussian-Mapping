"""Exact radius-bucket queries and a matched-node PRM for complete frozen maps."""
import time
import numpy as np
from scipy.spatial import cKDTree
from .ellipsoid_planner import DualSpace,Roadmap


class RadiusBucketIndex:
    def __init__(self,centers,radii):
        self.centers=np.asarray(centers);self.radii=np.asarray(radii);self.groups=[]
        if len(radii):
            if np.any(self.radii<=0) or not np.isfinite(self.radii).all():raise ValueError('positive radii required')
            bins=np.floor(np.log2(self.radii)).astype(int)
            for b in np.unique(bins):
                ids=np.flatnonzero(bins==b)
                self.groups.append((ids,cKDTree(self.centers[ids]),float(self.radii[ids].max())))

    def segment(self,a,b):
        mid=(np.asarray(a)+b)/2;half=np.linalg.norm(np.asarray(a)-b)/2;selected=[]
        for ids,tree,radius in self.groups:
            local=tree.query_ball_point(mid,half+radius+1e-10)
            if local:selected.extend(ids[local].tolist())
        ids=np.array(sorted(selected),np.int64)
        return ids[np.linalg.norm(self.centers[ids]-mid,axis=1)<=half+self.radii[ids]+1e-10]


class IndexedDualSpace(DualSpace):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.occupied_index=RadiusBucketIndex(self.oc,self.oradius)
        self.free_index=RadiusBucketIndex(self.fc,self.fradius)

    def candidates(self,a,b,free=False):
        return (self.free_index if free else self.occupied_index).segment(a,b)


class FixedNodeRoadmap(Roadmap):
    """Exactly the same edge test/search/shortcut; only proposals differ."""
    def __init__(self,space,nodes,neighbors=20,max_edge_length=float('inf')):
        tick=time.perf_counter();self.space=space;self.fingerprint=space.fingerprint
        self.centers=np.asarray(nodes,float).reshape(-1,space.dim);self.neighbors=neighbors
        self.tree=cKDTree(self.centers);self.adj=[[] for _ in self.centers];pairs=set()
        for i,p in enumerate(self.centers):
            _,js=self.tree.query(p,k=min(neighbors+1,len(self.centers)))
            for j in np.atleast_1d(js):
                if i!=j:pairs.add(tuple(sorted((i,int(j)))))
        for i,j in sorted(pairs):
            if np.linalg.norm(self.centers[i]-self.centers[j])>max_edge_length:continue
            if space.edge_valid(self.centers[i],self.centers[j]):
                w=float(np.linalg.norm(self.centers[i]-self.centers[j]))
                self.adj[i].append((j,w));self.adj[j].append((i,w))
        self.build_s=time.perf_counter()-tick
