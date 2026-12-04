"""Refine search coverage, NEVER the ground/collision admissible space.

Native free means propose centers in already measured support. A finite failed
center lattice is not a no-path certificate for continuous space: sample its
cut portals locally before returning failure. All new edges use the identical
occupied/ground verifier; no component, margin, robot radius or pose changes.
"""
import time
import numpy as np
from scipy.spatial import cKDTree
from .ground_surface import SurfaceRoadmap


class AdaptiveSurfaceRoadmap(SurfaceRoadmap):
    def __init__(self,*args,free_means=None,proposal_cap=6000,refinement_rounds=2,cut_cell_cap=256,**kwargs):
        super().__init__(*args,**kwargs)
        self.original_count=len(self.points);self.original_tree=self.tree
        self.refinement_rounds=refinement_rounds;self.cut_cell_cap=cut_cell_cap;self.round=0
        self.adaptation=[];self.added_tree=None
        if free_means is not None:self.add_native_proposals(free_means,proposal_cap)

    def _append(self,points,source):
        points=np.asarray(points,float).reshape(-1,3);before=len(self.points)
        if len(points):
            # Quantization chooses one actual proposed point, not an averaged
            # or enlarged support cell. Base nodes always retain their IDs.
            keys=np.rint(points/1e-6).astype(np.int64);_,take=np.unique(keys,axis=0,return_index=True)
            points=points[np.sort(take)];distance=self.tree.query(points)[0];points=points[distance>1e-6]
            if len(points):
                self.points=np.vstack([self.points,points]);self.tree=cKDTree(self.points)
                self.added_tree=cKDTree(self.points[self.original_count:])
                self.support_graph=None;self.full_component_tree=None
                # Existing exact edge certificates remain valid: same map,
                # same domain and unchanged old indices. Negative connectivity
                # caches do NOT remain valid when nodes are added.
        return dict(source=source,added_nodes=len(self.points)-before,nodes=len(self.points))

    def add_native_proposals(self,means,cap):
        tick=time.perf_counter();means=np.asarray(means,float).reshape(-1,3)
        _,nearest=self.domain.tree.query(means);centers=self.domain.centers[nearest]
        horizontal=np.all(abs(means[:,:2]-centers[:,:2])<=self.domain.half[:2],axis=1)
        points=means[horizontal].copy();centers=centers[horizontal]
        # These are proposals inside original support, NOT a geometric free
        # assertion. The observed-floor volume and all obstacles stay fixed.
        points[:,2]=np.clip(points[:,2],centers[:,2]-.119,centers[:,2]+.119)
        step=self.domain.spacing/4
        _,take=np.unique(np.floor(points/step).astype(np.int64),axis=0,return_index=True);take=np.sort(take)
        if len(take)>cap:take=take[np.linspace(0,len(take)-1,cap,dtype=int)]
        points=points[take]
        points=np.array([p for p in points if self.domain(np.r_[p,[0,0,0,1]])]).reshape(-1,3)
        row=self._append(points,'native-free-conditioned proposals; not certificates');row['elapsed_s']=time.perf_counter()-tick
        self.adaptation.append(row)

    def _endpoint_connections(self,p):
        # Additional dense proposals must not push the original valid endpoint
        # connectors out of the old top-k neighborhood.
        _,base=self.original_tree.query(p,k=min(40*len(self.height_offsets),self.original_count))
        ids=list(map(int,np.atleast_1d(base)))
        if self.added_tree is not None:
            _,extra=self.added_tree.query(p,k=min(120,len(self.added_tree.data)))
            ids+=list(map(int,np.atleast_1d(extra)+self.original_count))
        return {i:float(np.linalg.norm(p-self.points[i])) for i in sorted(set(ids),key=lambda i:(np.linalg.norm(p-self.points[i]),i))
            if np.linalg.norm(p-self.points[i])<=.75 and self.edge(p,self.points[i])}

    def refine_cut(self,goal):
        if self.full_component_tree is None:return False
        tick=time.perf_counter();reachable=np.asarray(sorted(self.full_component_tree[1]),int)
        mask=np.zeros(len(self.points),bool);mask[reachable]=True;graph=self._support_graph();frontier=[]
        for i in reachable:
            adjacent=graph.indices[graph.indptr[i]:graph.indptr[i+1]];outside=adjacent[~mask[adjacent]]
            if len(outside):frontier.extend(outside.tolist());frontier.append(int(i))
        if not frontier:return False
        cells=np.unique(self.domain.tree.query(self.points[np.unique(frontier)])[1])
        cells=sorted(cells,key=lambda i:(np.linalg.norm(self.domain.centers[i]-goal),int(i)))[:self.cut_cell_cap]
        step=self.domain.spacing/(4 if self.round==0 else 8)
        xy=np.arange(-.15,.15001,step);zz=np.array([0.,-.119,.119,-.06,.06])
        offsets=np.array([(x,y,z) for x in xy for y in xy for z in zz])
        offsets=offsets[sorted(range(len(offsets)),key=lambda i:(np.linalg.norm(offsets[i]),*offsets[i]))]
        points=(self.domain.centers[cells,None,:]+offsets[None,:,:]).transpose(1,0,2).reshape(-1,3)[:12000]
        # Never enlarge support or accept a point because it resembles a route.
        points=np.array([p for p in points if self.domain(np.r_[p,[0,0,0,1]])]).reshape(-1,3)
        row=self._append(points,'local cut-portal refinement');self.round+=1
        row.update(round=self.round,cut_cells=len(cells),elapsed_s=time.perf_counter()-tick);self.adaptation.append(row)
        return bool(row['added_nodes'])

    def route(self,start,goal,timeout=180.):
        while True:
            try:return super().route(start,goal,timeout=timeout)
            except ValueError as exc:
                if not str(exc).startswith('No certified path in global observed-ground graph'):raise
                if self.round>=self.refinement_rounds or not self.refine_cut(np.asarray(goal)):raise
