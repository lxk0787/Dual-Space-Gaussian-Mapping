"""Planning-only inscribed free spheres from a COMMON configuration-space grid.

This is not sensor-derived GMMap free geometry. Both arms already have this
grid; the auxiliary sphere graph changes only Splat-Plan seed initialization.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from .ellipsoid_planner import shortest_path


def inscribed_grid_spheres(blocked,centers,cell_sizes,stride=6,limit=1500):
    blocked=np.asarray(blocked,bool);centers=np.asarray(centers,float);cell=np.asarray(cell_sizes,float)
    if centers.shape!=blocked.shape+(3,) or cell.shape!=(3,) or np.any(cell<=0):raise ValueError('grid shape')
    # EDT measures center-to-center distance. Subtract cell circumradius to
    # bound distance to every occupied cell, not merely its center.
    distance=distance_transform_edt(~blocked,sampling=cell)-np.linalg.norm(cell)/2
    lower=centers[0,0,0]-cell/2;upper=centers[-1,-1,-1]+cell/2
    sampled=tuple(slice(stride//2,None,stride) for _ in range(3))
    c=centers[sampled].reshape(-1,3);r=distance[sampled].ravel()
    r=np.minimum(r,np.minimum(c-lower,upper-c).min(1))*(1-1e-6)
    keep=(r>0)&~blocked[sampled].ravel();c,r=c[keep],r[keep]
    # Deterministic farthest-point spatial coverage, not just largest spheres.
    if len(c)>limit:
        ids=[];nearest=np.full(len(c),np.inf);i=0
        for _ in range(limit):
            ids.append(i);nearest=np.minimum(nearest,np.sum((c-c[i])**2,axis=1));nearest[ids]=-1;i=int(np.argmax(nearest))
        c,r=c[ids],r[ids]
    return c,r


class FreeGridSeed:
    def __init__(self,voxel):
        self.original=voxel.create_path;self.voxel=voxel;self.hits=0;self.fallbacks=0
        self.centers,self.radii=inscribed_grid_spheres(voxel.non_navigable_grid.cpu().numpy(),
            voxel.grid_centers.cpu().numpy(),voxel.cell_sizes.cpu().numpy())
        self.adj=[[] for _ in self.centers];tree=cKDTree(self.centers)
        for i,c in enumerate(self.centers):
            _,ids=tree.query(c,k=min(21,len(self.centers)))
            for j in np.atleast_1d(ids):
                j=int(j)
                if j<=i:continue
                d=float(np.linalg.norm(c-self.centers[j]))
                if d<self.radii[i]+self.radii[j]:
                    self.adj[i].append((j,d));self.adj[j].append((i,d))

    def __call__(self,start,goal):
        # Preserve official snapping convention. If either point is occupied,
        # let the official routine implement its own endpoint projection.
        positions=[]
        for p in (start,goal):
            idx=self.voxel.get_indices(p)
            if bool(self.voxel.non_navigable_grid[tuple(idx)]):
                self.fallbacks+=1;return self.original(start,goal)
            positions.append(self.voxel.grid_centers[tuple(idx)].cpu().numpy())
        n=len(self.centers);adj=[list(a) for a in self.adj]+[[],[]]
        for node,p in zip((n,n+1),positions):
            distance=np.linalg.norm(self.centers-p,axis=1)
            for i in np.flatnonzero(distance<self.radii):
                adj[node].append((int(i),float(distance[i])));adj[i].append((node,float(distance[i])))
        ids=shortest_path(None,adj,n,n+1)
        if ids is None:self.fallbacks+=1;return self.original(start,goal)
        self.hits+=1
        return np.vstack([self.centers,*positions])[ids].astype(positions[0].dtype)
