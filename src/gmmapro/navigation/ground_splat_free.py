"""Ground task adapter around original Splat-Plan, plus native free regions.

Upstream grid/search/collision/decomposition/QP classes remain callable. Both
arms receive identical support-domain constraints and exact endpoint policy.
Native free shapes propose center regions; occupied support planes certify the
whole robot. No mesh, reference path, instance or language enters planning.
"""
from pathlib import Path
import hashlib,time
import numpy as np
from scipy.spatial import cKDTree
from .certified_free import FreeCell,closest_normals,CertifiedFreeAtlas

UPSTREAM=Path('/data/external/navigation_references/splatnav-official-e996e229')

def ground_slice(mean,cov,height,sigma=3.):
    q=np.asarray(cov,float)*sigma**2;m=np.asarray(mean,float);dz=height-m[2]
    if q[2,2]<=0 or dz*dz>=q[2,2]:return None
    factor=1-dz*dz/q[2,2]
    center=m[:2]+q[:2,2]/q[2,2]*dz
    shape=factor*(q[:2,:2]-np.outer(q[:2,2],q[2,:2])/q[2,2])
    return center,shape

class GroundFreeAtlas:
    """Exact native-ellipsoid/ground slice, clipped by body-aware occupied planes.

    A proposal bounds ROBOT CENTERS. Its safety is re-proved against every
    occupied ellipsoid whose expanded AABB meets it. No minimum free semi-axis
    larger than the robot is needed: adjacent free Gaussians need not each
    enclose the entire robot before their centers may propose useful regions.
    """
    def __init__(self,means,covs,free_means,free_covs,component_ids,lo,hi,height=.55,radius=.23,max_cells=1024):
        means,covs=np.asarray(means,float),np.asarray(covs,float)
        if len(covs) and (not np.isfinite(covs).all() or np.linalg.eigvalsh(covs).min()<=0):raise ValueError('valid occupied shapes required')
        self.height=height;self.radius=radius;self.cells=[];self.rejected=0;self.queries=self.hits=self.cleared_voxels=0
        self.shortcut_removed=self.corridor_hits=0;self.padding=2e-5
        extent=np.sqrt(np.diagonal(covs,axis1=1,axis2=2))+radius+self.padding
        lower_occ,upper_occ=means-extent,means+extent;proposals=[]
        for i,(m,q,cid) in enumerate(zip(free_means,free_covs,component_ids)):
            sliced=ground_slice(m,q,height)
            if sliced is None:continue
            center,shape=sliced;w,v=np.linalg.eigh(shape)
            if not np.isfinite(w).all() or w[0]<=0:continue
            proposals.append((-float(np.linalg.det(shape)),int(cid),center,w,v))
        self.proposals=len(proposals)
        for _,cid,xy,w,v in sorted(proposals,key=lambda x:(x[0],x[1]))[:max_cells]:
            center=np.r_[xy,height];half=np.sqrt(w/2.);extent=np.abs(v)@half
            low=np.r_[np.maximum(xy-extent,np.asarray(lo)[:2]+radius),height]
            high=np.r_[np.minimum(xy+extent,np.asarray(hi)[:2]-radius),height]
            if np.any(xy<=low[:2]) or np.any(xy>=high[:2]):self.rejected+=1;continue
            axes=np.c_[v.T,np.zeros(2)];A=np.vstack([axes,-axes,np.eye(3)[:2],-np.eye(3)[:2]])
            b=np.r_[half+v.T@xy,half-v.T@xy,np.asarray(hi)[:2]-radius,-np.asarray(lo)[:2]-radius]-self.padding
            ids=np.flatnonzero(np.all(upper_occ>=low,axis=1)&np.all(lower_occ<=high,axis=1))
            if len(ids):
                n,inside=closest_normals(center,means[ids],covs[ids]);supports=np.sqrt(np.einsum('ni,nij,nj->n',n,covs[ids],n))
                offsets=np.sum(n*means[ids],axis=1)-supports-radius-self.padding
                if inside.any() or np.any(n@center>=offsets):self.rejected+=1;continue
                A=np.vstack([A,n]);b=np.r_[b,offsets]
            self.cells.append(FreeCell(cid,center,low,high,A,b,ids))
        self.tree=cKDTree(np.array([c.center[:2] for c in self.cells]).reshape(-1,2))
        self.max_radius=max((np.linalg.norm(np.maximum(c.upper[:2]-c.center[:2],c.center[:2]-c.lower[:2])) for c in self.cells),default=0.)
        self.lower=np.array([c.lower for c in self.cells]).reshape(-1,3);self.upper=np.array([c.upper for c in self.cells]).reshape(-1,3)
        h=hashlib.sha256()
        for value in [means,covs,np.asarray(free_means),np.asarray(free_covs),np.asarray(component_ids),np.r_[lo,hi,height,radius]]:h.update(value.tobytes())
        self.fingerprint=h.hexdigest()

    def containing_segment(self,a,b):
        self.queries+=1;a,b=np.asarray(a),np.asarray(b)
        if max(abs(a[2]-self.height),abs(b[2]-self.height))>2e-6:return None
        ids=sorted(self.tree.query_ball_point(a[:2],self.max_radius))
        for i in ids:
            c=self.cells[i]
            if np.any(c.lower[:2]>np.minimum(a,b)[:2]) or np.any(c.upper[:2]<np.maximum(a,b)[:2]):continue
            if c.contains([a,b]).all():self.hits+=1;return c
        return None

    def shortcut_path(self,path):
        furthest=np.minimum(np.arange(len(path))+1,len(path)-1)
        for c in self.cells:
            ids=np.flatnonzero(np.all(path[:,:2]>=c.lower[:2],axis=1)&np.all(path[:,:2]<=c.upper[:2],axis=1))
            if len(ids)<2:continue
            self.queries+=1;ids=ids[c.contains(path[ids])]
            if len(ids)>1:furthest[ids]=np.maximum(furthest[ids],ids[-1]);self.hits+=1
        out=[path[0]];i=0
        while i<len(path)-1:i=int(furthest[i]);out.append(path[i])
        self.shortcut_removed+=len(path)-len(out)
        return np.asarray(out,dtype=path.dtype)

    def clear_ground_grid(self,centers,blocked,cell_sizes):
        z=int(np.argmin(abs(centers[0,0,:,2]-self.height)));grid=centers[:,:,z];mask=blocked.copy();half=np.asarray(cell_sizes[:2])/2
        x,y=grid[:,0,0],grid[0,:,1]
        for c in self.cells:
            i=np.flatnonzero((x>=c.lower[0])&(x<=c.upper[0]));j=np.flatnonzero((y>=c.lower[1])&(y<=c.upper[1]))
            if not len(i) or not len(j):continue
            ii,jj=np.meshgrid(i,j,indexing='ij');ii,jj=ii.ravel(),jj.ravel();keep=mask[ii,jj,z];ii,jj=ii[keep],jj[keep]
            if not len(ii):continue
            safe=np.all(grid[ii,jj]@c.A.T<=c.b-np.abs(c.A[:,:2])@half,axis=1)
            self.cleared_voxels+=int(safe.sum());mask[ii[safe],jj[safe],z]=False
        return mask

    def statistics(self):
        return dict(cells=len(self.cells),proposals=self.proposals,rejected=self.rejected,queries=self.queries,hits=self.hits,
                    cleared_voxels=self.cleared_voxels,shortcut_removed=self.shortcut_removed,corridor_hits=self.corridor_hits,
                    bytes=sum(c.A.nbytes+c.b.nbytes+c.center.nbytes+c.lower.nbytes+c.upper.nbytes+c.obstacle_ids.nbytes for c in self.cells))

def support_constraints(domain,a,b):
    if hasattr(domain,'region_for'):return domain.region_for(a,b)
    ids=np.flatnonzero(np.all(np.minimum(a,b)>=domain.region_lower-2e-6,axis=1)&np.all(np.maximum(a,b)<=domain.region_upper+2e-6,axis=1))
    if not len(ids):raise ValueError('ground seed segment is not contained in a common support region')
    i=int(ids[0]);return np.vstack([np.eye(3),-np.eye(3)]),np.r_[domain.region_upper[i],-domain.region_lower[i]]

def install_ground_adapter(planner,domain,atlas=None,*,clear_grid=True,reuse_corridors=True,shortcut_seed=True):
    """Apply identical ground constraints to official baseline and free extension."""
    import torch
    voxel=planner.gsplat_voxel;grid=voxel.grid_centers.cpu().numpy();base=voxel.non_navigable_grid.cpu().numpy().copy()
    if hasattr(domain,'height'):allowed=abs(grid[:,:,:,2]-domain.height)<2e-6
    else:
        allowed=np.zeros(base.shape,bool)
        for low,high in zip(domain.region_lower,domain.region_upper):allowed|=np.all((grid>=low-2e-6)&(grid<=high+2e-6),axis=-1)
    base|=~allowed;enhanced=base.copy()
    if atlas is not None and clear_grid:
        if isinstance(atlas,GroundFreeAtlas):enhanced=atlas.clear_ground_grid(grid,base,voxel.cell_sizes.cpu().numpy())
        else:enhanced=atlas.clear_certified_voxels(grid,base,voxel.cell_sizes.cpu().numpy())
        enhanced|=~allowed
    state=dict(enabled=atlas is not None,grid_cleared=int(np.sum(base&~enhanced)),seed_nodes_before=0,seed_nodes_after=0,corridor_hits=0,collision_set_calls=0,shortcut_ground_rejections=0)
    original_route=voxel.create_path;original_set=planner.collision_set.compute_set_one_step;original_poly=planner.get_polytope_from_outputs
    def route(a,b):
        mask=enhanced if state['enabled'] else base;voxel.non_navigable_grid=torch.as_tensor(mask,device=voxel.device)
        for point in [a,b]:
            index=voxel.get_indices(point)
            if mask[tuple(index.cpu().numpy())]:raise ValueError('ground endpoint blocked in official grid')
        path=original_route(a,b)
        if path is None or len(path)<2:raise ValueError('official ground grid has no path')
        # Pre-aligned endpoint tasks: projection is a failure, not a new task.
        if max(np.linalg.norm(path[0]-a.cpu().numpy()),np.linalg.norm(path[-1]-b.cpu().numpy()))>2e-5:raise ValueError('official initializer moved requested endpoint')
        state['seed_nodes_before']+=len(path)
        if state['enabled'] and shortcut_seed:
            proposed=atlas.shortcut_path(path)
            poses=np.c_[proposed,np.tile([0,0,0,1],(len(proposed),1))]
            if all(domain.segment(x,y) for x,y in zip(poses[:-1],poses[1:])):path=proposed
            else:state['shortcut_ground_rejections']+=1
        if hasattr(domain,'split_support_route'):
            poses=np.c_[path,np.tile([0,0,0,1],(len(path),1))];poses,_=domain.split_support_route(poses);path=poses[:,:3].astype(path.dtype)
        state['seed_nodes_after']+=len(path);return path
    def collision(segment):
        a,b=segment.cpu().numpy()
        if state['enabled'] and reuse_corridors:
            cell=atlas.containing_segment(a,b)
            if cell is not None:
                try:extra=support_constraints(domain,a,b)
                except ValueError:pass
                else:state['corridor_hits']+=1;return dict(native_free_cell=cell,path=segment,ground_support=extra)
        state['collision_set_calls']+=1;return original_set(segment)
    def poly(data):
        segment=data['path'];a,b=segment.cpu().numpy();A_ground,b_ground=support_constraints(domain,a,b)
        if 'native_free_cell' in data:
            c=data['native_free_cell'];A=torch.as_tensor(c.A,dtype=segment.dtype,device=segment.device);B=torch.as_tensor(c.b,dtype=segment.dtype,device=segment.device)
        else:A,B=original_poly(data)
        A_task=torch.as_tensor(A_ground,dtype=A.dtype,device=A.device);b_task=torch.as_tensor(b_ground,dtype=B.dtype,device=B.device)
        eye=torch.eye(3,dtype=A.dtype,device=A.device);bounds=torch.as_tensor(np.r_[domain.hi-domain.body.reach,-domain.lo-domain.body.reach],dtype=B.dtype,device=B.device)
        return torch.cat([A,A_task,eye,-eye]),torch.cat([B,b_task,bounds])
    original_qp=planner.spline_planner.optimize_b_spline
    def qp(polys,a,b):return original_qp(polys*2 if len(polys)==1 else polys,a,b)
    voxel.create_path=route;planner.collision_set.compute_set_one_step=collision;planner.get_polytope_from_outputs=poly;planner.spline_planner.optimize_b_spline=qp
    return state
