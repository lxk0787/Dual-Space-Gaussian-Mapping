"""Compile measured ramp support into a map layer; use official grid search.

No SurfaceRoadmap, no per-edge Python collision search, no flattening/deletion
of native occupied observations. Official GSplatVoxel creates the obstacle
grid; support/free certificates constrain it before the official Dijkstra.
"""
from collections import defaultdict
import time
import numpy as np


def grid_spec(centers,spacing=(.1,.1,.06),padding=.5):
    centers=np.asarray(centers,float);step=np.asarray(spacing,float)
    if centers.ndim!=2 or centers.shape[1]!=3 or not len(centers) or not np.isfinite(centers).all() or step.shape!=(3,) or np.any(step<=0):
        raise ValueError('Finite measured support and positive 3D grid spacing required')
    # Centers at integer step multiples; floor cells at .2n+.1 and capture
    # start at z=0 are not needlessly shifted by a half-grid phase.
    lower=np.floor((centers.min(0)-padding)/step)*step-step/2
    resolution=np.ceil((centers.max(0)+padding-lower)/step).astype(int)
    return lower,lower+resolution*step,resolution


def rasterize_support(domain,origin,step,shape,*,batch_points=500000,whole_voxel=True):
    """Mark whole voxels contained in an exact support prism, including ramps.

    AABB intersection proposes indices only; tilted halfspaces, eroded by the
    exact box support |A| half-size, determine acceptance. No height averaging,
    unseen-gap fill, or single-valued heightmap across overlapping levels.
    """
    origin,step=np.asarray(origin,float),np.asarray(step,float);shape=np.asarray(shape,int)
    if origin.shape!=(3,) or step.shape!=(3,) or shape.shape!=(3,) or np.any(step<=0) or np.any(shape<=0):raise ValueError('Invalid regular map grid')
    A=np.asarray(domain.region_A);b=np.asarray(domain.region_b)
    first=np.maximum(0,np.ceil((domain.region_lower-origin)/step-1e-9).astype(int))
    last=np.minimum(shape-1,np.floor((domain.region_upper-origin)/step+1e-9).astype(int))
    groups=defaultdict(list)
    for i,size in enumerate(last-first+1):
        if np.all(size>0):groups[tuple(size)].append(i)
    answer=np.zeros(tuple(shape),bool)
    for size,regions in sorted(groups.items()):
        offsets=np.stack(np.meshgrid(*(np.arange(n) for n in size),indexing='ij'),axis=-1).reshape(-1,3)
        count=max(1,batch_points//len(offsets))
        for start in range(0,len(regions),count):
            ids=np.asarray(regions[start:start+count]);indices=first[ids,None,:]+offsets
            points=origin+indices*step
            rhs=b[ids]-(np.einsum('bij,j->bi',abs(A[ids]),step/2) if whole_voxel else 0)
            valid=np.all(np.einsum('bkj,bij->bki',points,A[ids])<=rhs[:,None,:]+1e-10,axis=2)
            picked=indices[valid];answer[tuple(picked.T)]=True
    return answer


def sphere_separated(points,means,covariances,radius,*,device='cpu',margin=2e-5):
    """Batched sufficient analytic support-plane proof, not a sampled surface.

    KKT iterations only PROPOSE a direction. Positive exact support-plane gap
    proves separation regardless of convergence; unresolved means blocked.
    """
    import torch
    p=torch.as_tensor(points,dtype=torch.float64,device=device);m=torch.as_tensor(means,dtype=torch.float64,device=device)
    Q=torch.as_tensor(covariances,dtype=torch.float64,device=device);q,V=torch.linalg.eigh(Q)
    x=torch.einsum('nji,nj->ni',V,p-m);inside=torch.sum(x*x/q,dim=1)<=1
    low=torch.zeros(len(x),dtype=x.dtype,device=device);high=torch.sqrt(torch.sum(q*x*x,dim=1))
    for _ in range(48):
        mid=(low+high)/2;outside=torch.sum(q*x*x/(q+mid[:,None])**2,dim=1)>1
        low=torch.where(outside,mid,low);high=torch.where(outside,high,mid)
    n=x-q*x/(q+high[:,None]);length=torch.linalg.vector_norm(n,dim=1)
    gap=(torch.sum(n*x,dim=1)-torch.sqrt(torch.sum(q*n*n,dim=1)))/torch.clamp(length,min=1e-30)-radius
    return ((gap>margin)&(~inside)&torch.isfinite(gap)).cpu().numpy()


def exact_center_mask(supported,origin,step,means,covariances,radius,device,*,batch_pairs=150000):
    """Compile body-center occupied field once, not during individual searches.

    Native inflated AABBs enumerate EVERY potentially colliding Gaussian.
    Positive support separation against every candidate is required. Search
    centers are proposals; actual edges/splines still require continuous proof.
    """
    extent=np.sqrt(np.diagonal(covariances,axis1=1,axis2=2))+radius+2e-5
    shape=np.array(supported.shape);first=np.maximum(0,np.ceil((means-extent-origin)/step-1e-10).astype(int))
    last=np.minimum(shape-1,np.floor((means+extent-origin)/step+1e-10).astype(int));groups=defaultdict(list)
    for i,size in enumerate(last-first+1):
        if np.all(size>0):groups[tuple(size)].append(i)
    blocked=np.zeros(supported.shape,bool);tested=0;start=time.perf_counter()
    for size,gaussians in sorted(groups.items()):
        offsets=np.stack(np.meshgrid(*(np.arange(n) for n in size),indexing='ij'),axis=-1).reshape(-1,3)
        batch=max(1,batch_pairs//len(offsets))
        for begin in range(0,len(gaussians),batch):
            ids=np.asarray(gaussians[begin:begin+batch]);indices=(first[ids,None,:]+offsets).reshape(-1,3)
            parents=np.repeat(ids,len(offsets));valid=supported[tuple(indices.T)]&(~blocked[tuple(indices.T)])
            indices=indices[valid];parents=parents[valid]
            if not len(indices):continue
            safe=sphere_separated(origin+indices*step,means[parents],covariances[parents],radius,device=device)
            bad=indices[~safe];blocked[tuple(bad.T)]=True;tested+=len(indices)
    return blocked,dict(exact_body_candidate_pairs=tested,compile_s=time.perf_counter()-start,
                        criterion='positive exact ellipsoid support-plane gap for spherical body; unknown blocks')


def clear_with_free_certificates(blocked,supported,origin,step,atlas):
    """Clear conservative occupied AABBs ONLY with whole-voxel certificates.

    Occupied body-aware halfspaces plus exact native-free SOC on every voxel
    corner. No free-only override and no finite path-point safety assumption.
    """
    shape=np.asarray(blocked.shape);corners=np.array([[a,b,c] for a in [-.5,.5] for b in [-.5,.5] for c in [-.5,.5]])*step
    result=blocked.copy();cleared=0
    for cell in atlas.cells:
        lo=np.maximum(0,np.ceil((cell.lower-origin)/step).astype(int));hi=np.minimum(shape-1,np.floor((cell.upper-origin)/step).astype(int))
        if np.any(hi<lo):continue
        slices=tuple(slice(a,b+1) for a,b in zip(lo,hi));local=np.argwhere(result[slices]&supported[slices])
        for start in range(0,len(local),30000):
            indices=local[start:start+30000]+lo;center=origin+indices*step
            plane=np.all(center@cell.A.T<=cell.b-abs(cell.A)@(step/2)-1e-10,axis=1)
            good=np.flatnonzero(plane)
            if not len(good):continue
            vertices=center[good,None,:]+corners
            conic=np.all(np.linalg.norm((vertices-cell.center)@cell.transform.T,axis=2)<=1-1e-10,axis=1)
            selected=indices[good[conic]];result[tuple(selected.T)]=False;cleared+=len(selected)
    return result,cleared


def make_native_planner(occupied,free,domain,device='cuda:0',spacing=(.1,.1,.06),*,use_free=True):
    """Complete official GSplatVoxel/SplatPlan plus the frozen BEST SOCP terms."""
    import sys,torch
    from gmmapro.navigation.ground_splat_free import UPSTREAM,support_constraints
    from gmmapro.navigation.splatnav_comparison import gsplat
    from gmmapro.navigation.free_conic_splat import ConicFreeAtlas
    from gmmapro.navigation.sparse_free_spline import SparseFreeSplineEquations
    from .ground_surface import SphereIndexedCollision
    sys.path.insert(0,str(UPSTREAM));import splatplan.splatplan as official
    from initialization.grid_utils import GSplatVoxel
    from splatplan.spline_utils import SplinePlanner
    dtype=torch.float64;tensor=lambda x:torch.as_tensor(x,dtype=dtype,device=device)
    lower,upper,resolution=grid_spec(domain.centers,spacing)
    native=gsplat(occupied['means'],occupied['covariances']*4)
    for k,v in vars(native).items():setattr(native,k,v.to(device=device,dtype=dtype))
    started=time.perf_counter();spline=SplinePlanner(spline_deg=6,device=torch.device(device))
    # Do NOT monkeypatch official.GSplatVoxel with a project graph initializer.
    # The original constructor hardcodes the memory-heavy Unfold variant.
    # Select its EXISTING unfold=False option through a thin subclass, retaining
    # original rasterization, radius inflation and create_path implementations.
    class MapLayerVoxel(GSplatVoxel):
        def create_navigable_grid(self,*args,**kwargs):
            return super().create_navigable_grid(unfold=False)
    previous_dtype=torch.get_default_dtype()
    previous_voxel=official.GSplatVoxel
    try:
        torch.set_default_dtype(torch.float64)
        official.GSplatVoxel=MapLayerVoxel
        planner=official.SplatPlan(native,dict(radius=domain.body.reach,vmax=1.,amax=1.),
                                  dict(lower_bound=tensor(lower),upper_bound=tensor(upper),resolution=torch.as_tensor(resolution,device=device)),spline,torch.device(device))
    finally:
        official.GSplatVoxel=previous_voxel
        torch.set_default_dtype(previous_dtype)
    if not isinstance(planner.gsplat_voxel,GSplatVoxel):raise TypeError('Expected genuine official GSplatVoxel')
    planner.coordinate_dtype=dtype;planner.save_polytope=lambda *a,**k:None
    voxel=planner.gsplat_voxel;origin=voxel.grid_centers[0,0,0].cpu().numpy();step=voxel.cell_sizes.cpu().numpy()
    native_grid_s=time.perf_counter()-started;start=time.perf_counter()
    # Grid centers are a search PROPOSAL layer, not a cell safety certificate.
    # Full seed support and complete final curve certification remain mandatory.
    support=rasterize_support(domain,origin,step,resolution,whole_voxel=False)
    official_mask=voxel.non_navigable_grid.cpu().numpy()
    occupied_mask,exact_stats=exact_center_mask(support,origin,step,occupied['means'],occupied['covariances']*4,domain.body.reach,device)
    atlas=ConicFreeAtlas(occupied['means'],occupied['covariances']*4,
        free['means'],free['covariances'],free['component_ids'],domain.lo,domain.hi,radius=domain.body.reach,max_cells=2048 if use_free else 0)
    # Match the frozen best candidate: free domains enter corridor/SOCP math,
    # not a heuristic grid reopening policy. Exact occupied map compilation
    # above replaces conservative AABB representation, not its safety level.
    mask,cleared=occupied_mask.copy(),0
    mask|=~support;voxel.non_navigable_grid=torch.as_tensor(mask,device=device)
    preparation_s=time.perf_counter()-start
    # Official astar3D is a CPU C-extension. Keep its immutable inputs on CPU
    # once, rather than transferring the full 3D center grid every query.
    voxel.grid_centers=voxel.grid_centers.cpu()
    voxel.non_navigable_grid=voxel.non_navigable_grid.cpu()
    voxel.cell_sizes=voxel.cell_sizes.cpu()
    if device.startswith('cuda'):
        import gc
        gc.collect();torch.cuda.empty_cache()
    original_route=voxel.create_path;original_set=planner.collision_set.compute_set_one_step;original_poly=planner.get_polytope_from_outputs
    state=dict(enabled=use_free,corridor_hits=0,collision_set_calls=0);collision=SphereIndexedCollision(domain.body,occupied['means'],occupied['covariances']*4)
    diagnostics=dict(initializer='official GSplatVoxel existing unfold=False memory option + original astar3D/dijkstra3d, not SurfaceRoadmap',
        grid_shape=resolution.tolist(),spacing_m=step.tolist(),origin=origin.tolist(),supported_voxels=int(support.sum()),
        navigable_voxels=int((~mask).sum()),certified_free_cleared_voxels=cleared,
        official_grid_build_s=native_grid_s,support_and_free_compile_s=preparation_s,occupied_or_semantic_geometry_mutated=False,
        exact_occupied=exact_stats,official_aabb_blocked_supported=int((official_mask&support).sum()),
        exact_occupied_blocked_supported=int((occupied_mask&support).sum()),
        initializer_inputs_cached_on_cpu=True,
        map_layer='precompiled measured-ramp body-center candidate field; not a whole-voxel certificate; native occupied observations retained')
    def connector(point):
        center=np.rint((point-origin)/step).astype(int);offset=np.stack(np.meshgrid(*[np.arange(-2,3)]*3,indexing='ij'),axis=-1).reshape(-1,3)
        indices=center+offset;valid=np.all(indices>=0,axis=1)&np.all(indices<resolution,axis=1);indices=indices[valid]
        indices=indices[~mask[tuple(indices.T)]];xyz=origin+indices*step
        for j in np.argsort(np.linalg.norm(xyz-point,axis=1),kind='stable')[:16]:
            a,b=np.r_[point,[0,0,0,1]],np.r_[xyz[j],[0,0,0,1]]
            if domain.segment(a,b) and collision(a,b):return xyz[j]
        raise ValueError('No safe exact-endpoint connector to official ramp grid')
    def route(a,b):
        start,goal=a.detach().cpu().numpy(),b.detach().cpu().numpy();s,g=connector(start),connector(goal)
        path=original_route(torch.as_tensor(s,dtype=dtype),torch.as_tensor(g,dtype=dtype))
        if path is None or len(path)<1:raise ValueError('Official native ramp grid has no path')
        path=np.vstack([start,path,goal]);path=path[np.r_[True,np.linalg.norm(np.diff(path,axis=0),axis=1)>1e-10]]
        # Compress collinear regular-grid runs, not a separate planner.
        if len(path)>2:
            d=np.diff(path,axis=0);d/=np.maximum(np.linalg.norm(d,axis=1)[:,None],1e-12)
            keep=np.r_[True,np.linalg.norm(np.diff(d,axis=0),axis=1)>1e-7,True];path=path[keep]
        poses=np.c_[path,np.tile([0,0,0,1],(len(path),1))];poses,_=domain.split_support_route(poses)
        diagnostics['last_seed_points']=len(poses);return poses[:,:3]
    def collision_set(segment):
        if use_free:
            cell=atlas.containing_segment(*segment.detach().cpu().numpy())
            if cell is not None:state['corridor_hits']+=1;return dict(native_free_cell=cell,path=segment)
        state['collision_set_calls']+=1;return original_set(segment)
    def poly(data):
        if 'native_free_cell' in data:cell=data['native_free_cell'];A,b=tensor(cell.A),tensor(cell.b)
        else:A,b=original_poly(data)
        ag,bg=support_constraints(domain,*data['path'].detach().cpu().numpy())
        # Preserve the best sparse-equivalent adapter's exact row contract:
        # occupied planes + 6 corridor bounds + support + 6 workspace bounds.
        room=np.r_[domain.hi-domain.body.reach,-domain.lo-domain.body.reach]
        return torch.cat([A,tensor(ag),tensor(np.vstack([np.eye(3),-np.eye(3)]))]),torch.cat([b,tensor(bg),tensor(room)])
    voxel.create_path=route;planner.collision_set.compute_set_one_step=collision_set;planner.get_polytope_from_outputs=poly
    original_opt=spline.optimize_b_spline;spline.optimize_b_spline=lambda ps,a,b:original_opt(ps*2 if len(ps)==1 else ps,a,b)
    equations=SparseFreeSplineEquations(planner,atlas,state,free,domain,metric_weight=.001,conic=True,
                                        clearance_margin=.1*domain.body.reach,clearance_weight=100.)
    return planner,equations,spline,atlas,diagnostics,support,mask
