"""Mesh-grounded OMPL-derived translation benchmark, not OMPL SE(3) scores.

All coordinates use a recorded similarity transform, never implicit meters.
Gaussian geometry comes only from native depth integration. Independent mesh
validation operates on the fixed robot ellipsoid, not Gaussian centers.
"""
import hashlib
import heapq
import json
import time
from pathlib import Path

import numpy as np

AXES = np.array([.12, .08, .08])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def ray_scene(triangles):
    import open3d as o3d
    v = np.asarray(triangles, np.float32).reshape(-1,3)
    f = np.arange(len(v), dtype=np.uint32).reshape(-1,3)
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.core.Tensor(v), o3d.core.Tensor(f))
    return scene


def distance(scene, points):
    import open3d as o3d
    p = np.ascontiguousarray(points, dtype=np.float32).reshape(-1,3)
    return scene.compute_distance(o3d.core.Tensor(p), nthreads=2).numpy().astype(float)


class MeshValidator:
    """Fixed-yaw ellipsoid -> unit sphere via whitening the ENTIRE mesh.

    Surface clearance is 1-Lipschitz in whitened coordinates. A spacing-based
    lower bound covers linear segments; no global sample cap or goal slack is
    reused as collision tolerance. Mesh may be open: this tests surface
    avoidance, not solid inside/outside, vehicle dynamics or spline hulls.
    """
    def __init__(self, triangles, lo, hi, axes=AXES):
        self.axes = np.asarray(axes,float)
        self.scene = ray_scene(np.asarray(triangles)/self.axes)
        self.lo,self.hi=np.asarray(lo),np.asarray(hi)

    def validate(self, path, start, goal, goal_tolerance=.10, step=.08):
        if path is None or len(path)<2:
            return dict(valid=False,reason='no_path',minimum_clearance_lower_bound=None)
        xyz=np.asarray(path,float)[:,:3]
        if not np.isfinite(xyz).all():
            return dict(valid=False,reason='nonfinite_path',minimum_clearance_lower_bound=None)
        start_error=float(np.linalg.norm(xyz[0]-start[:3]))
        goal_error=float(np.linalg.norm(xyz[-1]-goal[:3]))
        # Endpoint and bounds checks cannot be bypassed by a collision-free
        # path that actually starts from the wrong location.
        samples=[]
        for a,b in zip(xyz[:-1],xyz[1:]):
            n=max(1,int(np.ceil(np.linalg.norm((b-a)/self.axes)/step)))
            samples.append(a+(b-a)*np.linspace(0,1,n,endpoint=False)[:,None])
        samples=np.vstack(samples+[xyz[-1:]])
        d=distance(self.scene,samples/self.axes)
        lower=float(d.min()-1-step/2)
        reason='ok'
        if np.any(samples<self.lo-1e-6) or np.any(samples>self.hi+1e-6):reason='workspace_violation'
        elif start_error>goal_tolerance:reason='start_error'
        elif goal_error>goal_tolerance:reason='goal_error'
        elif lower<=1e-6:reason='mesh_contact_or_unresolved_margin'
        return dict(valid=reason=='ok',reason=reason,start_error=start_error,goal_error=goal_error,
                    minimum_clearance_lower_bound=lower,samples_checked=len(samples),
                    path_length=float(np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()))


def gaussian_ply(means,covs,path):
    from plyfile import PlyData,PlyElement
    from scipy.spatial.transform import Rotation
    w,v=np.linalg.eigh(covs)
    if np.any(w<=0):raise ValueError('non-SPD export')
    v[:,:,0]*=np.linalg.det(v)[:,None]
    q=Rotation.from_matrix(v).as_quat()
    fields=['x','y','z','scale_0','scale_1','scale_2','rot_0','rot_1','rot_2','rot_3',
            'f_dc_0','f_dc_1','f_dc_2','opacity']
    a=np.zeros(len(means),dtype=[(k,'f4') for k in fields])
    for k,x in zip(fields[:3],np.asarray(means).T):a[k]=x
    for i in range(3):a['scale_'+str(i)]=.5*np.log(w[:,i])
    for i in range(4):a['rot_'+str(i)]=q[:,[3,0,1,2][i]]
    a['opacity']=4.
    PlyData([PlyElement.describe(a,'vertex')]).write(str(path))


def astar(blocked,lo,cell,start,goal,edge_check=None,timeout=10.):
    """Metric six-neighbor A*. Exact endpoints are retained, never snapped away."""
    shape=np.array(blocked.shape)
    s=tuple(np.floor((start-lo)/cell).astype(int));g=tuple(np.floor((goal-lo)/cell).astype(int))
    if np.any(np.array(s)<0) or np.any(np.array(g)<0) or np.any(s>=shape) or np.any(g>=shape):return None
    if blocked[s] or blocked[g]:return None
    frontier=[(0.,0.,s)];scores={s:0.};parents={s:None};deadline=time.monotonic()+timeout
    while frontier:
        _,cost,u=heapq.heappop(frontier)
        if cost>scores[u]:continue
        if u==g:break
        if time.monotonic()>deadline:raise TimeoutError('A* budget')
        for axis in range(3):
            for sign in (-1,1):
                v=list(u);v[axis]+=sign;v=tuple(v)
                if min(v)<0 or np.any(np.array(v)>=shape) or blocked[v]:continue
                nc=cost+cell[axis]
                if nc>=scores.get(v,np.inf):continue
                if edge_check and not edge_check(lo+(np.array(u)+.5)*cell,lo+(np.array(v)+.5)*cell):continue
                scores[v]=nc;parents[v]=u
                heapq.heappush(frontier,(nc+float(np.linalg.norm((np.array(v)-g)*cell)),nc,v))
    if g not in parents:return None
    chain=[];u=g
    while u is not None:chain.append(u);u=parents[u]
    xyz=lo+(np.asarray(chain[::-1])+.5)*cell
    return np.vstack([start,xyz,goal])
