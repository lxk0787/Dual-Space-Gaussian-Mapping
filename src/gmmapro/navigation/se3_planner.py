"""Orientation-aware single-ellipsoid planning, independent RRT-Connect adapter.

Not an official Splat-Nav/FOCI SE(3) implementation. Those frozen translation
baselines remain unchanged; this module supplies a real pose-valued planner.
"""
import time
import itertools
import numpy as np
from scipy.spatial.transform import Rotation
from .se3_body import pose,interpolate,angular_distance


class GroundPoseDomain:
    """Ground-constrained SO(3) body with configurable tilt cap.

    Four nominal projected contacts are an observed-support heuristic, NOT
    articulated leg kinematics, static stability or a gait controller.
    """
    def __init__(self,support,body,lo,hi,tilt_degrees=15):
        self.support,self.body=support,body
        self.lo,self.hi=np.asarray(lo),np.asarray(hi)
        self.max_tilt=np.deg2rad(tilt_degrees)

    def __call__(self,p):
        p=pose(p);R=Rotation.from_quat(p[3:]).as_matrix()
        if R[2,2]<np.cos(self.max_tilt)-1e-10 or abs(p[2]-self.support.z)>.015:return False
        extent=np.sqrt(np.diag(self.body.shape(p)))
        if np.any(p[:3]-extent<self.lo) or np.any(p[:3]+extent>self.hi):return False
        feet=np.c_[self.support.feet,np.zeros(len(self.support.feet))]@R.T+p[:3]
        d,_=self.support.tree.query(feet[:,:2],workers=1)
        return bool(np.max(d)<=self.support.radius)

    def segment(self,a,b):
        # Sampling applies to ground support only; obstacle checking is continuous.
        n=max(2,int(np.ceil((np.linalg.norm(b[:3]-a[:3])+self.body.reach*angular_distance(a,b))/.04))+1)
        a,b=pose(a),pose(b);t=np.linspace(0,1,n)
        ra=Rotation.from_quat(a[3:]);delta=(Rotation.from_quat(b[3:])*ra.inv()).as_rotvec()
        R=(Rotation.from_rotvec(t[:,None]*delta)*ra).as_matrix()
        xyz=(1-t[:,None])*a[:3]+t[:,None]*b[:3]
        extent=np.sqrt((R*R)@(self.body.axes**2))
        if (np.any(R[:,2,2]<np.cos(self.max_tilt)-1e-10) or np.any(abs(xyz[:,2]-self.support.z)>.015)
                or np.any(xyz-extent<self.lo) or np.any(xyz+extent>self.hi)):return False
        feet=np.c_[self.support.feet,np.zeros(len(self.support.feet))]
        world=np.einsum('nj,tij->tni',feet,R)+xyz[:,None,:]
        distances=self.support.tree.query(world[:,:,:2].reshape(-1,2),workers=1)[0]
        return bool(np.max(distances)<=self.support.radius)

    def sample(self,rng,rotate=True):
        point=self.support.points[rng.integers(len(self.support.points))].copy()
        point[2]=self.support.z
        if rotate:
            yaw=rng.uniform(-np.pi,np.pi)
            tilt=self.max_tilt*np.sqrt(rng.random());az=rng.uniform(-np.pi,np.pi)
            q=(Rotation.from_rotvec([tilt*np.cos(az),tilt*np.sin(az),0])*Rotation.from_euler('z',yaw)).as_quat()
        else:q=np.array([0.,0.,0.,1.])
        return np.r_[point,q]


def plan_se3(start,goal,collision,domain,*,seed=0,timeout=15,rotate=True,
             translation_step=.25,rotation_step=.35,goal_bias=.15,
             max_iterations=100000,on_first_solution=None):
    """Bidirectional pose RRT-Connect; exact endpoints, deterministic RNG.

    Every accepted edge checks continuous translation AND SLERP rotation.
    No voxel conversion and no circumsphere in the collision acceptance test.
    Fixed-orientation control uses the same code and collision model.
    timeout=None and max_iterations=None remove both search limits. Once a
    solution exists, expiration during optional shortcutting returns a valid
    best-so-far polyline instead of incorrectly discarding the solution.
    on_first_solution receives a copy before any optional simplification.
    """
    a,b=pose(start),pose(goal);rng=np.random.default_rng(seed)
    if not rotate and angular_distance(a,b)>1e-9:raise ValueError('fixed control cannot change endpoint orientation')
    if timeout is not None and (not np.isfinite(timeout) or timeout<0):raise ValueError('nonnegative finite timeout or None')
    if max_iterations is not None and (not isinstance(max_iterations,int) or max_iterations<0):raise ValueError('nonnegative integer iteration limit or None')
    tick=time.perf_counter();checks=0;deadline=None if timeout is None else tick+timeout
    def check(x,y):
        nonlocal checks
        if deadline is not None and time.perf_counter()>deadline:raise TimeoutError('SE3 RRT time budget')
        checks+=1
        return domain.segment(x,y) and collision(x,y)
    if not check(a,a) or not check(b,b):raise ValueError('SE3 endpoint invalid')
    if check(a,b):
        path=np.array([a,b]);elapsed=time.perf_counter()-tick
        details=dict(iterations=0,edge_checks=checks,query_s=elapsed,first_solution_s=elapsed,shortcut_s=0.,shortcut_timed_out=False,nodes=2)
        if on_first_solution is not None:on_first_solution(path.copy(),details.copy())
        return path,details
    trees=[([a],[-1]),([b],[-1])]
    def extend(tree,target):
        points,parents=tree;ps=np.asarray(points)
        dot=np.abs(ps[:,3:]@target[3:]);angles=2*np.arccos(np.clip(dot,0,1))
        i=int(np.argmin(np.linalg.norm(ps[:,:3]-target[:3],axis=1)+collision.body.reach*angles))
        d=np.linalg.norm(points[i][:3]-target[:3]);angle=angular_distance(points[i],target)
        t=min(1.,translation_step/max(d,1e-12),rotation_step/max(angle,1e-12))
        new=interpolate(points[i],target,t)
        if not check(points[i],new):return None,False
        points.append(new);parents.append(i)
        return len(points)-1,t>=1-1e-12
    def chain(tree,i):
        values=[]
        while i>=0:values.append(tree[0][i]);i=tree[1][i]
        return values[::-1]
    for iteration in (itertools.count() if max_iterations is None else range(max_iterations)):
        side=iteration%2;T,U=trees[side],trees[1-side]
        target=U[0][0] if rng.random()<goal_bias else domain.sample(rng,rotate)
        if not rotate:target[3:]=a[3:]
        i,_=extend(T,target)
        if i is None:continue
        for _ in range(10000):
            j,hit=extend(U,T[0][i])
            if j is None:break
            if hit:
                left,right=chain(T,i),chain(U,j)
                path=left+right[-2::-1]
                if side:path=path[::-1]
                found=time.perf_counter()-tick;search_checks=checks
                if on_first_solution is not None:
                    on_first_solution(np.array(path),dict(first_solution_s=found,iterations=iteration+1,edge_checks=search_checks,nodes=sum(len(t[0]) for t in trees)))
                # Deterministic shortcutting, full pose checks (never xyz-only).
                shortcut_tick=time.perf_counter();out=[path[0]];u=0;expired=False
                try:
                    while u<len(path)-1:
                        v=len(path)-1
                        while v>u+1 and not check(path[u],path[v]):v-=1
                        out.append(path[v]);u=v
                except TimeoutError:
                    # out is certified up to path[u]; the original suffix was
                    # certified during tree construction. Never lose that route.
                    out.extend(path[u+1:]);expired=True
                return np.array(out),dict(iterations=iteration+1,edge_checks=checks,search_edge_checks=search_checks,
                    nodes=sum(len(t[0]) for t in trees),query_s=time.perf_counter()-tick,
                    first_solution_s=found,shortcut_s=time.perf_counter()-shortcut_tick,shortcut_timed_out=expired)
    raise TimeoutError('SE3 RRT iteration budget')


def triangle_distance_to_origin(triangles):
    """Exact point/triangle distances, including degenerate triangles, in float64."""
    tri=np.asarray(triangles,float).reshape(-1,3,3)
    if not len(tri):return np.empty(0)
    a,b,c=tri[:,0],tri[:,1],tri[:,2];u=b-a;v=c-a
    uu=np.sum(u*u,1);vv=np.sum(v*v,1);uv=np.sum(u*v,1)
    au=-np.sum(a*u,1);av=-np.sum(a*v,1);det=uu*vv-uv*uv
    good=det>1e-24
    s=np.divide(au*vv-av*uv,det,out=np.zeros(len(tri)),where=good)
    t=np.divide(av*uu-au*uv,det,out=np.zeros(len(tri)),where=good)
    inside=good&(s>=0)&(t>=0)&(s+t<=1)
    answer=np.where(inside,np.linalg.norm(a+s[:,None]*u+t[:,None]*v,axis=1),np.inf)
    for x,y in [(a,b),(b,c),(c,a)]:
        d=y-x;den=np.sum(d*d,1)
        f=np.clip(np.divide(-np.sum(x*d,1),den,out=np.zeros(len(tri)),where=den>1e-30),0,1)
        answer=np.minimum(answer,np.linalg.norm(x+f[:,None]*d,axis=1))
    return answer


class SE3MeshValidator:
    """Independent complete triangle-surface test for the rotating ellipsoid.

    At each recursive midpoint whiten local reference triangles by the actual
    attitude and body axes. The sweep is bounded by a unit ball enlarged by
    rho/a_min. No Open3D float32 or orientation discretization is used here.
    Open meshes provide surface avoidance, NOT watertight solid membership.
    """
    def __init__(self,triangles,body,lo,hi,max_depth=12):
        self.triangles=np.asarray(triangles,float);self.body=body
        self.lo,self.hi=np.asarray(lo),np.asarray(hi);self.max_depth=max_depth
        self.lower=self.triangles.min(1);self.upper=self.triangles.max(1)

    def segment(self,a,b):
        a,b=pose(a),pose(b);r=self.body.reach
        ids=np.flatnonzero(np.all(self.upper>=np.minimum(a[:3],b[:3])-r,1)&np.all(self.lower<=np.maximum(a[:3],b[:3])+r,1))
        tri=self.triangles[ids]
        def visit(x,y,depth):
            mid=interpolate(x,y,.5);R=Rotation.from_quat(mid[3:]).as_matrix()
            rho=np.linalg.norm(y[:3]-x[:3])/2+2*r*np.sin(angular_distance(x,y)/4)
            ext=np.sqrt(np.diag(self.body.shape(mid)))
            bounds=np.all(mid[:3]-ext-rho>=self.lo)&np.all(mid[:3]+ext+rho<=self.hi)
            dist=triangle_distance_to_origin((tri-mid[:3])@R/self.body.axes)
            clear=not len(dist) or dist.min()>1+rho/self.body.axes.min()+1e-7
            if bounds and clear:return True
            if (len(dist) and dist.min()<=1+1e-7) or depth>=self.max_depth:return False
            return visit(x,mid,depth+1) and visit(mid,y,depth+1)
        return visit(a,b,0)

    def validate(self,path,start,goal):
        if path is None or len(path)<2:return dict(valid=False,reason='no_path')
        path=np.asarray([pose(p) for p in path]);start,goal=pose(start),pose(goal)
        errors=[np.linalg.norm(path[0,:3]-start[:3]),np.linalg.norm(path[-1,:3]-goal[:3]),
                angular_distance(path[0],start),angular_distance(path[-1],goal)]
        clear=max(errors)<1e-5 and all(self.segment(a,b) for a,b in zip(path[:-1],path[1:]))
        return dict(valid=bool(clear),reason='ok' if clear else 'surface_workspace_or_endpoint_rejected',
                    endpoint_errors=errors,path_length=float(np.linalg.norm(np.diff(path[:,:3],axis=0),axis=1).sum()),
                    rotation_length_rad=sum(angular_distance(a,b) for a,b in zip(path[:-1],path[1:])))
