"""Shared SE(3) contract for the migrated upstream FOCI and Splat pipelines.

Optimization coordinates are (xyz, rotation vector); output uses xyzw quaternion.
No Euler angles, fixed body radius acceptance, RRT fallback, or sampled-spline
safety claims. Actual polynomial pose spans are recursively bounded.
"""
import heapq
import time
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import comb
from .se3_body import pose,interpolate,angular_distance
from .ellipsoid_constraints import optimized_contact
from .ellipsoid_planner import minkowski_outer
from .se3_planner import triangle_distance_to_origin


def pose6(x):
    x=pose(x)
    return np.r_[x[:3],Rotation.from_quat(x[3:]).as_rotvec()]


def pose7(x):
    x=np.asarray(x,float)
    if x.shape!=(6,) or not np.isfinite(x).all():raise ValueError('finite xyz/rotvec')
    return np.r_[x[:3],Rotation.from_rotvec(x[3:]).as_quat()]


class WorkspacePoseDomain:
    """Unrestricted SO(3), full-body 3D workspace (no ground/gait assumptions)."""
    def __init__(self,body,lo,hi):
        self.body,self.lo,self.hi=body,np.asarray(lo,float),np.asarray(hi,float)

    def __call__(self,p):
        p=pose(p);extent=np.sqrt(np.diag(self.body.shape(p)))
        return bool(np.all(p[:3]-extent>=self.lo) and np.all(p[:3]+extent<=self.hi))

    def segment(self,a,b):
        # Workspace support is continuously bounded with the same rotating
        # envelope as collision edges. Unresolved sweeps are rejected.
        from .ellipsoid_planner import minkowski_outer
        if angular_distance(a,b)<1e-12:
            # Fixed attitude support is constant; convex workspace contains
            # every translated body iff it contains both endpoint bodies.
            return self(a) and self(b)
        stack=[(pose(a),pose(b),0)]
        while stack:
            x,y,depth=stack.pop();p=interpolate(x,y,.5)
            rho=np.linalg.norm(x[:3]-y[:3])/2+2*self.body.reach*np.sin(angular_distance(x,y)/4)
            shape=self.body.shape(p)
            if rho>1e-14:shape=minkowski_outer(shape,np.eye(3)*rho*rho)
            extent=np.sqrt(np.diag(shape))
            if np.all(p[:3]-extent>=self.lo) and np.all(p[:3]+extent<=self.hi):continue
            if not self(p) or depth>=14:return False
            stack.extend([(x,p,depth+1),(p,y,depth+1)])
        return self(a) and self(b)


def unwrap_poses(path):
    """Continuous equivalent exponential coordinates, including passage past pi."""
    out=[];previous=np.zeros(3)
    for p in path:
        v=pose6(p);w=v[3:];theta=np.linalg.norm(w)
        if theta>1e-10:
            axis=w/theta;options=[w+2*np.pi*k*axis for k in range(-2,3)]
            w=min(options,key=lambda a:np.linalg.norm(a-previous))
        v[3:]=w;out.append(v);previous=w
    return np.array(out)


def bernstein_matrix(degree,t):
    t=np.atleast_1d(t);k=np.arange(degree+1)
    return comb(degree,k)[None,:]*(1-t[:,None])**(degree-k)*t[:,None]**k


def split_controls(cp):
    levels=[np.asarray(cp,float)]
    while len(levels[-1])>1:levels.append((levels[-1][1:]+levels[-1][:-1])/2)
    return np.array([x[0] for x in levels]),np.array([x[-1] for x in levels[::-1]])


def bspline_to_bezier(controls,basis_function):
    """Exact cubic span conversion for the audited upstream ncontrols-3 spans."""
    B=bernstein_matrix(3,np.linspace(0,1,4))
    F=np.stack([basis_function(t) for t in np.linspace(0,1,4)])
    return np.array([np.linalg.solve(B,F@controls[i:i+4]) for i in range(len(controls)-3)])


def evaluate_spans(spans,count=41):
    values=[]
    for i,cp in enumerate(spans):
        t=np.linspace(0,1,count,endpoint=i==len(spans)-1)
        values.extend(pose7(x) for x in bernstein_matrix(len(cp)-1,t)@cp)
    return np.asarray(values)


def evaluate_pose_spline(spans,duration,t):
    """Executable pose and WORLD twist at physical time, including endpoints.

    Angular velocity is J_left(rotvec) * d_rotvec/dt, NOT the derivative of
    an Euler angle or raw rotation vector. Uniform span durations match solvers.
    """
    from .se3_refinement import left_jacobian
    if not np.isfinite(t) or duration<=0 or not 0<=t<=duration:
        raise ValueError('time outside spline duration')
    spans=np.asarray(spans);dt=duration/len(spans);i=min(int(t/dt),len(spans)-1)
    u=min(1.,max(0.,(t-i*dt)/dt));cp=spans[i];n=len(cp)-1
    state=bernstein_matrix(n,[u])[0]@cp
    derivative=bernstein_matrix(n-1,[u])[0]@(n*np.diff(cp,axis=0))/dt
    return pose7(state),np.r_[derivative[:3],left_jacobian(state[3:])@derivative[3:]]


def span_envelope(cp,body):
    """Exp is non-expansive from rotation-vector distance to SO(3) distance.

    Control hull bounds both xyz and rotvec polynomial values. Bound uses the
    ACTUAL midpoint attitude, not orientation interpolated between samples.
    """
    mid=bernstein_matrix(len(cp)-1,[.5])[0]@cp;p=pose7(mid)
    trans=float(np.linalg.norm(cp[:,:3]-mid[:3],axis=1).max())
    angle=min(np.pi,float(np.linalg.norm(cp[:,3:]-mid[3:],axis=1).max()))
    rho=trans+2*body.reach*np.sin(angle/2)
    B=body.shape(p);Q=B if rho<1e-14 else minkowski_outer(B,np.eye(3)*rho*rho)
    return p,Q,rho,trans,angle


def certify_spans(spans,collision,domain=None,mesh=None,max_depth=14):
    """Continuous verification of the real spline, optional independent triangles.

    No conversion to sample-to-sample chords. Positive collision witnesses and
    unknown-depth failures are distinguished. Ground support is the declared
    nearest observed nominal-contact heuristic, not leg dynamics.
    """
    body=collision.body;subdivisions=0;free_hits=0
    def visit(cp,depth,ids,tri):
        nonlocal subdivisions,free_hits
        p,Q,rho,trans,angle=span_envelope(cp,body);R=Rotation.from_quat(p[3:]).as_matrix()
        clear=True;reason='uncertified'
        if mesh is None:
            if collision._free_envelope(p[:3],Q):free_hits+=1
            else:
                d=p[:3]-collision.means[ids];length=np.linalg.norm(d,axis=1);n=d/np.maximum(length[:,None],1e-30)
                gap=length-np.sqrt(np.einsum('ni,ij,nj->n',n,Q,n))-np.sqrt(np.einsum('ni,nij,nj->n',n,collision.shapes[ids],n))
                for k in np.flatnonzero(gap<=1e-8):
                    if optimized_contact(d[k],Q,collision.shapes[ids[k]])['value']>1+1e-8:continue
                    if optimized_contact(d[k],body.shape(p),collision.shapes[ids[k]])['value']<=1+1e-8:
                        return False,'native_midpoint_overlap_or_unresolved'
                    clear=False;reason='native_sweep_unresolved'
        else:
            distances=triangle_distance_to_origin((tri-p[:3])@R/body.axes)
            if len(distances) and distances.min()<=1+1e-7:return False,'reference_surface_intersection'
            if len(distances) and distances.min()<=1+rho/body.axes.min()+1e-7:clear=False;reason='reference_sweep_unresolved'
        if domain is not None:
            extent=np.sqrt(np.diag(Q))
            if np.any(p[:3]-extent<domain.lo) or np.any(p[:3]+extent>domain.hi):clear=False;reason='workspace_sweep_unresolved'
            if not domain(p):return False,'domain_midpoint_invalid'
            if hasattr(domain,'control_hull_supported') and not domain.control_hull_supported(cp):
                clear=False;reason='support_region_sweep_unresolved'
            if hasattr(domain,'support'):
                tilt=np.arccos(np.clip(R[2,2],-1,1))
                if tilt+angle>domain.max_tilt+1e-8:clear=False;reason='tilt_sweep_unresolved'
                feet=np.c_[domain.support.feet,np.zeros(len(domain.support.feet))]
                reach=np.linalg.norm(feet,axis=1).max()
                xy=(feet@R.T+p[:3])[:,:2];distance=domain.support.tree.query(xy,workers=1)[0].max()
                if distance+trans+2*reach*np.sin(angle/2)>domain.support.radius:clear=False;reason='support_sweep_unresolved'
                if np.max(np.abs(cp[:,2]-domain.support.z))>.015:clear=False;reason='height_sweep_unresolved'
        if clear:return True,'continuous_actual_spline'
        if depth>=max_depth:return False,reason+'_depth_limit'
        subdivisions+=1;left,right=split_controls(cp)
        ok,why=visit(left,depth+1,ids,tri)
        return visit(right,depth+1,ids,tri) if ok else (ok,why)
    for i,cp in enumerate(spans):
        lo=cp[:,:3].min(0)-body.reach;hi=cp[:,:3].max(0)+body.reach
        ids=np.flatnonzero(np.all(collision.upper>=lo,1)&np.all(collision.lower<=hi,1))
        triangles=None
        if mesh is not None:
            idx=np.flatnonzero(np.all(mesh.upper>=lo,1)&np.all(mesh.lower<=hi,1));triangles=mesh.triangles[idx]
        ok,why=visit(cp,0,ids,triangles)
        if not ok:return dict(valid=False,reason=why,span=i,subdivisions=subdivisions,free_hits=free_hits)
    return dict(valid=True,reason='continuous_actual_spline',subdivisions=subdivisions,free_hits=free_hits)


class PoseAStar:
    """Lazy orientation-lattice A* initializer shared by upstream migrations.

    Exact start/goal orientations, continuous motion checks. Grid is a search
    discretization, not an AABB collision representation. No RRT fallback.
    """
    def __init__(self,collision,domain,spacing=.2,timeout=15):
        self.collision,self.domain=collision,domain;self.spacing=spacing;self.timeout=timeout
        self.lo,self.hi=domain.lo,domain.hi

    def create_path(self,start,goal):
        a,b=pose(start),pose(goal);tick=time.perf_counter();deadline=tick+self.timeout
        check=lambda x,y:self.domain.segment(x,y) and self.collision(x,y)
        if not check(a,a) or not check(b,b):raise ValueError('pose_Astar_endpoint_invalid')
        if check(a,b):self.stats=dict(expanded=0,time_s=time.perf_counter()-tick);return np.array([a,b])
        ground=hasattr(self.domain,'support');bank=[a[3:],b[3:]]
        if ground:
            tilt=self.domain.max_tilt*.7
            angles=[(0,0),(tilt,0),(-tilt,0),(0,tilt),(0,-tilt)]
            for yaw in np.arange(12)*2*np.pi/12:
                for rx,ry in angles:bank.append((Rotation.from_rotvec([rx,ry,0])*Rotation.from_euler('z',yaw)).as_quat())
        else:
            bank.extend(Rotation.create_group('O').as_quat())
        # Preserve the frozen initializer graph, including endpoint aliases.
        # Removing equivalent attitudes changes the six-neighbor topology
        # and tie-breaking; that is NOT a behavior-preserving speedup.
        bank=np.array(bank);dots=np.abs(bank@bank.T);near=np.argsort(-dots,axis=1)[:,1:7]
        origin=self.lo.copy()+self.spacing/2
        if ground:origin[2]=self.domain.support.z
        shape=np.ceil((self.hi-origin)/self.spacing).astype(int)
        if ground:shape[2]=1
        def xyz(state):return origin+self.spacing*np.array(state[:3])
        def value(state):return np.r_[xyz(state),bank[state[3]]]
        def connectors(p,orientation):
            base=np.rint((p[:3]-origin)/self.spacing).astype(int);out=[]
            for dx in (-1,0,1):
                for dy in (-1,0,1):
                    for dz in ([0] if ground else [-1,0,1]):
                        index=base+np.array([dx,dy,dz]);index[2]=0 if ground else index[2]
                        state=tuple(index)+(orientation,)
                        if np.all(index>=0) and np.all(index<shape) and check(p,value(state)):out.append(state)
            return out
        first=connectors(a,0);last=set(connectors(b,1))
        if not first or not last:raise ValueError('pose_Astar_connector_blocked')
        def metric(x,y):return np.linalg.norm(x[:3]-y[:3])+self.collision.body.reach*angular_distance(x,y)
        costs={s:metric(a,value(s)) for s in first};parent={s:None for s in first}
        heap=[(c+metric(value(s),b),c,s) for s,c in costs.items()];heapq.heapify(heap)
        cache={};expanded=0;end=None
        while heap:
            if time.perf_counter()>deadline:raise TimeoutError('pose_Astar_budget')
            _,cost,s=heapq.heappop(heap)
            if cost>costs[s]+1e-12:continue
            expanded+=1;p=value(s)
            if s in last:end=s;break
            if np.linalg.norm(p[:3]-b[:3])<self.spacing*2 and check(p,b):end=s;break
            neighbors=[]
            for dx,dy,dz in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(1,1,0),(1,-1,0),(-1,1,0),(-1,-1,0)]+([] if ground else [(0,0,1),(0,0,-1)]):
                ix=np.array(s[:3])+[dx,dy,dz]
                if np.all(ix>=0) and np.all(ix<shape):neighbors.append(tuple(ix)+(s[3],))
            neighbors.extend(s[:3]+(int(o),) for o in near[s[3]])
            for n in neighbors:
                v=value(n);c=cost+metric(p,v)
                if c>=costs.get(n,np.inf)-1e-12:continue
                key=tuple(sorted([s,n]))
                if key not in cache:cache[key]=check(p,v)
                if not cache[key]:continue
                costs[n]=c;parent[n]=s;heapq.heappush(heap,(c+metric(v,b),c,n))
        if end is None:raise ValueError('pose_Astar_no_path')
        chain=[]
        while end is not None:chain.append(value(end));end=parent[end]
        path=np.vstack([a,chain[::-1],b]);out=[path[0]];i=0
        while i<len(path)-1:
            j=len(path)-1
            while j>i+1 and (time.perf_counter()>deadline or not check(path[i],path[j])):j-=1
            out.append(path[j]);i=j
        self.stats=dict(expanded=expanded,time_s=time.perf_counter()-tick)
        return np.array(out)
