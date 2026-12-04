"""HRM-inspired pose slices and native-free witnesses (not official HRM).

Ellipsoidal Minkowski OUTER bounds generate safe sweep intervals. Every graph
edge still passes continuous SLERP-body collision certification. Free proposals
are occupied-clipped cells, never raw probability or semantic information.
"""
import heapq
import time
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .se3_body import pose, angular_distance, interpolate, SE3Collision
from .ellipsoid_constraints import SweptCertificate


def free_intervals(intervals, lower, upper, margin=1e-6):
    """Complement of a union of closed blocked intervals, stable and clipped."""
    values=sorted((max(lower,float(a)),min(upper,float(b))) for a,b in intervals if b>=lower and a<=upper and b>=a)
    result=[];cursor=lower
    for a,b in values:
        if a>cursor+2*margin:result.append((cursor+margin,a-margin))
        cursor=max(cursor,b)
    if upper>cursor+2*margin:result.append((cursor+margin,upper-margin))
    return result


def line_blocked_intervals(anchor, axis, means, inverses):
    """Intersection of several Minkowski outer ellipsoids per obstacle.

    Each outer shape contains the true Minkowski sum. Their intersection also
    contains it; complement intervals are conservative free configuration space.
    inverses: [number of outer bounds, obstacles, 3, 3].
    """
    d=np.asarray(anchor)-means
    aa=inverses[:,:,axis,axis]
    bb=np.einsum('bni,ni->bn',inverses[:,:,axis,:],d)
    cc=np.einsum('ni,bnij,nj->bn',d,inverses,d)-1
    disc=bb*bb-aa*cc
    root=np.sqrt(np.maximum(disc,0))
    lo=np.max((-bb-root)/aa,axis=0)+anchor[axis]
    hi=np.min((-bb+root)/aa,axis=0)+anchor[axis]
    good=np.all(disc>=0,axis=0)&(hi>=lo)
    return np.c_[lo[good],hi[good]]


class FreeBridgeCollision(SE3Collision):
    """Directional whole-edge certificate, with unchanged occupied fallback."""
    def __init__(self,body,means,shapes,atlas):
        super().__init__(body,means,shapes)
        self.free_atlas=atlas;self.free_candidates=0

    def segment(self,a,b):
        a,b=pose(a),pose(b);atlas=self.free_atlas
        if atlas is not None:
            mid=interpolate(a,b,.5);theta=angular_distance(a,b)
            ids=sorted(atlas.tree.query_ball_point(mid[:3],atlas.max_radius))
            for i in ids:
                c=atlas.cells[i]
                if np.any(np.minimum(a[:3],b[:3])<c.lower) or np.any(np.maximum(a[:3],b[:3])>c.upper):continue
                self.free_candidates+=1
                # Support Lipschitz bound in attitude: ||R-Rmid|| <= theta/2.
                support=self.body.support(mid,c.A)+self.body.reach*theta/2*np.linalg.norm(c.A,axis=1)
                if np.all(np.maximum(c.A@a[:3],c.A@b[:3])+support<c.b-1e-8):
                    self.calls+=1;self.free_hits+=1;atlas.hits+=1
                    return SweptCertificate(True,'free_directional_slerp_bridge',0)
        return super().segment(a,b)


class SliceRoadmap:
    """Deterministic sweep witnesses + lazy pose-neighbor A*.

    HRM ideas: orientation slices / free-interval witnesses / cross-slice edges.
    Differences: analytic outer-bound intervals (not meshed exact Minkowski),
    kNN graph (not official adjacent sweep lines), rigorous recursive SLERP
    validation (not a finite TFE interpolation claim). All build time charged.
    """
    def __init__(self,collision,domain,*,atlas=None,spacing=.55,timeout=15.,max_per_slice=160):
        self.collision,self.domain,self.atlas=collision,domain,atlas
        self.spacing,self.timeout,self.max_per_slice=spacing,timeout,max_per_slice
        self.stats={}

    def create_path(self,start,goal):
        a,b=pose(start),pose(goal);tick=time.perf_counter();deadline=tick+self.timeout
        checked=0
        def check(x,y):
            nonlocal checked
            if time.perf_counter()>deadline:raise TimeoutError('slice_roadmap_budget')
            checked+=1
            return self.domain.segment(x,y) and self.collision(x,y)
        if not check(a,a) or not check(b,b):raise ValueError('slice_endpoint_invalid')
        if check(a,b):self.stats=dict(nodes=2,edge_checks=checked,build_s=0.);return np.array([a,b])
        bank=np.vstack([a[3:],b[3:],Rotation.create_group('I').as_quat()])
        # Keep endpoints exactly; do not identify equivalent physical attitudes.
        poses=[a,b];groups=[];free_nodes=0;body=self.collision.body
        for q in bank:
            if time.perf_counter()>deadline:raise TimeoutError('slice_build_budget')
            B=body.shape(np.r_[np.zeros(3),q]);ext=np.sqrt(np.diag(B));lo=self.domain.lo+ext;hi=self.domain.hi-ext
            Q=self.collision.shapes
            ratio=np.sqrt(np.trace(Q,axis1=1,axis2=2)/np.trace(B))
            outer=np.array([(1+1/(ratio*k))[:,None,None]*Q+(1+ratio*k)[:,None,None]*B for k in [.25,1.,4.]])
            inv=np.linalg.inv(outer);points=[]
            # Three sweep directions avoid a privileged passage orientation.
            for axis in range(3):
                others=[j for j in range(3) if j!=axis]
                grids=[np.linspace(lo[j],hi[j],max(2,int(np.ceil((hi[j]-lo[j])/self.spacing))+1)) for j in others]
                for u in grids[0]:
                    for v in grids[1]:
                        if time.perf_counter()>deadline:raise TimeoutError('slice_build_budget')
                        anchor=np.zeros(3);anchor[others]=[u,v]
                        intervals=line_blocked_intervals(anchor,axis,self.collision.means,inv)
                        for low,high in free_intervals(intervals,lo[axis],hi[axis]):
                            p=anchor.copy();p[axis]=(low+high)/2;points.append(p)
            if len(points)>self.max_per_slice:
                points=np.asarray(points)[np.linspace(0,len(points)-1,self.max_per_slice,dtype=int)].tolist()
            if self.atlas is not None:
                # Native centers are query-independent witnesses; exact eroded
                # cell support rejects centers unable to contain this attitude.
                for c in self.atlas.cells:
                    if np.all(c.A@c.center+body.support(np.r_[c.center,q],c.A)<c.b-1e-7):
                        points.append(c.center);free_nodes+=1
            points=np.unique(np.round(np.asarray(points).reshape(-1,3),9),axis=0)
            ids=np.arange(len(poses),len(poses)+len(points));groups.append(ids)
            poses.extend(np.c_[points,np.tile(q,(len(points),1))])
        values=np.asarray(poses);trees=[cKDTree(values[ids,:3]) for ids in groups];global_tree=cKDTree(values[:,:3])
        group_of=np.r_[-1,-1,np.concatenate([np.full(len(g),i) for i,g in enumerate(groups)])]
        near=np.argsort(-np.abs(bank@bank.T),axis=1)[:,1:7]
        cache={};cost={0:0.};parent={0:None};heap=[(np.linalg.norm(a[:3]-b[:3]),0.,0)]
        build_s=time.perf_counter()-tick;expanded=0
        def metric(x,y):return np.linalg.norm(x[:3]-y[:3])+body.reach*angular_distance(x,y)
        while heap:
            if time.perf_counter()>deadline:raise TimeoutError('slice_search_budget')
            _,g,u=heapq.heappop(heap)
            if g>cost[u]+1e-12:continue
            if u==1:break
            expanded+=1;gu=group_of[u];neighbors={1}
            if gu<0:
                # Spatial candidates from every orientation, not only repeated
                # quaternions at one xyz coordinate from a global kNN query.
                for i,tree in enumerate(trees):
                    if len(groups[i]):neighbors.update(groups[i][np.atleast_1d(tree.query(values[u,:3],k=min(3,len(groups[i])))[1])].tolist())
            else:
                for i in [gu]+near[gu].tolist():
                    if not len(groups[i]):continue
                    k=min(12 if i==gu else 2,len(groups[i]))
                    neighbors.update(groups[i][np.atleast_1d(trees[i].query(values[u,:3],k=k)[1])].tolist())
            for v in sorted(neighbors-{u}):
                candidate=g+metric(values[u],values[v])
                if candidate>=cost.get(v,np.inf)-1e-12:continue
                key=tuple(sorted([u,v]))
                if key not in cache:cache[key]=check(values[u],values[v])
                if not cache[key]:continue
                cost[v]=candidate;parent[v]=u
                heapq.heappush(heap,(candidate+metric(values[v],b),candidate,v))
        if 1 not in parent:raise ValueError('slice_graph_disconnected')
        path=[];u=1
        while u is not None:path.append(values[u]);u=parent[u]
        path=path[::-1];out=[path[0]];u=0
        while u<len(path)-1:
            v=len(path)-1
            while v>u+1 and (time.perf_counter()>deadline or not check(path[u],path[v])):v-=1
            out.append(path[v]);u=v
        self.stats=dict(nodes=len(values),expanded=expanded,edge_checks=checked,free_witnesses=free_nodes,
                        free_hits=self.collision.free_hits,build_s=build_s,total_s=time.perf_counter()-tick)
        return np.array(out)


class IntervalWitnessDomain:
    """Lazy Prob-HRM-inspired sweep witnesses for a pose RRT backbone.

    No full orientation-lattice prebuild. 30% unchanged uniform domain sampling
    preserves exploration beyond the observed free cells. The remaining samples
    are interval midpoints, optionally anchored to a native free component.
    This is an explicit algorithm ablation, not the original HRM implementation.
    """
    def __init__(self,domain,collision,atlas=None):
        self.domain,self.collision,self.atlas=domain,collision,atlas
        self.lo,self.hi,self.body=domain.lo,domain.hi,collision.body
        self.bank=Rotation.create_group('I').as_quat();self.cache={}
        self.stats=dict(uniform=0,interval=0,free_anchor=0,empty_interval=0)

    def __call__(self,p):return self.domain(p)
    def segment(self,a,b):return self.domain.segment(a,b)

    def sample(self,rng,rotate=True):
        if rng.random()<.3:
            self.stats['uniform']+=1;return self.domain.sample(rng,rotate)
        index=int(rng.integers(len(self.bank))) if rotate else -1;q=self.bank[index] if rotate else np.array([0,0,0,1.])
        B=self.body.shape(np.r_[np.zeros(3),q]);ext=np.sqrt(np.diag(B));lo=self.lo+ext;hi=self.hi-ext
        if index not in self.cache:
            Q=self.collision.shapes;ratio=np.sqrt(np.trace(Q,axis1=1,axis2=2)/np.trace(B))
            outer=np.array([(1+1/(ratio*k))[:,None,None]*Q+(1+ratio*k)[:,None,None]*B for k in [.25,1.,4.]])
            self.cache[index]=np.linalg.inv(outer)
        anchor=rng.uniform(lo,hi);axis=int(rng.integers(3))
        if self.atlas is not None and len(self.atlas.cells):
            cell=self.atlas.cells[int(rng.integers(len(self.atlas.cells)))];anchor=np.clip(cell.center,lo,hi)
            # Projected native cell extent selects a useful sweep direction;
            # occupied interval complement remains authoritative.
            axis=int(np.argmax(cell.upper-cell.lower));self.stats['free_anchor']+=1
        intervals=free_intervals(line_blocked_intervals(anchor,axis,self.collision.means,self.cache[index]),lo[axis],hi[axis])
        if not intervals:
            self.stats['empty_interval']+=1;return self.domain.sample(rng,rotate)
        # Mixture of centers and interior samples: avoid forcing all nodes onto
        # a medial axis which may not connect across successive passages.
        j=int(rng.integers(len(intervals)));low,high=intervals[j]
        anchor[axis]=(low+high)/2 if rng.random()<.5 else rng.uniform(low,high)
        self.stats['interval']+=1;return np.r_[anchor,q]


class WitnessRRTInitializer:
    def __init__(self,collision,domain,atlas=None,seed=0,timeout=15):
        self.collision,self.domain,self.atlas=collision,domain,atlas
        self.seed,self.timeout=seed,timeout;self.stats={}
    def create_path(self,a,b):
        from .se3_planner import plan_se3
        domain=IntervalWitnessDomain(self.domain,self.collision,self.atlas)
        path,stats=plan_se3(a,b,self.collision,domain,seed=self.seed,timeout=self.timeout)
        self.stats=dict(stats,sampling=domain.stats,free_hits=self.collision.free_hits)
        return path
