"""Lazy geometric planning with optional free hints, never free-only routing.

Native model threshold/unknown policy is identical with/without hints. This is
NOT the official Splat-Nav planner: its published Bezier solver can consume
the certified corridors separately. Frozen map; no ground-vehicle claim.
"""
import heapq
import time
import numpy as np
from scipy.spatial import cKDTree
from .native_roadmap import VerifiedEllipsoidCells


class PlanningBudgetExceeded(RuntimeError):
    pass


def segment_frame(a,b):
    delta=np.asarray(b,float)-a;length=float(np.linalg.norm(delta))
    x=delta/length if length>1e-12 else np.array([1.,0,0])
    aux=np.eye(3)[np.argmin(np.abs(x))];y=np.cross(x,aux);y/=np.linalg.norm(y)
    return np.column_stack([x,y,np.cross(x,y)]),length


class CapsuleChecker:
    def __init__(self,field,radius=.1,*,cells=None,max_chunk=1.,max_depth=15,max_checks=10000):
        if radius<=0 or max_chunk<=0:raise ValueError('positive robot radius and resolution')
        if cells is not None and len(cells.means) and getattr(cells,'field_fingerprint',None)!=field.fingerprint:
            raise ValueError('free hints must be certified against this exact field')
        self.field=field;self.radius=radius;self.cells=cells
        self.max_chunk=max_chunk;self.max_depth=max_depth;self.max_checks=max_checks
        self.revision=field.fingerprint;self.checks=0;self.hits=0;self.rejections={}
        self.cache={};self.work_limit=None

    def __call__(self,a,b):
        if self.field.fingerprint!=self.revision:raise ValueError('map changed; rebuild checker/certificates')
        a,b=np.asarray(a,float),np.asarray(b,float)
        if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite([a,b]).all():raise ValueError('finite endpoints')
        key=tuple(sorted((tuple(a),tuple(b))))
        if key in self.cache:return self.cache[key]
        if self.cells is not None and self.cells.covers(a,b,self.radius):
            self.hits+=1;self.cache[key]=True;return True
        axes,length=segment_frame(a,b);calls_before=self.checks
        # Unsafe point samples can reject, NEVER certify. This cheaply exposes
        # real unknown gaps instead of blaming all failures on interval bounds.
        n=max(1,int(np.ceil(length/self.max_chunk)))
        for t in np.linspace(0,1,2*n+1):
            p=self.field.point(a+(b-a)*t)
            if not p['valid'] or p['mean']>=.2:
                reason='invalid_center' if not p['valid'] else 'center_risk_or_unknown'
                self.rejections[reason]=self.rejections.get(reason,0)+1
                self.cache[key]=False;return False
        def chunk(start,end):
            mid=(start+end)/2;span=float(np.linalg.norm(end-start))/2;r=self.radius
            half=np.array([span+r,r,r]);ids=self.field.candidates(mid,float(np.linalg.norm(half)))
            def visit(lo,hi,depth):
                # Exact minimum distance of a local axis-aligned box to the
                # local center segment [-span,span] x {0} x {0}.
                delta=np.maximum(np.maximum(lo-np.array([span,0,0]),np.array([-span,0,0])-hi),0)
                if delta@delta>r*r:return True
                c=(lo+hi)/2;h=(hi-lo)/2
                if self.work_limit is not None and self.checks>=self.work_limit:
                    raise PlanningBudgetExceeded('region bound work budget exhausted')
                bound=self.field.bound_box(mid+axes@c,axes,h,candidate_ids=ids);self.checks+=1
                if bound.accepted:return True
                if depth>=self.max_depth or self.checks-calls_before>=self.max_checks:return False
                # Invalid support in a large enclosing box is NOT necessarily
                # inside the capsule: split before declaring this path unknown.
                axis=int(np.argmax(hi-lo));ha=hi.copy();lb=lo.copy();ha[axis]=c[axis];lb[axis]=c[axis]
                return visit(lo,ha,depth+1) and visit(lb,hi,depth+1)
            return visit(-half,half,0)
        ok=True
        for i in range(n):
            if not chunk(a+(b-a)*(i/n),a+(b-a)*((i+1)/n)):ok=False;break
        if not ok:self.rejections['region_uncertified']=self.rejections.get('region_uncertified',0)+1
        self.cache[key]=ok;return ok


def spatial_nodes(endpoint_nodes,trajectory,*,spacing):
    """Keep fixed query IDs; append spatially sampled original trajectory.

    Unlike a global 512 cap, map growth cannot increase local sampling spacing.
    No interpolated point is assumed to be safe.
    """
    points=list(np.asarray(endpoint_nodes,float));lookup={tuple(p):i for i,p in enumerate(points)}
    previous=None;chain=[]
    for p in np.asarray(trajectory,float):
        if previous is not None and np.linalg.norm(p-previous)<spacing:continue
        key=tuple(p)
        if key not in lookup:lookup[key]=len(points);points.append(p)
        chain.append(lookup[key]);previous=p
    return np.asarray(points),chain


def certified_trajectory_seed(checker,trajectory,start,goal,*,max_checks=5000):
    """A sensor trajectory is ONLY a seed, never assumed body-safe.

    A cheap prior route avoids repeatedly searching tempting unknown shortcuts.
    Whole body sweep is checked; missing data/failed factors still reject.
    """
    tick=time.perf_counter();points=np.asarray(trajectory,float)
    i=int(np.argmin(np.linalg.norm(points-start,axis=1)));j=int(np.argmin(np.linalg.norm(points-goal,axis=1)))
    selected=points[min(i,j):max(i,j)+1]
    if i>j:selected=selected[::-1]
    selected=np.vstack([start,selected,goal]);selected=selected[np.r_[True,np.linalg.norm(np.diff(selected,axis=0),axis=1)>1e-9]]
    checker.work_limit=checker.checks+max_checks
    try:
        if (not checker(start,start) or not checker(goal,goal) or
            not all(checker(a,b) for a,b in zip(selected[:-1],selected[1:]))):
            return dict(success=False,status='trajectory_seed_uncertified',query_s=time.perf_counter()-tick)
        length=float(np.linalg.norm(np.diff(selected,axis=0),axis=1).sum())
        return dict(success=True,status='certified_trajectory_seed',path=selected.tolist(),path_ids=[],
            path_length=length,before_shortcut_length=length,query_s=time.perf_counter()-tick,
            straight_distance=float(np.linalg.norm(start-goal)),goal_position_error=0.)
    except PlanningBudgetExceeded:
        return dict(success=False,status='trajectory_seed_budget',query_s=time.perf_counter()-tick)
    finally:checker.work_limit=None


def shortcut_certified_path(checker,path,*,max_checks=15000):
    tick=time.perf_counter();p=np.asarray(path,float);i=0;out=[p[0]]
    checker.work_limit=checker.checks+max_checks
    try:
        while i<len(p)-1:
            target=i+1
            # Geometrically spaced probes bound failed shortcut overhead. The
            # next existing edge is already certified and remains a fallback.
            probes=sorted(set([len(p)-1]+[min(len(p)-1,i+2**k) for k in range(1,12)]),reverse=True)
            for j in probes:
                if j<=i+1:continue
                if checker(p[i],p[j]):target=j;break
            out.append(p[target]);i=target
    except PlanningBudgetExceeded:out.extend(p[i+1:])
    finally:checker.work_limit=None
    out=np.asarray(out)
    return dict(path=out.tolist(),path_length=float(np.linalg.norm(np.diff(out,axis=0),axis=1).sum()),
                shortcut_s=time.perf_counter()-tick)


class LazyRoadmap:
    def __init__(self,nodes,checker,*,neighbors=16,max_edge=30.,chain=(),prefilter_centers=False,heuristic_weight=1.):
        if not np.isfinite(heuristic_weight) or heuristic_weight<1:
            raise ValueError('heuristic_weight must be finite and >= 1')
        self.heuristic_weight=float(heuristic_weight)
        self.nodes=np.asarray(nodes,float);self.checker=checker;self.adj=[set() for _ in nodes]
        self.center_valid=np.ones(len(nodes),bool)
        if prefilter_centers:
            for i,p in enumerate(self.nodes):
                point=checker.field.point(p)
                self.center_valid[i]=bool(point['valid'] and point['mean']<.2)
        tree=cKDTree(self.nodes)
        for i,p in enumerate(self.nodes):
            if not self.center_valid[i]:continue
            _,near=tree.query(p,k=min(neighbors+1,len(nodes)))
            candidates=set(np.atleast_1d(near).tolist())
            # Add long-range directional neighbors, not just densely adjacent
            # capture positions. Each edge must still pass the same verifier.
            ids=np.asarray(tree.query_ball_point(p,max_edge),int)
            if len(ids):
                delta=self.nodes[ids]-p;dist=np.linalg.norm(delta,axis=1)
                octants=(delta>0)@np.array([1,2,4]);shell=np.floor(3*dist/max_edge).astype(int)
                for code in np.unique(octants+8*shell):
                    group=np.flatnonzero((octants+8*shell)==code)
                    candidates.add(int(ids[group[np.argmin(dist[group])]]))
            for j in candidates:
                if self.center_valid[j] and i!=j and 1e-9<np.linalg.norm(p-self.nodes[j])<=max_edge:
                    self.adj[i].add(int(j));self.adj[j].add(i)
        for i,j in zip(chain[:-1],chain[1:]):
            if self.center_valid[i] and self.center_valid[j] and i!=j and np.linalg.norm(self.nodes[i]-self.nodes[j])<=max_edge:
                self.adj[i].add(j);self.adj[j].add(i)
        self.blocked=set();self.verified=set()
        # Fixed geometry: avoid thousands of tiny NumPy calls on every A* retry.
        self.edges=[[(j,float(np.linalg.norm(self.nodes[i]-self.nodes[j])))
                     for j in sorted(adj)] for i,adj in enumerate(self.adj)]

    def query(self,start,goal,*,shortcut=True,max_region_checks=20000,max_expansions=20000):
        tick=time.perf_counter();self.checker.work_limit=self.checker.checks+max_region_checks
        try:return self._query(start,goal,shortcut=shortcut,max_expansions=max_expansions)
        except PlanningBudgetExceeded as exc:
            return dict(start=int(start),goal=int(goal),success=False,status='search_budget_exhausted',
                reason=str(exc),path=[],path_ids=[],path_length=None,query_s=time.perf_counter()-tick,
                goal_position_error=None,straight_distance=float(np.linalg.norm(self.nodes[start]-self.nodes[goal])))
        finally:self.checker.work_limit=None

    def _query(self,start,goal,*,shortcut=True,max_expansions=20000):
        tick=time.perf_counter();a,b=self.nodes[start],self.nodes[goal]
        base=dict(straight_distance=float(np.linalg.norm(a-b)),start=int(start),goal=int(goal))
        def done(path,status,original=None):
            points=self.nodes[path] if path else np.empty((0,3))
            return dict(**base,success=bool(path),status=status,path=points.tolist(),path_ids=path,
                path_length=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()) if path else None,
                before_shortcut_length=original,query_s=time.perf_counter()-tick,
                goal_position_error=0. if path else None)
        if not self.checker(a,a) or not self.checker(b,b):return done([],'uncertified_endpoint')
        if self.checker(a,b):return done([start,goal],'direct_model_certified',float(np.linalg.norm(a-b)))
        # Lazy A*: untested edges get optimistic Euclidean cost; validate only
        # candidate solution paths, retry after deleting an uncertified edge.
        expansions=0
        heuristic=self.heuristic_weight*np.linalg.norm(self.nodes-b,axis=1)
        while True:
            queue=[(float(heuristic[start]),0.,start)];cost={start:0.};parent={}
            while queue:
                _,g,i=heapq.heappop(queue)
                if g>cost[i]+1e-12:continue
                if i==goal:break
                expansions+=1
                if expansions>max_expansions:raise PlanningBudgetExceeded('A* expansion budget exhausted')
                for j,distance in self.edges[i]:
                    if tuple(sorted((i,j))) in self.blocked:continue
                    ng=g+distance
                    if ng<cost.get(j,np.inf):
                        cost[j]=ng;parent[j]=i
                        heapq.heappush(queue,(ng+float(heuristic[j]),ng,j))
            else:return done([],'no_certified_graph_path')
            path=[goal]
            while path[-1]!=start:path.append(parent[path[-1]])
            path.reverse();ok=True
            for i,j in zip(path[:-1],path[1:]):
                edge=tuple(sorted((i,j)))
                if edge in self.verified:continue
                if self.checker(self.nodes[i],self.nodes[j]):self.verified.add(edge)
                else:self.blocked.add(edge);ok=False
            if ok:break
        length=float(np.linalg.norm(np.diff(self.nodes[path],axis=0),axis=1).sum())
        if shortcut:
            reduced=[path[0]];i=0
            while i<len(path)-1:
                target=i+1
                for j in range(len(path)-1,i+1,-1):
                    try:
                        if self.checker(self.nodes[path[i]],self.nodes[path[j]]):target=j;break
                    except PlanningBudgetExceeded:
                        reduced.extend(path[i+1:]);path=reduced
                        return done(path,'certified_polyline_shortcut_budget',length)
                reduced.append(path[target]);i=target
            path=reduced
        return done(path,'capsule_model_certified',length)
