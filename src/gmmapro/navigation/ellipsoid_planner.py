"""Dual-space roadmap with continuous, conservative edge certificates.

Shape matrices describe bounded ellipsoids, NOT normalized Gaussian PDFs.
The robot has fixed orientation. No dynamics or real-world safety is claimed.
Every planner uses the same occupied Minkowski outer bounds and free union.
"""
from dataclasses import dataclass
import hashlib
import heapq
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.optimize import minimize_scalar


def shapes(value, n, dim):
    q = np.asarray(value, dtype=np.float64)
    if q.shape != (n, dim, dim) or not np.isfinite(q).all():
        raise ValueError('invalid shape matrices')
    if not np.allclose(q, q.swapaxes(1, 2), atol=1e-12) or (n and np.linalg.eigvalsh(q).min() <= 0):
        raise ValueError('shape matrices must be symmetric positive definite')
    return q.copy()


def minkowski_outer(a, b):
    """Trace-minimal member of Q=A/beta+B/(1-beta); conservative, not exact."""
    a, b = np.asarray(a), np.asarray(b)
    beta = np.sqrt(np.trace(a, axis1=-2, axis2=-1))
    beta = beta / (beta + np.sqrt(np.trace(b)))
    return a / beta[..., None, None] + b / (1-beta[..., None, None])


def erode_free(q, robot):
    """(1-||Q^-1/2 R^1/2||) E(Q) + E(R) is contained in E(Q)."""
    root = np.linalg.cholesky(robot)
    inv = np.linalg.inv(q)
    eta = np.sqrt(np.linalg.eigvalsh(root.T @ inv @ root)[:, -1])
    scale = np.maximum(0., 1-eta)
    return q * scale[:, None, None]**2, scale > 1e-8


def segment_minimum(a, b, centers, inverse):
    d = np.asarray(b)-a
    v = np.asarray(a)-centers
    denominator = np.einsum('i,nij,j->n',d,inverse,d)
    numerator = -np.einsum('i,nij,nj->n',d,inverse,v)
    t = np.clip(np.divide(numerator,denominator,out=np.zeros_like(numerator),where=denominator>1e-24),0,1)
    v = v+t[:,None]*d
    return np.einsum('ni,nij,nj->n',v,inverse,v)


def covered_intervals(a,b,centers,inverse,tolerance=1e-10):
    """Exact quadratic intervals of a segment inside a union; detects tiny gaps."""
    d=np.asarray(b)-a;v=np.asarray(a)-centers
    aa=np.einsum('i,nij,j->n',d,inverse,d)
    bb=2*np.einsum('i,nij,nj->n',d,inverse,v)
    cc=np.einsum('ni,nij,nj->n',v,inverse,v)-1
    if np.linalg.norm(d)<1e-12:return bool(np.any(cc<=tolerance))
    disc=bb*bb-4*aa*cc;ok=(disc>=0)&(aa>1e-24)
    if not np.any(ok):return False
    root=np.sqrt(disc[ok]);lo=np.maximum(0,(-bb[ok]-root)/(2*aa[ok]));hi=np.minimum(1,(-bb[ok]+root)/(2*aa[ok]))
    intervals=sorted(zip(lo[lo<=hi],hi[lo<=hi]))
    end=0.
    for lower,upper in intervals:
        if lower>end+tolerance:return False
        end=max(end,float(upper))
        if end>=1-tolerance:return True
    return False


def overlap_portal(a,qa,b,qb):
    """Minimax point from scalar concave dual, independently check both sets."""
    ia,ib=np.linalg.inv(qa),np.linalg.inv(qb)
    def point(t):return np.linalg.solve(t*ia+(1-t)*ib,t*(ia@a)+(1-t)*(ib@b))
    def dual(t):
        x=point(t);return -(t*((x-a)@ia@(x-a))+(1-t)*((x-b)@ib@(x-b)))
    opt=minimize_scalar(dual,bounds=(0.,1.),method='bounded',options={'xatol':1e-10})
    x=point(opt.x)
    if max((x-a)@ia@(x-a),(x-b)@ib@(x-b))<=1+1e-9:return x
    for x in (a,b):
        if max((x-a)@ia@(x-a),(x-b)@ib@(x-b))<=1+1e-9:return x.copy()
    return None


class DualSpace:
    def __init__(self,occupied_means,occupied_shapes,free_means,free_shapes,robot_shape,revision='0',envelope='portfolio'):
        self.oc=np.asarray(occupied_means,np.float64).copy();self.fc=np.asarray(free_means,np.float64).copy()
        if self.oc.ndim!=2 or self.fc.ndim!=2 or self.oc.shape[1]!=self.fc.shape[1]:raise ValueError('invalid centers')
        if not np.isfinite(self.oc).all() or not np.isfinite(self.fc).all():raise ValueError('nonfinite centers')
        self.dim=self.oc.shape[1];self.robot=shapes(np.asarray(robot_shape)[None],1,self.dim)[0]
        self.oq=shapes(occupied_shapes,len(self.oc),self.dim)
        self.fq_raw=shapes(free_shapes,len(self.fc),self.dim)
        eroded,keep=erode_free(self.fq_raw,self.robot)
        self.free_source_indices=np.flatnonzero(keep);self.fc=self.fc[keep];self.fq=eroded[keep]
        self.inflated=minkowski_outer(self.oq,self.robot) if len(self.oq) else self.oq.copy()
        if envelope not in ('trace','portfolio'):raise ValueError('unknown collision envelope')
        self.envelope=envelope
        members=[self.inflated]
        if envelope=='portfolio':
            # Each member contains the true Minkowski sum. Intersection is still
            # conservative but avoids trace-optimal overinflation of thin planes.
            members += [self.oq/beta+self.robot/(1-beta) for beta in (.1,.25,.5,.75,.9)]
        self.envelopes=np.stack(members,axis=1)
        self.envelope_inverse=np.linalg.inv(self.envelopes)
        self.oi=np.linalg.inv(self.inflated);self.fi=np.linalg.inv(self.fq)
        self.oradius=np.sqrt(np.linalg.eigvalsh(self.inflated)[:,-1]);self.fradius=np.sqrt(np.linalg.eigvalsh(self.fq)[:,-1])
        self.ot=cKDTree(self.oc);self.ft=cKDTree(self.fc)
        self.revision=str(revision);self.edge_checks=0;self.obstacle_candidates=0;self.free_candidates=0
        h=hashlib.sha256((self.revision+envelope).encode())
        for x in (self.oc,self.oq,self.fc,self.fq,self.robot):h.update(x.tobytes())
        self.fingerprint=h.hexdigest()
        # In-place map mutation would bypass the revision guard. Frozen packets are
        # read-only; a lineage update must construct a new space/revision.
        for x in (self.oc,self.oq,self.fc,self.fq,self.robot,self.oi,self.fi,self.inflated,self.envelopes,self.envelope_inverse):x.setflags(write=False)

    def candidates(self,a,b,free=False):
        centers,radii,tree=(self.fc,self.fradius,self.ft) if free else (self.oc,self.oradius,self.ot)
        if not len(centers):return np.empty(0,np.int64)
        mid=(np.asarray(a)+b)/2;half=np.linalg.norm(np.asarray(b)-a)/2
        ids=np.array(sorted(tree.query_ball_point(mid,half+radii.max())),np.int64)
        return ids[np.linalg.norm(centers[ids]-mid,axis=1)<=half+radii[ids]+1e-10]

    def edge_valid(self,a,b,require_free=True):
        self.edge_checks+=1
        ids=self.candidates(a,b);self.obstacle_candidates+=len(ids)
        if len(ids) and np.any(self.occupied_certificate(a,b,ids)<=1+1e-9):return False
        if not require_free:return True
        ids=self.candidates(a,b,True);self.free_candidates+=len(ids)
        return covered_intervals(a,b,self.fc[ids],self.fi[ids])

    def occupied_certificate(self,a,b,ids):
        """For each obstacle, at least one bound must exclude the whole segment."""
        values=[segment_minimum(a,b,self.oc[ids],self.envelope_inverse[ids,j])
                for j in range(self.envelopes.shape[1])]
        return np.max(values,axis=0)

    def contains_free(self,points):
        return np.array([self.edge_valid(p,p) for p in np.asarray(points)],bool)

    def certify_cells(self):
        """Shrink each eroded free cell using occupied separating support planes."""
        centers=[];qs=[];parents=[]
        for i,(c,q) in enumerate(zip(self.fc,self.fq)):
            ids=self.candidates(c,c)
            # A cell, unlike a point, can reach obstacles beyond c's radius.
            ids=np.array(sorted(self.ot.query_ball_point(c,self.fradius[i]+self.oradius.max(initial=0))),np.int64)
            scale=1.
            if len(ids):
                d=c-self.oc[ids];ratios=[]
                for j in range(self.envelopes.shape[1]):
                    n=np.einsum('nij,nj->ni',self.envelope_inverse[ids,j],d)
                    gap=np.einsum('ni,ni->n',n,d)-np.sqrt(np.einsum('ni,nij,nj->n',n,self.envelopes[ids,j],n))
                    extent=np.sqrt(np.einsum('ni,ij,nj->n',n,q,n))
                    ratios.append(gap/np.maximum(extent,1e-20))
                bound=np.max(ratios,axis=0)
                if np.any(bound<=1e-10):continue
                scale=min(1.,float(np.min(bound)))*(1-1e-7)
            if scale>1e-5:
                centers.append(c);qs.append(q*scale**2);parents.append(self.free_source_indices[i])
        return np.asarray(centers).reshape(-1,self.dim),np.asarray(qs).reshape(-1,self.dim,self.dim),np.asarray(parents)


@dataclass
class PlanResult:
    success: bool
    path: np.ndarray
    planning_s: float
    edge_checks: int
    reason: str


def shortest_path(nodes,adj,start,goal):
    queue=[(0.,start)];dist={start:0.};prev={}
    while queue:
        cost,i=heapq.heappop(queue)
        if cost!=dist.get(i):continue
        if i==goal:
            ids=[i]
            while i!=start:i=prev[i];ids.append(i)
            return ids[::-1]
        for j,w in sorted(adj[i]):
            c=cost+w
            if c<dist.get(j,float('inf')):dist[j]=c;prev[j]=i;heapq.heappush(queue,(c,j))
    return None


class CertifiedFreeGraph:
    """Reusable portals; every cell has an occupied-exclusion certificate."""
    def __init__(self,space,neighbors=16,max_nodes=800):
        start=time.perf_counter();self.space=space;self.fingerprint=space.fingerprint
        self.centers,self.q,self.parents=space.certify_cells()
        # Deterministic volume ordering, not query/GT based scene selection.
        if len(self.centers)>max_nodes:
            ids=np.argsort(-np.linalg.det(self.q),kind='stable')[:max_nodes]
            self.centers,self.q,self.parents=self.centers[ids],self.q[ids],self.parents[ids]
        self.inv=np.linalg.inv(self.q);self.adj=[[] for _ in self.centers];self.portals={}
        if len(self.centers)>1:
            tree=cKDTree(self.centers)
            pairs=set()
            for i,c in enumerate(self.centers):
                _,js=tree.query(c,k=min(neighbors+1,len(self.centers)))
                for j in np.atleast_1d(js):
                    if j!=i:pairs.add(tuple(sorted((i,int(j)))))
            for i,j in sorted(pairs):
                p=overlap_portal(self.centers[i],self.q[i],self.centers[j],self.q[j])
                if p is None:continue
                w=float(np.linalg.norm(p-self.centers[i])+np.linalg.norm(p-self.centers[j]))
                self.adj[i].append((j,w));self.adj[j].append((i,w));self.portals[i,j]=p
        self.build_s=time.perf_counter()-start

    def plan(self,start,goal):
        tick=time.perf_counter();before=self.space.edge_checks;start=np.asarray(start);goal=np.asarray(goal)
        def result(ok,path,reason):return PlanResult(ok,np.asarray(path).reshape(-1,self.space.dim),time.perf_counter()-tick,self.space.edge_checks-before,reason)
        if self.space.fingerprint!=self.fingerprint:raise ValueError('stale graph; rebuild after map lineage change')
        if not self.space.edge_valid(start,start) or not self.space.edge_valid(goal,goal):return result(False,[],'invalid_or_unknown_endpoint')
        if self.space.edge_valid(start,goal):return result(True,[start,goal],'direct_continuous_certificate')
        a=np.einsum('ni,nij,nj->n',start-self.centers,self.inv,start-self.centers)<=1
        b=np.einsum('ni,nij,nj->n',goal-self.centers,self.inv,goal-self.centers)<=1
        adj=[list(x) for x in self.adj]+[[],[]];n=len(self.centers)
        for ids,p,node in [(np.flatnonzero(a),start,n),(np.flatnonzero(b),goal,n+1)]:
            for i in ids:
                w=float(np.linalg.norm(p-self.centers[i]));adj[node].append((int(i),w));adj[i].append((node,w))
        ids=shortest_path(None,adj,n,n+1)
        if ids is None:return result(False,[],'disconnected_or_no_certified_attachment')
        path=[start]
        for i in range(1,len(ids)-1):
            cell=ids[i];path.append(self.centers[cell])
            if i+1<len(ids)-1:path.append(self.portals[tuple(sorted((cell,ids[i+1])))])
        path.append(goal)
        path=shortcut(np.asarray(path),self.space)
        if not all(self.space.edge_valid(a,b) for a,b in zip(path[:-1],path[1:])):return result(False,[],'certificate_validation_failed')
        return result(True,path,'certified_portal_path')


class DualCertificateGraph(CertifiedFreeGraph):
    """Certified cells plus locally verified free-union bridges.

    An occupied exclusion certificate applies to a whole cell. A bridge is used
    only when its entire swept center segment also passes BOTH continuous tests.
    This repairs conservative cell shrinkage, not genuinely unknown free space.
    """
    def __init__(self,space,neighbors=16,max_nodes=800):
        super().__init__(space,neighbors,max_nodes)
        self.neighbors=neighbors;self.tree=cKDTree(self.centers);self.bridge_edges=0
        self.bridge_certificate_checks=0
        for i,c in enumerate(self.centers):
            _,ids=self.tree.query(c,k=min(neighbors+1,len(self.centers)))
            for j in np.atleast_1d(ids):
                j=int(j)
                if j<=i or any(v==j for v,_ in self.adj[i]):continue
                self.bridge_certificate_checks+=1
                if space.edge_valid(c,self.centers[j]):
                    w=float(np.linalg.norm(c-self.centers[j]))
                    self.adj[i].append((j,w));self.adj[j].append((i,w));self.bridge_edges+=1

    def plan(self,start,goal):
        tick=time.perf_counter();before=self.space.edge_checks
        start=np.asarray(start);goal=np.asarray(goal)
        def result(ok,path,reason):return PlanResult(ok,np.asarray(path).reshape(-1,self.space.dim),time.perf_counter()-tick,self.space.edge_checks-before,reason)
        if self.space.fingerprint!=self.fingerprint:raise ValueError('stale dual graph')
        if not self.space.edge_valid(start,start) or not self.space.edge_valid(goal,goal):return result(False,[],'invalid_or_unknown_endpoint')
        if self.space.edge_valid(start,goal):return result(True,[start,goal],'direct_continuous_certificate')
        adj=[list(x) for x in self.adj]+[[],[]];n=len(self.centers)
        for p,node in [(start,n),(goal,n+1)]:
            if not n:continue
            inside=np.flatnonzero(np.einsum('ni,nij,nj->n',p-self.centers,self.inv,p-self.centers)<=1)
            _,near=self.tree.query(p,k=min(n,self.neighbors))
            for i in sorted(set(inside.tolist())|set(np.atleast_1d(near).tolist())):
                if i in inside or self.space.edge_valid(p,self.centers[i]):
                    w=float(np.linalg.norm(p-self.centers[i]));adj[node].append((i,w));adj[i].append((node,w))
        ids=shortest_path(None,adj,n,n+1)
        if ids is None:return result(False,[],'disconnected_after_local_bridges')
        path=[start]
        for k,i in enumerate(ids[1:-1],start=1):
            path.append(self.centers[i])
            if k+1<len(ids)-1:
                portal=self.portals.get(tuple(sorted((i,ids[k+1]))))
                if portal is not None:path.append(portal)
        path.append(goal);path=shortcut(np.asarray(path),self.space)
        if not all(self.space.edge_valid(a,b) for a,b in zip(path[:-1],path[1:])):return result(False,[],'certificate_validation_failed')
        return result(True,path,'dual_certificate_path')


def shortcut(path,space):
    out=[path[0]];i=0
    while i<len(path)-1:
        j=len(path)-1
        while j>i+1 and not space.edge_valid(path[i],path[j]):j-=1
        out.append(path[j]);i=j
    return np.asarray(out)


class Roadmap:
    """Matched PRM baseline; free centers optionally replace random nodes."""
    def __init__(self,space,bounds,seed=0,max_nodes=800,neighbors=16,use_free_centers=False):
        tick=time.perf_counter();self.space=space;self.fingerprint=space.fingerprint
        rng=np.random.RandomState(seed)
        candidates=space.fc if use_free_centers else rng.uniform(bounds[0],bounds[1],size=(max_nodes*10,space.dim))
        good=[]
        for p in candidates:
            if space.edge_valid(p,p):good.append(p)
            if len(good)>=max_nodes:break
        self.centers=np.asarray(good).reshape(-1,space.dim);self.adj=[[] for _ in good]
        self.tree=cKDTree(self.centers);self.neighbors=neighbors
        pairs=set()
        for i,p in enumerate(self.centers):
            _,js=self.tree.query(p,k=min(neighbors+1,len(good)))
            for j in np.atleast_1d(js):
                if i!=j:pairs.add(tuple(sorted((i,int(j)))))
        for i,j in sorted(pairs):
            if space.edge_valid(self.centers[i],self.centers[j]):
                w=float(np.linalg.norm(self.centers[i]-self.centers[j]));self.adj[i].append((j,w));self.adj[j].append((i,w))
        self.build_s=time.perf_counter()-tick

    def plan(self,start,goal):
        tick=time.perf_counter();before=self.space.edge_checks
        def result(ok,path,reason):return PlanResult(ok,np.asarray(path).reshape(-1,self.space.dim),time.perf_counter()-tick,self.space.edge_checks-before,reason)
        if self.space.fingerprint!=self.fingerprint:raise ValueError('stale roadmap')
        if not self.space.edge_valid(start,start) or not self.space.edge_valid(goal,goal):return result(False,[],'invalid_or_unknown_endpoint')
        if self.space.edge_valid(start,goal):return result(True,[start,goal],'direct')
        adj=[list(x) for x in self.adj]+[[],[]];n=len(self.centers);nodes=np.vstack([self.centers,start,goal])
        for node,p in [(n,start),(n+1,goal)]:
            if not n:continue
            _,ids=self.tree.query(p,k=min(n,self.neighbors))
            for i in np.atleast_1d(ids):
                if self.space.edge_valid(p,self.centers[i]):
                    w=float(np.linalg.norm(p-self.centers[i]));adj[node].append((int(i),w));adj[i].append((node,w))
        ids=shortest_path(nodes,adj,n,n+1)
        if ids is None:return result(False,[],'disconnected')
        return result(True,shortcut(nodes[ids],self.space),'roadmap')
