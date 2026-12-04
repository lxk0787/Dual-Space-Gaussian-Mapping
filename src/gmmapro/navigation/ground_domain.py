"""Fixed-yaw quadruped BODY navigation on observed horizontal support.

Not footstep dynamics or full articulated-body safety. No reference mesh input.
Affine whitening makes the fixed ellipsoidal body an exact sphere for all
occupied/free support calculations, avoiding a world-space circumsphere.
"""
import heapq
import time
import numpy as np
from scipy.spatial import cKDTree


class BodyFrame:
    def __init__(self, axes=(.35,.18,.22), radius=.12):
        self.axes=np.asarray(axes,float);self.radius=float(radius)
        if np.any(self.axes<=0):raise ValueError('positive axes required')
        self.scale=self.radius/self.axes

    def points(self,x):return np.asarray(x)*self.scale
    def world(self,x):return np.asarray(x)/self.scale
    def covariances(self,q):return np.asarray(q)*self.scale[None,:,None]*self.scale[None,None,:]


class ContinuousSphereCheck:
    """Sphere vs SPD ellipsoids; segment clearance certified by Lipschitz bounds.

    Complete swept AABB pruning, then lower distance bounds from projection
    normals and exact ellipsoid support. Never accepts based on an approximate
    nearest-point distance (which would be an upper bound).
    """
    def __init__(self,means,covs,radius=.12,margin=1e-6):
        self.means=np.asarray(means,float);self.covs=np.asarray(covs,float)
        self.radius=radius;self.margin=margin
        self.values,self.vectors=np.linalg.eigh(self.covs)
        if not np.isfinite(self.covs).all() or np.any(self.values<=0):raise ValueError('invalid covariance')
        self.extent=np.sqrt(np.diagonal(self.covs,axis1=1,axis2=2))+radius+margin
        self.lower=self.means-self.extent;self.upper=self.means+self.extent
        self.calls=0

    def candidates(self,a,b):
        return np.flatnonzero(np.all(self.upper>=np.minimum(a,b),axis=1)&np.all(self.lower<=np.maximum(a,b),axis=1))

    def lower_distance(self,p,ids):
        if not len(ids):return float('inf')
        w,v=self.values[ids],self.vectors[ids];d=np.einsum('nji,nj->ni',v,p-self.means[ids])
        if np.any(np.sum(d*d/w,axis=1)<=1):return -self.radius
        lo=np.zeros(len(ids));hi=np.linalg.norm(d,axis=1)*np.sqrt(w[:,-1])+1
        for _ in range(36):
            mid=(lo+hi)/2;outside=np.sum(w*d*d/(w+mid[:,None])**2,axis=1)>1
            lo=np.where(outside,mid,lo);hi=np.where(outside,hi,mid)
        close=self.means[ids]+np.einsum('nij,nj->ni',v,w*d/(w+hi[:,None]))
        normal=p-close;normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-30)
        # Support hyperplane gap is a LOWER bound regardless of root accuracy.
        gap=np.sum(normal*(p-self.means[ids]),axis=1)-np.sqrt(np.einsum('ni,nij,nj->n',normal,self.covs[ids],normal))-self.radius
        return float(gap.min())

    def __call__(self,a,b=None):
        a=np.asarray(a,float);b=a if b is None else np.asarray(b,float);self.calls+=1
        ids=self.candidates(a,b)
        if not len(ids):return True
        stack=[(a,b,0)]
        while stack:
            x,y,depth=stack.pop();mid=(x+y)/2;half=np.linalg.norm(y-x)/2
            clearance=self.lower_distance(mid,ids)
            if clearance>half+self.margin:continue
            if clearance<=self.margin or depth>=14:return False
            stack.extend([(x,mid,depth+1),(mid,y,depth+1)])
        return True


class GroundSupport:
    """Single horizontal floor inferred from OBSERVED points, not GT labels.

    Four nominal contact locations require nearby observed floor samples.
    This is a conservative support heuristic, not force/IK/rough-terrain proof.
    """
    def __init__(self,points,foot_offsets=((.26,.14),(.26,-.14),(-.26,.14),(-.26,-.14)),height=.48,support_radius=.18):
        points=np.asarray(points,float)
        low,high=np.quantile(points[:,2],[.01,.4])
        bins=np.arange(low-.02,high+.04,.02)
        hist,edges=np.histogram(points[:,2],bins=bins)
        z0=(edges[hist.argmax()]+edges[hist.argmax()+1])/2
        plane=points[np.abs(points[:,2]-z0)<.035]
        self.floor=float(np.median(plane[:,2]));self.height=height
        self.points=plane[np.abs(plane[:,2]-self.floor)<.035]
        self.tree=cKDTree(self.points[:,:2]);self.feet=np.asarray(foot_offsets,float)
        self.radius=support_radius;self.z=self.floor+height

    def supported(self,points):
        pts=np.atleast_2d(points);feet=pts[:,None,:2]+self.feet[None,:,:]
        d,_=self.tree.query(feet.reshape(-1,2),workers=1)
        return (d.reshape(-1,len(self.feet)).max(1)<=self.radius)&(np.abs(pts[:,2]-self.z)<=.015)

    def segment(self,a,b):
        n=max(2,int(np.ceil(np.linalg.norm(b-a)/.04))+1)
        return bool(self.supported(np.linspace(a,b,n)).all())


class GroundRoadmap:
    """Common ground initializer; exact endpoints and continuous obstacle check.

    Grid nodes are samples, NOT solid AABB cells. Every traversed edge must
    pass the same sphere/ellipsoid verifier plus observed-ground support.
    """
    def __init__(self,support,body,collision,lo,hi,spacing=.15):
        self.support,self.body,self.collision=support,body,collision
        self.lo,self.hi=np.asarray(lo),np.asarray(hi);self.spacing=spacing
        x=np.arange(lo[0]+spacing/2,hi[0],spacing);y=np.arange(lo[1]+spacing/2,hi[1],spacing)
        xx,yy=np.meshgrid(x,y,indexing='ij');self.shape=xx.shape
        self.world=np.stack([xx,yy,np.full_like(xx,support.z)],-1).reshape(-1,3)
        good=support.supported(self.world)
        self.points=body.points(self.world)
        for i in np.flatnonzero(good):good[i]=collision(self.points[i])
        self.valid=good;self.valid_ids=np.flatnonzero(good);self.tree=cKDTree(self.points[good])
        self.edge_cache={};self.free_hits=0;self.atlas=None

    def check(self,a,b):
        wa,wb=self.body.world(a),self.body.world(b)
        if np.any(np.minimum(wa,wb)<self.lo) or np.any(np.maximum(wa,wb)>self.hi):return False
        if not self.support.segment(wa,wb):return False
        if self.atlas is not None and self.atlas.containing_segment(a,b) is not None:
            self.free_hits+=1;return True
        return self.collision(a,b)

    def route(self,a,b,timeout=20.):
        a,b=np.asarray(a,float),np.asarray(b,float)
        if not self.check(a,a) or not self.check(b,b):raise ValueError('ground_endpoint_invalid')
        if self.check(a,b):return np.array([a,b])
        if not len(self.valid_ids):raise ValueError('no_ground_nodes')
        def connections(p):
            _,idx=self.tree.query(p,k=min(16,len(self.valid_ids)))
            return {int(self.valid_ids[i]):float(np.linalg.norm(self.body.world(self.points[self.valid_ids[i]]-p))) for i in np.atleast_1d(idx) if self.check(p,self.points[self.valid_ids[i]])}
        first,last=connections(a),connections(b)
        if not first or not last:raise ValueError('ground_endpoint_connector_blocked')
        costs=dict(first);parent={i:None for i in first};heap=[(d+np.linalg.norm(self.body.world(self.points[i]-b)),d,i) for i,d in first.items()];heapq.heapify(heap)
        deadline=time.monotonic()+timeout;end=None;best=float('inf')
        while heap:
            f,c,i=heapq.heappop(heap)
            if f>=best:break
            if c>costs[i]+1e-12:continue
            if time.monotonic()>deadline:raise TimeoutError('ground A* budget')
            if i in last and c+last[i]<best:best=c+last[i];end=i
            u,v=np.unravel_index(i,self.shape)
            for du,dv in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
                x,y=u+du,v+dv
                if x<0 or y<0 or x>=self.shape[0] or y>=self.shape[1]:continue
                j=x*self.shape[1]+y
                if not self.valid[j]:continue
                nc=c+self.spacing*np.hypot(du,dv)
                if nc>=costs.get(j,float('inf')):continue
                key=tuple(sorted((i,j)))
                if key not in self.edge_cache:self.edge_cache[key]=self.check(self.points[i],self.points[j])
                if not self.edge_cache[key]:continue
                costs[j]=nc;parent[j]=i;heapq.heappush(heap,(nc+np.linalg.norm(self.body.world(self.points[j]-b)),nc,j))
        if end is None:raise ValueError('no_ground_path')
        chain=[]
        while end is not None:chain.append(self.points[end]);end=parent[end]
        path=np.vstack([a,chain[::-1],b]);out=[path[0]];i=0
        while i<len(path)-1:
            j=len(path)-1
            while j>i+1 and not self.check(path[i],path[j]):j-=1
            out.append(path[j]);i=j
        return np.asarray(out)


def tangent_metric(cov,normal=(0.,0.,1.)):
    """PSD free-space metric on ground tangent, unit-trace normalization.

    No attraction to free means (which may be above the robot); penalizes
    control-point DIFFERENCES along narrow free axes, not object identity.
    """
    n=np.asarray(normal,float);n=n/np.linalg.norm(n);P=np.eye(3)-np.outer(n,n)
    metric=P@np.linalg.inv(cov)@P
    return metric/max(np.trace(metric),1e-12)


def metric_control_hessian(metrics,degree=6):
    """Exact PSD Hessian of sum (c[k+1]-c[k])^T M (c[k+1]-c[k])."""
    n=degree+1;D=np.diff(np.eye(n),axis=0);L=D.T@D
    from scipy.linalg import block_diag
    return block_diag(*[np.kron(M,L) for M in metrics])
