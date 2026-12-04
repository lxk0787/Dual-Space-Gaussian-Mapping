"""Single, freely oriented ellipsoid: xyz + quaternion (x,y,z,w).

Shape matrices are bounded solids, not probability covariances. World-frame
left SO(3) increments define all rotation derivatives. Broad phases use the
circumsphere; acceptance NEVER uses a circumsphere approximation of the body.
Piecewise linear translation + shortest-arc SLERP is the trajectory contract.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from .ellipsoid_constraints import optimized_contact, SweptCertificate
from .ellipsoid_planner import minkowski_outer, shapes


def skew(v):
    x,y,z=np.asarray(v,float)
    return np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])


def pose(value):
    x=np.asarray(value,float).copy()
    if x.shape!=(7,) or not np.isfinite(x).all() or np.linalg.norm(x[3:])<1e-12:
        raise ValueError('finite xyz + nonzero quaternion xyzw required')
    x[3:]/=np.linalg.norm(x[3:])
    return x


def angular_distance(a,b):
    a,b=pose(a),pose(b)
    return float((Rotation.from_quat(b[3:])*Rotation.from_quat(a[3:]).inv()).magnitude())


def interpolate(a,b,t):
    a,b=pose(a),pose(b)
    if not 0<=t<=1:raise ValueError('interpolation fraction')
    r=Rotation.from_quat(a[3:]);delta=(Rotation.from_quat(b[3:])*r.inv()).as_rotvec()
    return np.r_[(1-t)*a[:3]+t*b[:3],(Rotation.from_rotvec(t*delta)*r).as_quat()]


@dataclass
class EllipsoidBody:
    axes: tuple = (.12,.08,.08)

    def __post_init__(self):
        self.axes=np.asarray(self.axes,float)
        if self.axes.shape!=(3,) or not np.isfinite(self.axes).all() or np.any(self.axes<=0):
            raise ValueError('three finite positive semi-axes required')
        self.local=np.diag(self.axes**2)
        self.reach=float(self.axes.max())

    def shape(self,p):
        r=Rotation.from_quat(pose(p)[3:]).as_matrix()
        return r@self.local@r.T

    def support(self,p,normals):
        n=np.atleast_2d(normals)
        return np.sqrt(np.einsum('ni,ij,nj->n',n,self.shape(p),n))

    def plane_constraints(self,p,A,b):
        """g<=0 iff the ENTIRE rotated body lies in the polytope A x<=b.

        Jacobian columns: world translation, world left rotation tangent.
        This replaces fixed-radius erosion with a differentiable shape support.
        """
        p=pose(p);A=np.atleast_2d(A);B=self.shape(p)
        h=np.sqrt(np.einsum('ni,ij,nj->n',A,B,A))
        if np.any(h<1e-15):raise ValueError('nonzero plane normals required')
        jac=np.empty((len(A),6));jac[:,:3]=A
        for k in range(3):
            K=skew(np.eye(3)[k]);dB=K@B-B@K
            jac[:,3+k]=np.einsum('ni,ij,nj->n',A,dB,A)/(2*h)
        return A@p[:3]+h-np.asarray(b),jac

    def overlap(self,p,means,covariances,weights=None):
        """Normalized Gaussian overlap and analytic six-dimensional gradient.

        A differentiable objective, NOT a hard collision test or probability of
        collision. Bounded body shape is used as the chosen kernel covariance.
        Unlike precomputed fixed covariance, convolution depends on attitude.
        """
        p=pose(p);means=np.asarray(means,float).reshape(-1,3)
        cov=shapes(covariances,len(means),3);B=self.shape(p)
        weights=np.ones(len(means)) if weights is None else np.asarray(weights,float)
        if weights.shape!=(len(means),) or np.any(weights<0) or not np.isfinite(weights).all():raise ValueError('weights')
        inv=np.linalg.inv(cov+B);d=p[:3]-means;u=np.einsum('nij,nj->ni',inv,d)
        val=weights*np.exp(-.5*np.linalg.slogdet(cov+B)[1]-.5*np.einsum('ni,ni->n',d,u))/(2*np.pi)**1.5
        grad=np.r_[-np.sum(val[:,None]*u,axis=0),np.zeros(3)]
        for k in range(3):
            K=skew(np.eye(3)[k]);dB=K@B-B@K
            grad[3+k]=val@(.5*np.einsum('ni,ij,nj->n',u,dB,u)-.5*np.einsum('nij,ji->n',inv,dB))
        return float(val.sum()),grad


class SE3Collision:
    """Conservative continuous occupied collision + optional certified free cells.

    Midpoint envelope padding bounds translation AND rotation at EVERY time:
      rho = ||p1-p0||/2 + 2*a_max*sin(theta/4).
    The rotated body Minkowski-summed with B(rho) encloses the swept body.
    Failed certificates are rejected, including depth exhaustion. A native free
    Gaussian is never trusted by itself: atlas cells must be clipped against
    ALL occupied support (construct CertifiedFreeAtlas with radius=0).
    """
    def __init__(self,body,means,occupied_shapes,*,atlas=None,max_depth=12,margin=1e-8):
        self.body=body;self.means=np.asarray(means,float).reshape(-1,3).copy()
        self.shapes=shapes(occupied_shapes,len(self.means),3)
        if not np.isfinite(self.means).all():raise ValueError('finite centers required')
        ext=np.sqrt(np.diagonal(self.shapes,axis1=1,axis2=2))
        self.lower=self.means-ext;self.upper=self.means+ext
        self.atlas=atlas;self.max_depth=max_depth;self.margin=margin
        if atlas is not None and atlas.radius!=0:raise ValueError('SO(3) requires body-independent radius=0 atlas')
        if atlas is not None and (not np.array_equal(atlas.means,self.means) or not np.array_equal(atlas.covs,self.shapes)):
            raise ValueError('free atlas and occupied collision model must match exactly')
        self.calls=self.free_hits=self.subdivisions=0

    def candidates(self,a,b):
        r=self.body.reach+self.margin
        return np.flatnonzero(np.all(self.upper>=np.minimum(a[:3],b[:3])-r,axis=1)&
                              np.all(self.lower<=np.maximum(a[:3],b[:3])+r,axis=1))

    def _free_envelope(self,center,shape):
        if self.atlas is None or not len(self.atlas.cells):return False
        ids=sorted(self.atlas.tree.query_ball_point(center,self.atlas.max_radius))
        self.atlas.queries+=1
        extent=np.sqrt(np.diag(shape))
        for i in ids:
            c=self.atlas.cells[i]
            if np.any(center-extent<c.lower) or np.any(center+extent>c.upper):continue
            if np.all(c.A@center+np.sqrt(np.einsum('ni,ij,nj->n',c.A,shape,c.A))<c.b-self.margin):
                self.free_hits+=1;self.atlas.hits+=1;return True
        return False

    def segment(self,a,b):
        a,b=pose(a),pose(b);ids=self.candidates(a,b);count=0;self.calls+=1
        def visit(x,y,depth):
            nonlocal count
            mid=interpolate(x,y,.5);B=self.body.shape(mid)
            rho=np.linalg.norm(y[:3]-x[:3])/2+2*self.body.reach*np.sin(angular_distance(x,y)/4)
            envelope=B if rho<1e-14 else minkowski_outer(B,np.eye(3)*rho*rho)
            d=mid[:3]-self.means[ids];length=np.linalg.norm(d,axis=1)
            n=d/np.maximum(length[:,None],1e-30)
            # Cheap separating plane; tight optimized Minkowski only when needed.
            gap=length-np.sqrt(np.einsum('ni,ij,nj->n',n,envelope,n))-np.sqrt(np.einsum('ni,nij,nj->n',n,self.shapes[ids],n))
            # Most edges have no close occupied support. Do not pay an atlas
            # search before an already sufficient cheap separating-plane test.
            if np.all(gap>self.margin):return True,'continuous_se3_swept_envelope'
            if self._free_envelope(mid[:3],envelope):return True,'certified_free_swept_body'
            clear=True
            for j in np.flatnonzero(gap<=self.margin):
                if optimized_contact(d[j],envelope,self.shapes[ids[j]])['value']>1+self.margin:continue
                clear=False
                if optimized_contact(d[j],B,self.shapes[ids[j]])['value']<=1+self.margin:
                    return False,'midpoint_overlap_or_unresolved_contact'
            if clear:return True,'continuous_se3_swept_envelope'
            if depth>=self.max_depth:return False,'uncertified_depth_limit'
            count+=1
            ok,why=visit(x,mid,depth+1)
            return visit(mid,y,depth+1) if ok else (ok,why)
        ok,why=visit(a,b,0);self.subdivisions+=count
        return SweptCertificate(ok,why,count)

    def __call__(self,a,b=None):return self.segment(a,a if b is None else b).certified
