"""Independent mathematical kernels, NOT copies of the upstream solvers.

CDC 2024 (arXiv:2409.12007): optimized Minkowski outer parameter.
FOCI (arXiv:2505.08510): Gaussian overlap and pose derivatives.
Shapes are bounded ellipsoids for hard tests, covariances for overlap costs;
these meanings must be selected explicitly by the caller. No probability or
physical-safety interpretation is inferred from a native GMMap component.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize_scalar
from .ellipsoid_planner import minkowski_outer


def rotation_yaw(theta):
    c,s=np.cos(theta),np.sin(theta)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]]), np.array([[-s,-c,0],[c,-s,0],[0,0,0.]])


def _spd(q):
    q=np.asarray(q,float)
    if q.shape!=(3,3) or not np.isfinite(q).all() or not np.allclose(q,q.T) or np.linalg.eigvalsh(q).min()<=0:
        raise ValueError('finite symmetric positive definite 3D shape required')
    return q


def gamma_bounds(a,b):
    ea,eb=np.linalg.eigvalsh(_spd(a)),np.linalg.eigvalsh(_spd(b))
    return .5*np.log(eb[0]/ea[-1]),.5*np.log(eb[-1]/ea[0])


def contact_value(displacement,a,b,gamma):
    """A=robot, B=obstacle. q>=1 certifies nonintersecting interiors."""
    d=np.asarray(displacement,float);eg=np.exp(gamma);em=np.exp(-gamma)
    if d.shape!=(3,) or not np.isfinite(d).all() or not np.isfinite([eg,em]).all():raise ValueError('finite displacement and gamma required')
    q=(1+eg)*a+(1+em)*b
    u=np.linalg.solve(q,d)
    return float(d@u),2*u,-float(u@(eg*a-em*b)@u)


def optimized_contact(displacement,a,b):
    """Maximize q over gamma, with paper eigenvalue-derived finite bounds.

    A numerical underestimate may reject a safe pair but cannot make q>1 a
    false certificate: EVERY gamma gives a valid outer bound.
    """
    a,b=_spd(a),_spd(b);lo,hi=gamma_bounds(a,b)
    if hi-lo<1e-12:g=(lo+hi)/2
    else:
        fit=minimize_scalar(lambda g:-contact_value(displacement,a,b,g)[0],bounds=(lo,hi),
            method='bounded',options={'xatol':1e-11})
        g=max([lo,hi,float(fit.x)],key=lambda v:contact_value(displacement,a,b,v)[0])
    value,gradient,_=contact_value(displacement,a,b,g)
    return dict(value=value,gamma=g,translation_gradient=gradient)


def pose_contact(pose,body_offset,body_shape,obstacle_center,obstacle_shape,gamma=None):
    """Pose=(x,y,z,yaw), including offset AND rotated covariance derivatives."""
    r,dr=rotation_yaw(pose[3]);a=r@body_shape@r.T;da=dr@body_shape@r.T+r@body_shape@dr.T
    d=np.asarray(pose[:3])+r@body_offset-obstacle_center
    if gamma is None:gamma=optimized_contact(d,a,obstacle_shape)['gamma']
    value,gx,_=contact_value(d,a,obstacle_shape,gamma)
    u=gx/2;gyaw=float(gx@(dr@body_offset)-(1+np.exp(gamma))*(u@da@u))
    return value,np.r_[gx,gyaw],gamma


def pose_overlap(pose,body_offset,body_covariance,means,covariances,weights=None,mode='normalized'):
    """Value and analytic 4D pose gradient for one robot Gaussian.

    normalized = actual integral of two normalized Gaussian densities.
    foci_legacy = official 1000/det kernel, not a probability. Input weights
    are summed, not implicitly divided by component count; split invariance
    then holds when mixture mass is conserved. Callers can explicitly normalize.
    """
    if mode not in ('normalized','foci_legacy'):raise ValueError('overlap mode')
    _spd(body_covariance)
    means=np.asarray(means,float).reshape(-1,3);covariances=np.asarray(covariances,float).reshape(-1,3,3)
    if not np.isfinite(means).all() or not np.isfinite(pose).all() or not np.isfinite(body_offset).all():raise ValueError('finite means and pose required')
    if len(means)!=len(covariances):raise ValueError('component count mismatch')
    if not len(means):return 0.,np.zeros(4)
    if not np.isfinite(covariances).all() or not np.allclose(covariances,covariances.swapaxes(1,2)) or np.linalg.eigvalsh(covariances).min()<=0:
        raise ValueError('positive definite component covariances required')
    weights=np.ones(len(means)) if weights is None else np.asarray(weights,float)
    if weights.shape!=(len(means),) or np.any(weights<0) or not np.isfinite(weights).all():raise ValueError('mixture weights')
    r,dr=rotation_yaw(pose[3]);a=r@body_covariance@r.T;da=dr@body_covariance@r.T+r@body_covariance@dr.T
    d=np.asarray(pose[:3])+r@body_offset-means;c=covariances+a
    sign,logdet=np.linalg.slogdet(c)
    if np.any(sign<=0):raise ValueError('invalid convolved covariance')
    inverse=np.linalg.inv(c);u=np.einsum('nij,nj->ni',inverse,d)
    power=.5 if mode=='normalized' else 1.
    constant=-1.5*np.log(2*np.pi) if mode=='normalized' else np.log(1000.)
    values=weights*np.exp(constant-power*logdet-.5*np.einsum('ni,ni->n',d,u))
    grad=-np.sum(values[:,None]*u,axis=0)
    logyaw=-u@(dr@body_offset)+.5*np.einsum('ni,ij,nj->n',u,da,u)-power*np.einsum('nij,ji->n',inverse,da)
    return float(values.sum()),np.r_[grad,float(values@logyaw)]


@dataclass
class SweptCertificate:
    certified: bool
    reason: str
    subdivisions: int


def certify_pose_segment(start,end,offsets,body_shapes,occupied_means,occupied_shapes,
                         free_means=None,free_shapes=None,require_free=False,max_depth=14,tolerance=1e-8):
    """Conservative continuous proof for linear xyz and UNWRAPPED linear yaw.

    Midpoint shape + translation/rotation displacement ball contains the whole
    swept body. Subdivide if that envelope cannot be certified. Exhausted depth
    is UNKNOWN/rejected, never declared safe. No sampled acceptance criterion.
    Assumes the supplied occupied ellipsoids ARE bounded forbidden solids.
    """
    offsets=np.asarray(offsets,float).reshape(-1,3)
    body_shapes=np.asarray([_spd(q) for q in body_shapes])
    if len(offsets)!=len(body_shapes) or not len(offsets):raise ValueError('robot parts')
    oc=np.asarray(occupied_means,float).reshape(-1,3);oq=np.asarray([_spd(q) for q in occupied_shapes]).reshape(-1,3,3)
    if not np.isfinite(offsets).all() or not np.isfinite(oc).all():raise ValueError('finite component centers required')
    if len(oc)!=len(oq):raise ValueError('obstacle parts')
    if require_free:
        fc=np.asarray(free_means,float).reshape(-1,3);fq=np.asarray([_spd(q) for q in free_shapes]).reshape(-1,3,3)
        if not np.isfinite(fc).all():raise ValueError('finite free centers required')
        if len(fc)!=len(fq):raise ValueError('free parts')
        whiten=np.linalg.inv(np.linalg.cholesky(fq))
    count=0
    def visit(a,b,depth):
        nonlocal count
        mid=(a+b)/2;r,_=rotation_yaw(mid[3]);all_clear=True
        for offset,q in zip(offsets,body_shapes):
            c=mid[:3]+r@offset;rotated=r@q@r.T
            radius=np.linalg.norm(offset)+np.sqrt(np.linalg.eigvalsh(q)[-1])
            maxangle=abs(b[3]-a[3])/2
            padding=np.linalg.norm(b[:3]-a[:3])/2+2*radius*np.sin(min(maxangle,np.pi)/2)
            sweep=rotated if padding<=1e-15 else minkowski_outer(rotated,np.eye(3)*padding**2)
            for center,shape in zip(oc,oq):
                if np.linalg.norm(c-center)>np.sqrt(np.linalg.eigvalsh(sweep)[-1])+np.sqrt(np.linalg.eigvalsh(shape)[-1]):continue
                if optimized_contact(c-center,sweep,shape)['value']<=1+tolerance:
                    if optimized_contact(c-center,rotated,shape)['value']<1-tolerance:return False,'midpoint_collision'
                    all_clear=False
            if require_free:
                distance=np.linalg.norm(np.einsum('nij,nj->ni',whiten,c-fc),axis=1)
                extent=np.sqrt(np.linalg.eigvalsh(whiten@sweep@whiten.swapaxes(1,2))[:,-1])
                if not np.any(distance+extent<1-tolerance):all_clear=False
        if all_clear:return True,'continuous_swept_envelope'
        if depth>=max_depth:return False,'uncertified_at_depth_limit'
        count+=1
        ok,why=visit(a,mid,depth+1)
        return visit(mid,b,depth+1) if ok else (ok,why)
    a,b=np.asarray(start,float),np.asarray(end,float)
    if a.shape!=(4,) or b.shape!=(4,) or not np.isfinite([a,b]).all():raise ValueError('finite xyz/yaw poses required')
    ok,why=visit(a,b,0)
    return SweptCertificate(ok,why,count)


def bezier_body_envelope(controls,offset,shape):
    """Enclose all translated/yaw-rotated robot points over a Bezier span.

    Translation lies in the control hull; unwrapped yaw lies in the scalar
    control interval. Combining both bounds is conservative, independent of
    sampling resolution. Valid for any Bezier degree >=1.
    """
    controls=np.asarray(controls,float)
    if controls.ndim!=2 or controls.shape[1]!=4 or len(controls)<2 or not np.isfinite(controls).all():raise ValueError('Bezier xyz/yaw controls')
    shape=_spd(shape);offset=np.asarray(offset,float)
    if offset.shape!=(3,) or not np.isfinite(offset).all():raise ValueError('finite body offset required')
    center=controls[:,:3].mean(0);angle=(controls[:,3].min()+controls[:,3].max())/2
    r,_=rotation_yaw(angle);q=r@shape@r.T
    trans=np.linalg.norm(controls[:,:3]-center,axis=1).max()
    angle_range=np.ptp(controls[:,3])/2
    reach=np.linalg.norm(offset)+np.sqrt(np.linalg.eigvalsh(shape)[-1])
    padding=trans+2*reach*np.sin(min(angle_range,np.pi)/2)
    return center+r@offset,q if padding<1e-15 else minkowski_outer(q,np.eye(3)*padding**2)


def certify_bezier(controls,offsets,body_shapes,occupied_means,occupied_shapes,max_depth=14,
                   *,free_means=None,free_shapes=None,require_free=False):
    """Continuous bounded-solid collision certificate via de Casteljau splits.

    Optional free cells must already have an explicit trusted/model certificate.
    Each recursively bounded body envelope must fit ONE cell (different spans
    may use different cells). Merely putting controls in the union is not enough.
    """
    controls=np.asarray(controls,float);offsets=np.asarray(offsets,float).reshape(-1,3)
    body_shapes=np.asarray([_spd(q) for q in body_shapes]);oc=np.asarray(occupied_means,float).reshape(-1,3)
    if not np.isfinite(oc).all() or not np.isfinite(offsets).all():raise ValueError('finite component centers required')
    oq=np.asarray([_spd(q) for q in occupied_shapes]).reshape(-1,3,3)
    if len(offsets)!=len(body_shapes) or not len(offsets) or len(oc)!=len(oq):raise ValueError('component counts')
    if require_free:
        fc=np.asarray(free_means,float).reshape(-1,3)
        fq=np.asarray([_spd(q) for q in free_shapes]).reshape(-1,3,3)
        if len(fc)!=len(fq) or not np.isfinite(fc).all():raise ValueError('free components')
        whiten=np.linalg.inv(np.linalg.cholesky(fq))
    count=0
    def visit(cp,depth):
        nonlocal count
        triangle=[cp]
        while len(triangle[-1])>1:triangle.append((triangle[-1][:-1]+triangle[-1][1:])/2)
        mid=triangle[-1][0];all_clear=True
        for offset,q in zip(offsets,body_shapes):
            c,sweep=bezier_body_envelope(cp,offset,q)
            for center,shape in zip(oc,oq):
                if np.linalg.norm(c-center)>np.sqrt(np.linalg.eigvalsh(sweep)[-1])+np.sqrt(np.linalg.eigvalsh(shape)[-1]):continue
                if optimized_contact(c-center,sweep,shape)['value']<=1+1e-8:
                    all_clear=False
                    if pose_contact(mid,offset,q,center,shape)[0]<1-1e-8:return False,'midpoint_collision'
            if require_free:
                distance=np.linalg.norm(np.einsum('nij,nj->ni',whiten,c-fc),axis=1)
                extent=np.sqrt(np.linalg.eigvalsh(whiten@sweep@whiten.swapaxes(1,2))[:,-1])
                if not np.any(distance+extent<1-1e-8):all_clear=False
        if all_clear:return True,'continuous_bezier_envelope'
        if depth>=max_depth:return False,'uncertified_at_depth_limit'
        count+=1
        left=np.array([level[0] for level in triangle]);right=np.array([level[-1] for level in triangle[::-1]])
        ok,why=visit(left,depth+1)
        return visit(right,depth+1) if ok else (ok,why)
    ok,why=visit(controls,0)
    return SweptCertificate(ok,why,count)
