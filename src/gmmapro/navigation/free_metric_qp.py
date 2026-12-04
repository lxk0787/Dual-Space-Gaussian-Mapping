"""Exact, optional native-free Bezier quadratic cost; no safety override.

This numerical building block is not enabled in the frozen Splat benchmark.
Centers/metrics are fixed per segment, so adding its P/q preserves convexity.
Decision ordering matches upstream: all x coefficients, then y, then z.
"""
import math
import numpy as np


def bernstein_gram(degree):
    if not isinstance(degree,int) or degree<1:
        raise ValueError('positive integer degree required')
    n=degree+1
    return np.array([[math.comb(degree,i)*math.comb(degree,j)/
                      ((2*degree+1)*math.comb(2*degree,i+j))
                      for j in range(n)] for i in range(n)],float)


def free_metric_quadratic(center,shape,*,degree=6,weight=1.):
    """Return P, q, constant for .5 z^T P z + q^T z + constant.

    Exactly integrates weight*(p(t)-center)^T inv(shape)*(p(t)-center),
    t in [0,1]. `shape` is a chosen free metric, NOT an occupied obstacle.
    No raw Gaussian mixing mass is implicitly interpreted as confidence.
    """
    c=np.asarray(center,float);Q=np.asarray(shape,float)
    if c.shape!=(3,) or not np.isfinite(c).all():raise ValueError('finite 3D center')
    if Q.shape!=(3,3) or not np.isfinite(Q).all() or not np.allclose(Q,Q.T,atol=1e-12,rtol=1e-12):
        raise ValueError('symmetric finite 3D shape')
    if np.linalg.eigvalsh(Q).min()<=0:raise ValueError('positive definite shape')
    if not np.isfinite(weight) or weight<0:raise ValueError('nonnegative finite weight')
    G=bernstein_gram(degree);W=np.linalg.inv(Q);v=np.full(degree+1,1/(degree+1))
    return 2*weight*np.kron(W,G),-2*weight*np.kron(W@c,v),float(weight*(c@W@c))


def sphere_containment_lmi(center,shape,position,radius,multiplier):
    """7x7 affine S-lemma matrix: PSD certifies sphere subset of ellipsoid.

    This only encodes containment in the supplied ellipsoid, not truth of free
    observations or separation from occupied. Requires SDP, not a plain QP.
    """
    c=np.asarray(center,float);p=np.asarray(position,float);Q=np.asarray(shape,float)
    # Reuse shape/center validation without inferring free-space safety.
    free_metric_quadratic(c,Q,weight=0.)
    if p.shape!=(3,) or not np.isfinite(p).all():raise ValueError('finite 3D position')
    if not np.isfinite([radius,multiplier]).all() or radius<0 or multiplier<0:
        raise ValueError('nonnegative radius and S-lemma multiplier')
    out=np.zeros((7,7));out[:3,:3]=multiplier*np.eye(3);out[3,3]=1-multiplier
    out[:3,4:]=radius*np.eye(3);out[4:,:3]=radius*np.eye(3)
    out[3,4:]=p-c;out[4:,3]=p-c;out[4:,4:]=Q
    return out
