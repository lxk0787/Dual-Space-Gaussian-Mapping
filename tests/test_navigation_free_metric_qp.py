import math
import numpy as np
import pytest
from gmmapro.navigation.free_metric_qp import bernstein_gram,free_metric_quadratic,sphere_containment_lmi


def test_exact_integral_convexity_and_gradient():
    rng=np.random.default_rng(13);A=rng.normal(size=(3,3));Q=A@A.T+np.eye(3)*.4
    c=np.array([4.,-3.,.55]);cp=rng.normal(size=(7,3))+c;z=cp.T.ravel()
    P,q,k=free_metric_quadratic(c,Q,weight=.27)
    assert np.linalg.eigvalsh(P).min()>0
    # 16-point Gauss-Legendre integrates the degree12 cost exactly.
    t,w=np.polynomial.legendre.leggauss(16);t=(t+1)/2;w=w/2
    B=np.array([math.comb(6,i)*t**i*(1-t)**(6-i) for i in range(7)]).T
    d=B@cp-c;reference=.27*np.sum(w*np.einsum('ni,ij,nj->n',d,np.linalg.inv(Q),d))
    assert .5*z@P@z+q@z+k==pytest.approx(reference,abs=1e-13)
    delta=rng.normal(size=21);eps=1e-5
    f=lambda u:.5*u@P@u+q@u+k
    assert ((f(z+eps*delta)-f(z-eps*delta))/(2*eps))==pytest.approx(delta@(P@z+q),abs=1e-8)
    np.testing.assert_allclose(bernstein_gram(6).sum(1),1/7)


def test_coordinate_translation_and_rotation_invariance_and_disabled():
    rng=np.random.default_rng(14);cp=rng.normal(size=(7,3));c=np.array([2.,1.,3.]);Q=np.diag([4.,.7,.1]);shift=np.array([20.,-40.,8.])
    R,_=np.linalg.qr(rng.normal(size=(3,3)))
    def value(points,center,shape):
        P,q,k=free_metric_quadratic(center,shape);z=points.T.ravel();return .5*z@P@z+q@z+k
    assert value(cp,c,Q)==pytest.approx(value(cp+shift,c+shift,Q),rel=1e-12)
    assert value(cp,c,Q)==pytest.approx(value(cp@R.T,c@R.T,R@Q@R.T),rel=1e-12)
    P,q,k=free_metric_quadratic(c,Q,weight=0.)
    assert not P.any() and not q.any() and k==0


def test_slemma_full_ball_containment_and_failed_certificate():
    # Radius .23 ball centered at origin inside a radius2 ellipsoid.
    Q=np.eye(3)*4.;c=np.zeros(3);p=np.array([.3,.2,0.]);radius=.23
    M=sphere_containment_lmi(c,Q,p,radius,.2)
    assert np.linalg.eigvalsh(M).min()>0
    rng=np.random.default_rng(15);u=rng.normal(size=(2000,3));u/=np.linalg.norm(u,axis=1)[:,None]
    d=p+radius*u-c;assert np.max(np.einsum('ni,ij,nj->n',d,np.linalg.inv(Q),d))<1
    # An outside sphere cannot get this positive certificate.
    for eta in np.linspace(0,1,101):
        assert np.linalg.eigvalsh(sphere_containment_lmi(c,Q,[2.,0,0],radius,eta)).min()<0


@pytest.mark.parametrize('shape',[np.zeros((3,3)),np.diag([1.,-1.,1.]),np.ones((2,2))])
def test_bad_metrics_rejected(shape):
    with pytest.raises(ValueError):free_metric_quadratic([0,0,0],shape)
