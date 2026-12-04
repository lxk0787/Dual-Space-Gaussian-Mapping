from types import SimpleNamespace
import numpy as np
import pytest
from gmmapro.outdoor.coverage_field_readout import parent_prior, conditional_parent, coverage_probabilities
from gmmapro.outdoor.field_support import GeometrySnapshot, EllipsoidSupportIndex
from gmmapro.outdoor.field_evidence import FieldConfig


def row(active=False):
    return dict(ids=np.array([0, 10, 20]), raw=np.array([[.1, .8, .1], [.1, .1, .8]]),
        q=np.array([[.05, .9, .05], [.05, .05, .9]]), masses=np.array([3., 1.]), active=active,
        means=np.array([[0., 0, 0], [.5, 0, 0]]), cov=np.repeat(np.eye(3)[None], 2, axis=0),
        support=[np.array([[0., 0, 0]]), np.array([[.5, 0, 0]])])


def test_parent_preserves_unknown_and_unequal_mass():
    ids, p = parent_prior(row())
    assert ids.tolist() == [0, 10, 20]
    np.testing.assert_allclose(p, [.1, .625, .275])
    z=row(); z['masses'][:]=0
    assert parent_prior(z)[1].tolist() == [1., 0., 0.]
    z['masses'][0]=-1
    with pytest.raises(ValueError):parent_prior(z)


def test_inactive_uses_parent_but_active_gap_remains_unknown_by_default():
    cfg=FieldConfig(); p=np.array([[10., 0, 0]])
    _, values, derivative=conditional_parent(p,row(False),cfg)
    np.testing.assert_allclose(values[0],[.1,.625,.275]);assert not derivative.any()
    _, values, _=conditional_parent(p,row(True),cfg)
    assert values.tolist()==[[1.,0.,0.]]
    _, values, _=conditional_parent(p,row(True),cfg,backoff_active_unknown=True)
    np.testing.assert_allclose(values[0],[.1,.625,.275])


@pytest.mark.parametrize('backoff',[False,True])
def test_conditional_gradient_finite_difference(backoff):
    cfg=FieldConfig(support_radius_m=3.);p=np.array([[.1,.02,.03]])
    _,v,g=conditional_parent(p,row(True),cfg,backoff_active_unknown=backoff)
    np.testing.assert_allclose(v.sum(1),1.);np.testing.assert_allclose(g.sum(1),0.,atol=1e-14)
    for dim in range(3):
        a=p.copy();b=p.copy();a[:,dim]+=1e-6;b[:,dim]-=1e-6
        va=conditional_parent(a,row(True),cfg,backoff_active_unknown=backoff)[1]
        vb=conditional_parent(b,row(True),cfg,backoff_active_unknown=backoff)[1]
        np.testing.assert_allclose((va-vb)/2e-6,g[:,:,dim],atol=1e-9)


def test_cross_parent_pruning_mass_gradient_and_free_exclusion():
    records=[dict(component_id=1,is_free=False,mean=[0,0,0],covariance=np.eye(3)),
             dict(component_id=2,is_free=False,mean=[1,0,0],covariance=np.eye(3)),
             dict(component_id=3,is_free=True,mean=[0,0,0],covariance=np.eye(3))]
    snapshot=GeometrySnapshot.from_records(records,0)
    a=row(False);b=row(False);b['raw']=a['raw'][:,[0,2,1]]
    backend=SimpleNamespace(config=FieldConfig(top_k=1),snapshot=snapshot,index=EllipsoidSupportIndex(snapshot),
                            decoder=SimpleNamespace(cache={1:a,2:b}))
    p=np.array([[.1,.03,.02],[99,0,0]])
    ids,v,g=coverage_probabilities(backend,p,return_gradient=True)
    assert ids.tolist()==[0,10,20];np.testing.assert_allclose(v.sum(1),1.)
    assert v.toarray()[1].tolist()==[1.,0.,0.]
    assert np.count_nonzero(v.toarray()[0,1:])==1
    for dim in range(3):
        plus=p.copy();minus=p.copy();plus[:,dim]+=1e-6;minus[:,dim]-=1e-6
        vp=coverage_probabilities(backend,plus)[1].toarray();vm=coverage_probabilities(backend,minus)[1].toarray()
        np.testing.assert_allclose((vp-vm)/2e-6,g[dim].toarray(),atol=1e-9)
        np.testing.assert_allclose(np.asarray(g[dim].sum(1)),0.,atol=1e-14)
