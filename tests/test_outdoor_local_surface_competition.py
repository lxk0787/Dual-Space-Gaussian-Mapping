import copy
from dataclasses import replace

import numpy as np
import pytest

from gmmapro.outdoor.local_surface_competition import compete_parent_surface, surface_kernel
from gmmapro.outdoor.semantic_map import GaussianSemanticConfig


def fixture():
    parent=dict(component_id=7,is_free=False,mean=np.zeros(3),covariance=np.diag([25.,16.,.0001]))
    mode=dict(key=(1,3),parent_id=7,class_id=2,mean=np.zeros(3),covariance=np.diag([.01,.01,.0001]),weight=2.)
    return parent,mode


def decode(points,parent,candidates,table=None):
    return compete_parent_surface(points,parent,1,table or {1:99.,2:1.},candidates,
        floor_m=.2,sigma=2.5,margin=.1,native_confidence=.99)


def test_compact_minority_competes_with_broad_parent_not_global_prior():
    parent,mode=fixture();p=np.array([[0,0,0],[3,0,0],[0,0,1.]])
    labels,confidence=decode(p,parent,[mode])
    assert labels.tolist()==[2,1,1]
    assert confidence[0]>.5
    assert confidence[1]==np.float32(.99)


def test_mode_split_conserves_class_mass_and_is_order_invariant():
    parent,mode=fixture();p=np.array([[0,0,0],[.2,.1,0],[3,0,0]])
    expected=decode(p,parent,[mode])
    pieces=[dict(mode,key=(1,i),weight=.5) for i in range(4)]
    for candidates in (pieces,list(reversed(pieces))):
        result=decode(p,parent,candidates)
        for a,b in zip(result,expected):np.testing.assert_allclose(a,b,rtol=1e-7)


def test_rotation_scaling_and_thickness_invariants():
    parent,mode=fixture();p=np.array([[0,0,0],[.2,.1,0],[3,0,0]])
    expected=decode(p,parent,[mode])[0]
    angle=.7;r=np.array([[np.cos(angle),0,np.sin(angle)],[0,1,0],[-np.sin(angle),0,np.cos(angle)]])
    rotated=lambda c:dict(c,mean=r@c['mean'],covariance=r@c['covariance']@r.T)
    np.testing.assert_array_equal(decode(p@r.T,rotated(parent),[rotated(mode)])[0],expected)
    for thickness in (.0001,1e-8):
        cov=mode['covariance'].copy();cov[2,2]=thickness
        np.testing.assert_allclose(surface_kernel(p,np.zeros(3),cov,.2,2.5),
                                   surface_kernel(p,np.zeros(3),mode['covariance'],.2,2.5))


def test_missing_mass_cross_parent_and_free_are_not_invented():
    parent,mode=fixture();p=np.zeros((1,3))
    assert decode(p,parent,[mode],{1:99.})[0].tolist()==[1]
    with pytest.raises(ValueError,match='cross-parent'):decode(p,parent,[dict(mode,parent_id=99)])
    with pytest.raises(ValueError,match='free Gaussian'):decode(p,dict(parent,is_free=True),[mode])
    with pytest.raises(ValueError,match='duplicate'):decode(p,parent,[mode,mode])
    assert GaussianSemanticConfig().region_surface_override_rule=='legacy_confidence'
    with pytest.raises(ValueError):GaussianSemanticConfig(region_surface_override_rule='bad')


def test_backend_keeps_committed_modes_immutable_and_rejects_rollback():
    # Reuse the deterministic existing lifecycle fixture, without a real model.
    from test_outdoor_semantic_map import _region_test_mapper
    mapper,native=_region_test_mapper(region_surface_local_override=True,
        region_surface_override_sources='committed_support',region_surface_override_rule='local_surface_density')
    mapper._build_semantic_regions(native.components)
    parent=dict(component_id=10,is_free=False,mean=np.zeros(3),covariance=np.diag([25.,16.,.01]))
    before=copy.deepcopy(mapper._local_modes)
    label,_=mapper._override_parent_surface_with_regions(10,np.zeros((1,3)),1,.99,
        parent_component=parent,parent_table={1:99.,2:1.})
    assert label.tolist()==[2]
    for key,old in before.items():
        new=mapper._local_modes[key]
        assert (old.mode_id,old.class_id,old.parent_component_id,old.weight,old.state)==(
            new.mode_id,new.class_id,new.parent_component_id,new.weight,new.state)
        np.testing.assert_array_equal(old.coordinate_sum,new.coordinate_sum)
    mapper._local_modes[1].state='rolled_back'
    label,_=mapper._override_parent_surface_with_regions(10,np.zeros((1,3)),1,.99,
        parent_component=parent,parent_table={1:99.,2:1.})
    assert label.tolist()==[1]
