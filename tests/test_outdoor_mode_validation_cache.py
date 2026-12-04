from types import SimpleNamespace
import numpy as np
import pytest

from gmmapro.outdoor.mode_validation_cache import ModeSupportValidationCache


def original(components,parents,modes,floor=1e-6,gate=9.):
    result=[]
    for c in sorted(components,key=lambda c:c['component_id']):
        inv=np.linalg.inv(c['covariance']+np.eye(3)*floor)
        for mid in sorted(parents.get(c['component_id'],())):
            d=modes[mid].center-c['mean']
            if float(d@inv@d)>gate:result.append(mid)
    return result


def test_exact_cache_invalidates_parent_change_child_revision_and_query_departure():
    cache=ModeSupportValidationCache()
    c=dict(component_id=10,mean=np.zeros(3),covariance=np.eye(3),is_free=False)
    modes={1:SimpleNamespace(center=np.array([1.,0.,0.]),revision=0)};parents={10:{1}}
    def check(cs):
        result=cache.invalid_modes(cs,parents,modes,floor=1e-6,gate=9.)
        assert result==original(cs,parents,modes)
    check([c]);check([c]);assert cache.tests==1 and cache.hits==1
    modes[1].center=np.array([4.,0.,0.]);modes[1].revision+=1
    check([c]);assert cache.tests==2
    # Emulate caller's rollback/deletion. Missing mode must never reappear.
    parents[10].remove(1);modes.pop(1);check([c]);assert not cache.entries
    modes[2]=SimpleNamespace(center=np.array([1.,0.,0.]),revision=0);parents[10].add(2)
    check([c]);c['covariance']*=.01;check([c]);assert cache.tests==4
    check([]);assert cache.logical_bytes()==0
    check([c]);assert cache.tests==5
    free=dict(c,is_free=True)
    with pytest.raises(ValueError,match='free'):check([free])


def test_native_lineage_reparent_and_same_revision_new_id_not_stale():
    cache=ModeSupportValidationCache()
    cs=[dict(component_id=10,mean=np.zeros(3),covariance=np.eye(3)),
        dict(component_id=20,mean=np.ones(3)*100,covariance=np.eye(3))]
    modes={1:SimpleNamespace(center=np.zeros(3),revision=2)}
    assert cache.invalid_modes(cs,{10:{1}},modes,floor=1e-6,gate=9)==[]
    assert cache.invalid_modes(cs,{20:{1}},modes,floor=1e-6,gate=9)==[1]


def test_scalar_gate_boundary_ties_match_original():
    cache=ModeSupportValidationCache()
    c=dict(component_id=1,mean=np.zeros(3),covariance=np.diag([2.,3.,4.]))
    boundary=np.sqrt(9.*(2.+1e-6))
    modes={i:SimpleNamespace(center=np.array([v,0.,0.]),revision=1)
           for i,v in enumerate([np.nextafter(boundary,0),boundary,np.nextafter(boundary,np.inf)])}
    expected=original([c],{1:set(modes)},modes)
    assert cache.invalid_modes([c],{1:set(modes)},modes,floor=1e-6,gate=9.)==expected
