import copy
from dataclasses import replace

import numpy as np
import pytest

from gmmapro.outdoor.semantic_map import GaussianSemanticConfig, GaussianSemanticMap
from gmmapro.outdoor.local_surface_competition import compete_parent_surface
from test_outdoor_semantic_map import FakeNativeMap


def setup_mapper():
    native = FakeNativeMap()
    parent = dict(component_id=10, mean=np.zeros(3), covariance=np.diag([25.,16.,.001]), is_free=False)
    native.components = [parent]
    config = GaussianSemanticConfig(adaptive_spatial_modes=True,
        surface_dominant_support="native_parent", local_surface_publication="competitive_observed",
        mode_surface_min_observations=2, mode_surface_minority_min_observations=8,
        mode_surface_min_parent_evidence=.02, mode_activation_observations=2,
        mode_activation_view_bins=2, surface_max_samples_per_mode=25)
    mapper = GaussianSemanticMap(native, config)
    mode = mapper._create_local_mode(10, 2, 1., np.zeros(3), np.diag([.01,.01,.001]),
                                    0, np.array([0.,-3.,1.]))
    mapper._update_local_mode(mode, 1., np.zeros(3), np.diag([.01,.01,.001]),
                              1, np.array([3.,0.,1.]))
    assert mode.state == "active" and mode.observations == 2
    mapper._map_min = -np.ones(3)
    mapper._map_max = np.ones(3)
    mapper._evidence = {10: {1:97.,2:3.}}
    return mapper, native, mode


def test_active_two_view_detail_competes_without_changing_geometry_or_evidence():
    mapper, native, mode = setup_mapper()
    assert not mapper._mode_surface_eligible(mode, 1)  # original threshold remains intact
    before = copy.deepcopy(mode)
    p, labels, conf = mapper.surface()
    assert np.any(labels == 2) and np.any(labels == 1)
    assert np.all((conf >= 0) & (conf <= 1))
    np.testing.assert_array_equal(mode.coordinate_sum, before.coordinate_sum)
    np.testing.assert_array_equal(mode.outer_sum, before.outer_sum)
    assert mode.weight == before.weight and mode.revision == before.revision
    assert mapper._evidence == {10: {1:97.,2:3.}}
    assert native.integrations == 0
    for a,b in zip(mapper.surface(), (p,labels,conf)):
        np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize("invalid", ["tentative", "rolled_back", "cross_parent", "missing_class", "single_view"])
def test_uncommitted_stale_or_missing_evidence_does_not_publish(invalid):
    mapper, native, mode = setup_mapper()
    if invalid in {"tentative", "rolled_back"}: mode.state = invalid
    elif invalid == "cross_parent": mode.parent_component_id = 20
    elif invalid == "missing_class": mapper._evidence[10].pop(2)
    elif invalid == "single_view": mode.observations = 1
    p, labels, conf = mapper.surface()
    assert set(labels) == {1}
    np.testing.assert_array_equal(p, mapper._sample_native_component(native.components[0]).astype(np.float32))


def test_rollback_removes_support_and_free_is_rejected():
    mapper, native, mode = setup_mapper()
    assert 2 in mapper.surface()[1]
    mapper._rollback_mode(mode.mode_id, "test_remove")
    assert 2 not in mapper.surface()[1]
    with pytest.raises(ValueError, match="free"):
        mapper._competitive_observed_surface(native.free[0], {1:1.})


def test_reliability_discount_does_not_cancel_within_class_normalization():
    parent=dict(component_id=1, mean=np.zeros(3), covariance=np.eye(3), is_free=False)
    record=dict(key=(1,1),parent_id=1,class_id=2,mean=np.zeros(3),covariance=np.eye(3)*.1,weight=1.)
    args=dict(floor_m=.2,sigma=2.5,margin=.1,native_confidence=.8)
    def decode(records): return compete_parent_surface(np.zeros((1,3)), parent, 1, {1:8.,2:2.}, records, **args)
    assert decode([record])[0][0] == 2
    assert decode([dict(record,reliability=.25)])[0][0] == 1
    with pytest.raises(ValueError,match="reliability"): decode([dict(record,reliability=2.)])
    split=[dict(record,key=(1,i),weight=.5,reliability=.25) for i in range(2)]
    for a,b in zip(decode(split), decode([dict(record,reliability=.25)])):
        np.testing.assert_array_equal(a,b)


def test_new_policy_is_opt_in_and_rejects_ambiguous_protocol_combinations():
    assert GaussianSemanticConfig().local_surface_publication == "legacy_persistence"
    with pytest.raises(ValueError): GaussianSemanticConfig(local_surface_publication="bad")
    with pytest.raises(ValueError): GaussianSemanticConfig(local_surface_publication="competitive_observed")
    mapper, _, _ = setup_mapper()
    with pytest.raises(ValueError): replace(mapper.config, surface_protocol_projection="hierarchical_density")
