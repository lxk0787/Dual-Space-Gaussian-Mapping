from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from gmmapro.outdoor.residual_local_modes import (
    build_residual_local_mode_surface, reproduce_capped_local_mode_surface,
)
from gmmapro.outdoor.semantic_map import GaussianSemanticConfig, GaussianSemanticMap


def fixture():
    geometry = {"component_ids": np.array([1, 2], np.uint64),
                "means": np.zeros((2, 3)), "covariances": np.tile(np.diag([4., 1., .01]), (2, 1, 1)),
                "is_free": np.array([False, True]), "semantic_labels": np.array([10, 0], np.uint16)}
    table = {"component_ids": np.array([1], np.uint64), "class_ids": np.array([10], np.uint16),
             "weights": np.array([100.])}
    modes = {"mode_ids": np.array([4, 3, 2, 1], np.uint64),
             "parent_component_ids": np.array([1, 1, 2, 1], np.uint64),
             "class_ids": np.full(4, 10, np.uint16), "weights": np.full(4, 10.),
             "observations": np.full(4, 10, np.uint32), "view_masks": np.full(4, 3, np.uint64),
             "states": np.array([2, 0, 1, 1], np.uint8),
             "spatial_mode_means": np.zeros((4, 3)),
             "spatial_mode_covariance_upper": np.tile([4., 0, 0, 1., 0, .01], (4, 1))}
    config = GaussianSemanticConfig(adaptive_spatial_modes=True, surface_dominant_support="native_parent",
                                    surface_sample_spacing_m=.5, surface_extent_sigma=2., surface_max_samples_per_mode=25,
                                    surface_orientation_source="parent_tangent", semantic_graph_refinement=False,
                                    semantic_region_prototypes=False)
    return geometry, table, modes, config


def test_capped_matches_live_sampler_and_only_active_occupied():
    g, t, m, c = fixture()
    capped = reproduce_capped_local_mode_surface(g, t, m, config=c)
    mapper = GaussianSemanticMap(None, c)
    live = mapper._sample_local_mode({"covariance": g["covariances"][0]},
                                    SimpleNamespace(center=np.zeros(3), covariance=lambda: np.diag([4., 1., .01])))
    np.testing.assert_array_equal(capped["xyz"], live.astype(np.float32))
    assert set(capped["mode_ids"]) == {1}
    assert set(capped["component_ids"]) == {1}
    dense = build_residual_local_mode_surface(g, t, m, config=c)
    assert len(dense["xyz"]) > len(capped["xyz"])
    assert set(dense["labels"]) == {10}


def test_free_semantics_and_missing_region_metadata_fail_closed():
    g, t, m, c = fixture()
    with pytest.raises(ValueError, match="semantic_regions"):
        build_residual_local_mode_surface(g, t, m, config=replace(c, semantic_region_prototypes=True))
    g["semantic_labels"][1] = 10
    with pytest.raises(ValueError, match="native ellipsoids"):
        build_residual_local_mode_surface(g, t, m, config=c)


def test_region_membership_preserves_a_supported_minority_mode():
    g, t, m, c = fixture()
    t = {"component_ids": np.array([1, 1], np.uint64), "class_ids": np.array([10, 11], np.uint16),
         "weights": np.array([100., 1.])}
    m["class_ids"][:] = 11
    c = replace(c, semantic_region_prototypes=True, mode_surface_min_parent_evidence=.1)
    region = {"committed": np.array([True]), "mode_offsets": np.array([0, 1], np.uint64),
              "mode_ids": np.array([1], np.uint64)}
    surface = build_residual_local_mode_surface(g, t, m, config=c, regions=region)
    assert len(surface["xyz"]) > 0
    region["committed"][:] = False
    empty = build_residual_local_mode_surface(g, t, m, config=c, regions=region)
    assert len(empty["xyz"]) == 0


def test_order_determinism_and_no_silent_coarsening():
    g, t, m, c = fixture()
    first = build_residual_local_mode_surface(g, t, m, config=c)
    second = build_residual_local_mode_surface(g, t, {k: v[::-1] for k, v in m.items()}, config=c)
    for key in first:
        np.testing.assert_array_equal(first[key], second[key])
    with pytest.raises(ValueError, match="sample guard"):
        build_residual_local_mode_surface(g, t, m, config=c, max_samples_per_mode=2)
