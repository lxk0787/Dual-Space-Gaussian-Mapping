import numpy as np

from gmmapro.segmentation.gmmap_structure import (
    EntityFusionConfig,
    GMMapStructureCache,
    GMMapStructureConfig,
    StructuralRegionResult,
    fuse_cropformer_with_structure,
    project_gaussian_structure,
)


def component(component_id, mean, covariance, *, is_free=False, boundary=0.0):
    return {
        "component_id": component_id,
        "mean": np.asarray(mean, np.float32),
        "covariance": np.asarray(covariance, np.float32),
        "is_free": is_free,
        "occupancy_mean": 1.0,
        "occupancy_variance": 0.0,
        "measurement_count": 4,
        "boundary_strength": boundary,
        # Deliberately conflicting metadata: geometry projection must ignore it.
        "instance_evidence": {999: (100.0, 10)},
    }


def camera():
    intrinsics = np.array([[50.0, 0.0, 9.5], [0.0, 50.0, 9.5], [0.0, 0.0, 1.0]])
    return intrinsics, np.eye(4, dtype=np.float32)


def test_projection_ignores_free_and_instance_evidence():
    depth = np.full((20, 20), 2.0, np.float32)
    intrinsics, pose = camera()
    covariance = np.diag([0.08, 0.08, 0.005])
    result = project_gaussian_structure(
        depth,
        intrinsics,
        pose,
        [
            component(1, [-0.12, 0.0, 2.0], covariance),
            component(2, [0.12, 0.0, 2.0], covariance),
            component(3, [0.0, 0.0, 2.0], covariance, is_free=True),
        ],
        GMMapStructureConfig(minimum_region_pixels=4),
    )
    assert result.statistics["occupied_components"] == 2
    assert 999 not in np.unique(result.label_map)
    assert np.count_nonzero(result.label_map) > 0
    assert set(np.unique(result.component_map)) <= {0, 1, 2}
    assert result.statistics["timing_total_us"] >= 0


def test_projection_is_deterministic_under_component_input_permutation():
    depth = np.full((20, 20), 2.0, np.float32)
    depth[:, 9:11] = 0.0
    intrinsics, pose = camera()
    covariance = np.diag([0.04, 0.04, 0.004])
    components = [
        component(7, [-0.16, 0.0, 2.0], covariance),
        component(3, [0.16, 0.0, 2.0], covariance),
    ]
    config = GMMapStructureConfig(
        minimum_region_pixels=4,
        graph_radius_scale=4.0,
        graph_mahalanobis_squared=10.0,
    )
    forward = project_gaussian_structure(
        depth, intrinsics, pose, components, config
    )
    reverse = project_gaussian_structure(
        depth, intrinsics, pose, list(reversed(components)), config
    )

    np.testing.assert_array_equal(forward.label_map, reverse.label_map)
    np.testing.assert_array_equal(forward.component_map, reverse.component_map)
    np.testing.assert_allclose(forward.support_map, reverse.support_map)
    assert forward.region_components == reverse.region_components


def test_structure_cache_is_exact_and_invalidates_changed_component():
    depth = np.full((20, 20), 2.0, np.float32)
    intrinsics, pose = camera()
    covariance = np.diag([0.04, 0.04, 0.004])
    raw = [component(1, [0., 0., 2.], covariance)]
    config = GMMapStructureConfig(minimum_region_pixels=4)
    cache = GMMapStructureCache()
    first = project_gaussian_structure(depth, intrinsics, pose, raw, config, cache)
    second = project_gaussian_structure(depth, intrinsics, pose, raw, config, cache)
    np.testing.assert_array_equal(first.component_map, second.component_map)
    np.testing.assert_array_equal(first.label_map, second.label_map)
    assert second.statistics["structure_component_cache_hits"] >= 1
    changed = [component(1, [.1, 0., 2.], covariance)]
    third = project_gaussian_structure(depth, intrinsics, pose, changed, config, cache)
    assert third.statistics["structure_component_cache_misses"] >= 2
    assert not np.array_equal(second.support_map, third.support_map)


def test_boundary_strength_prevents_gaussian_graph_merge():
    depth = np.full((20, 20), 2.0, np.float32)
    intrinsics, pose = camera()
    covariance = np.diag([0.05, 0.05, 0.004])
    common = dict(
        minimum_region_pixels=4,
        graph_radius_scale=4.0,
        graph_mahalanobis_squared=10.0,
    )
    merged = project_gaussian_structure(
        depth,
        intrinsics,
        pose,
        [
            component(1, [-0.08, 0.0, 2.0], covariance),
            component(2, [0.08, 0.0, 2.0], covariance),
        ],
        GMMapStructureConfig(**common),
    )
    separated = project_gaussian_structure(
        depth,
        intrinsics,
        pose,
        [
            component(1, [-0.08, 0.0, 2.0], covariance, boundary=1.0),
            component(2, [0.08, 0.0, 2.0], covariance),
        ],
        GMMapStructureConfig(**common),
    )
    assert merged.statistics["graph_edges"] == 1
    assert separated.statistics["graph_edges"] == 0
    assert separated.statistics["boundary_edge_rejections"] >= 1


def structural(label_map, support_map=None):
    labels = np.asarray(label_map, dtype=np.int32)
    support = (
        (labels > 0).astype(np.float32)
        if support_map is None
        else np.asarray(support_map, dtype=np.float32)
    )
    return StructuralRegionResult(
        label_map=labels,
        component_map=labels.astype(np.uint64),
        support_map=support,
        region_components={
            int(value): (int(value) * 10, int(value) * 10 + 1)
            for value in np.unique(labels)
            if int(value)
        },
        statistics={},
    )


def test_one_fused_instance_can_reference_many_gaussians():
    crop = np.zeros((8, 10), np.int32)
    crop[1:7, 1:9] = 7
    regions = np.zeros_like(crop)
    regions[1:7, 1:5] = 1
    regions[1:7, 5:9] = 2
    result = fuse_cropformer_with_structure(
        crop,
        structural(regions),
        EntityFusionConfig(
            policy="adaptive",
            minimum_entity_pixels=4,
            minimum_intersection_pixels=4,
            adaptive_split_crop_fraction=0.6,
            adaptive_split_combined_coverage=1.0,
        ),
    )
    assert len(result.entities) == 1
    assert result.entities[0].source_cropformer_id == 7
    assert result.entities[0].structural_region_ids == (1, 2)


def test_intersection_splits_crop_and_union_expands_only_pure_region():
    crop = np.zeros((8, 12), np.int32)
    crop[2:6, 2:8] = 3
    regions = np.zeros_like(crop)
    regions[2:6, 1:5] = 1
    regions[2:6, 5:9] = 2
    base = dict(
        minimum_entity_pixels=4,
        minimum_intersection_pixels=4,
        minimum_crop_fraction=0.1,
        minimum_region_purity=0.1,
    )
    intersection = fuse_cropformer_with_structure(
        crop, structural(regions), EntityFusionConfig(policy="intersection", **base)
    )
    assert len(intersection.entities) == 2
    assert {entity.structural_region_ids for entity in intersection.entities} == {(1,), (2,)}

    union = fuse_cropformer_with_structure(
        crop,
        structural(regions),
        EntityFusionConfig(
            policy="union",
            union_minimum_crop_coverage=0.25,
            union_minimum_region_purity=0.7,
            union_maximum_expansion_ratio=1.5,
            **base,
        ),
    )
    assert len(union.entities) == 1
    assert np.count_nonzero(union.entities[0].mask) > np.count_nonzero(crop)


def test_adaptive_split_requires_two_strong_structural_regions():
    crop = np.zeros((10, 12), np.int32)
    crop[1:9, 1:11] = 5
    regions = np.zeros_like(crop)
    regions[1:9, 1:6] = 1
    regions[1:9, 6:11] = 2
    result = fuse_cropformer_with_structure(
        crop,
        structural(regions),
        EntityFusionConfig(
            policy="adaptive",
            minimum_entity_pixels=4,
            minimum_intersection_pixels=4,
            minimum_crop_fraction=0.05,
            minimum_region_purity=0.1,
            adaptive_split_crop_fraction=0.3,
            adaptive_split_region_purity=0.8,
            adaptive_split_combined_coverage=0.9,
        ),
    )
    assert len(result.entities) == 2
    assert result.statistics["adaptive_split_crops"] == 1


def test_adaptive_uses_structure_only_in_crop_boundary_band():
    crop = np.zeros((14, 14), np.int32)
    crop[2:12, 2:12] = 6
    regions = np.zeros_like(crop)
    # The structural support deliberately trims the left boundary and extends
    # one pixel beyond the right boundary; the crop interior must survive.
    regions[2:12, 4:13] = 1
    result = fuse_cropformer_with_structure(
        crop,
        structural(regions),
        EntityFusionConfig(
            policy="adaptive",
            minimum_entity_pixels=4,
            minimum_intersection_pixels=4,
            minimum_crop_fraction=0.1,
            minimum_region_purity=0.1,
            adaptive_split_crop_fraction=0.95,
            adaptive_boundary_band_pixels=2,
            union_maximum_expansion_ratio=1.5,
        ),
    )
    mask = result.entities[0].mask
    assert mask[7, 7], "unsupported crop interior was removed"
    assert not mask[7, 2], "unsupported crop boundary was retained"
    assert mask[7, 12], "compatible structural support did not expand boundary"
    assert result.statistics["boundary_refined_crops"] == 1


def test_confidence_gated_preserves_interior_and_limits_high_support_expansion():
    crop = np.zeros((14, 16), np.int32)
    crop[2:12, 3:13] = 1
    regions = np.zeros_like(crop)
    regions[2:12, 5:15] = 4
    support = np.zeros_like(crop, dtype=np.float32)
    support[regions == 4] = 1.0
    result = fuse_cropformer_with_structure(
        crop,
        structural(regions, support),
        EntityFusionConfig(
            policy="confidence_gated",
            minimum_entity_pixels=4,
            minimum_intersection_pixels=4,
            minimum_crop_fraction=0.1,
            minimum_region_purity=0.1,
            confidence_minimum_joint=0.2,
            confidence_split_joint=0.99,
            confidence_boundary_band_pixels=2,
            confidence_maximum_expansion_ratio=1.2,
        ),
    )
    mask = result.entities[0].mask
    assert mask[7, 8], "CropFormer interior must remain immutable"
    assert not mask[7, 3], "unsupported boundary should be trimmed"
    assert mask[7, 13], "high-confidence adjacent support should expand"
    assert not mask[7, 15], "expansion must stay inside the boundary band"
    assert np.count_nonzero(mask) <= 1.2 * np.count_nonzero(crop)


def test_confidence_gated_falls_back_when_gaussian_support_is_weak():
    crop = np.zeros((10, 12), np.int32)
    crop[2:8, 2:10] = 2
    regions = np.zeros_like(crop)
    regions[2:8, 1:11] = 1
    support = np.zeros_like(crop, dtype=np.float32)
    support[2:8, 1] = 1.0
    support[2:8, 10] = 1.0
    result = fuse_cropformer_with_structure(
        crop,
        structural(regions, support),
        EntityFusionConfig(
            policy="confidence_gated",
            minimum_entity_pixels=4,
            minimum_intersection_pixels=4,
            minimum_crop_fraction=0.1,
            minimum_region_purity=0.1,
        ),
    )
    np.testing.assert_array_equal(result.label_map > 0, crop > 0)
    assert result.statistics["confidence_fallback_crops"] == 1


def test_confidence_gated_delays_then_permits_two_supported_region_split():
    crop = np.zeros((10, 12), np.int32)
    crop[1:9, 1:11] = 5
    regions = np.zeros_like(crop)
    regions[1:9, 1:6] = 1
    regions[1:9, 6:11] = 2
    result = fuse_cropformer_with_structure(
        crop,
        structural(regions),
        EntityFusionConfig(
            policy="confidence_gated",
            minimum_entity_pixels=4,
            minimum_intersection_pixels=4,
            minimum_crop_fraction=0.1,
            minimum_region_purity=0.1,
            confidence_minimum_joint=0.4,
            confidence_split_joint=0.7,
            confidence_split_combined_coverage=0.9,
        ),
    )
    assert len(result.entities) == 2
    assert result.statistics["confidence_split_crops"] == 1
