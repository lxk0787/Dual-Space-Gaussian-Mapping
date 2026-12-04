import numpy as np
import pytest

from gmmapro.segmentation import (
    PriorRefinementConfig,
    refine_masks_with_prior_projection,
)


def _config(minimum=2):
    return PriorRefinementConfig(
        minimum_prior_coverage=0.8,
        maximum_prior_to_current_area_ratio=1.2,
        minimum_part_pixels=minimum,
    )


def test_undersegmented_current_entity_is_partitioned_without_copying_identity():
    current = np.zeros((4, 8), bool)
    current[1:3, 1:7] = True
    prior = np.zeros_like(current, np.uint32)
    prior[1:3, 1:3] = 17
    prior[1:3, 5:7] = 29

    result = refine_masks_with_prior_projection([current], prior, _config())

    assert len(result.entities) == 3
    assert [entity.prior_instance_id for entity in result.entities] == [17, 29, None]
    assert result.statistics["split_entities"] == 1
    assert result.statistics["admitted_prior_parts"] == 2
    assert sum(np.count_nonzero(entity.mask) for entity in result.entities) == 12
    assert not np.any(
        result.entities[0].mask
        & result.entities[1].mask
        | result.entities[0].mask
        & result.entities[2].mask
        | result.entities[1].mask
        & result.entities[2].mask
    )


def test_low_prior_coverage_is_ignored():
    current = np.zeros((5, 5), bool)
    current[1:4, 1:4] = True
    prior = np.zeros_like(current, np.uint32)
    prior[:, 0:2] = 3

    result = refine_masks_with_prior_projection([current], prior, _config())

    assert len(result.entities) == 1
    assert result.entities[0].operation == "unchanged"
    assert result.entities[0].prior_instance_id is None
    np.testing.assert_array_equal(result.entities[0].mask, current)


def test_tiny_residual_is_not_dropped_and_single_part_is_a_noop():
    current = np.zeros((3, 5), bool)
    current[1, :] = True
    prior = np.zeros_like(current, np.uint32)
    prior[1, 0:4] = 8

    result = refine_masks_with_prior_projection([current], prior, _config(2))

    assert len(result.entities) == 1
    assert result.entities[0].prior_instance_id is None
    np.testing.assert_array_equal(result.entities[0].mask, current)
    assert result.statistics["output_pixels"] == 5


def test_overlapping_current_entities_are_exclusive_and_deterministic():
    large = np.zeros((4, 6), bool)
    large[:, 1:6] = True
    small = np.zeros_like(large)
    small[1:3, 0:3] = True
    prior = np.zeros_like(large, np.uint32)
    prior[1:3, 0:2] = 4

    first = refine_masks_with_prior_projection([large, small], prior, _config())
    second = refine_masks_with_prior_projection([large, small], prior, _config())

    assert [entity.source_index for entity in first.entities] == [1, 1, 0]
    for left, right in zip(first.entities, second.entities):
        assert left.prior_instance_id == right.prior_instance_id
        np.testing.assert_array_equal(left.mask, right.mask)
    stacked = np.stack([entity.mask for entity in first.entities])
    assert np.max(np.sum(stacked, axis=0)) == 1


def test_invalid_configuration_and_shape_are_rejected():
    with pytest.raises(ValueError):
        PriorRefinementConfig(minimum_prior_coverage=1.1)
    with pytest.raises(ValueError):
        refine_masks_with_prior_projection(
            [np.zeros((2, 3), bool)], np.zeros((3, 2), np.uint32), _config()
        )


def test_two_prior_gate_rejects_single_prior_plus_residual_split():
    current = np.zeros((4, 8), bool)
    current[1:3, 1:7] = True
    prior = np.zeros_like(current, np.uint32)
    prior[1:3, 1:3] = 17
    config = PriorRefinementConfig(
        minimum_prior_coverage=.8,
        maximum_prior_to_current_area_ratio=1.2,
        minimum_part_pixels=2,
        minimum_distinct_prior_parts=2,
    )

    result = refine_masks_with_prior_projection([current], prior, config)

    assert len(result.entities) == 1
    assert result.entities[0].operation == "unchanged"
    assert result.statistics["rejected_insufficient_prior_parts"] == 1
