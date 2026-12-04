from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
import torch

from gmmapro.outdoor.proposals import OutdoorProposalFrame
from gmmapro.outdoor.region_ownership import assign_exclusive_region_support


def test_nested_support_becomes_inner_object_and_outer_ring_without_mutation():
    outer = np.ones((7, 7), bool)
    inner = np.zeros((7, 7), bool)
    inner[2:5, 2:5] = True
    masks = np.stack((outer, inner))
    before = masks.copy()

    result = assign_exclusive_region_support(masks, [10, 3])

    np.testing.assert_array_equal(masks, before)
    np.testing.assert_array_equal(result.owned_masks[1], inner)
    np.testing.assert_array_equal(result.owned_masks[0], outer & ~inner)
    assert not np.any(result.owned_masks[0] & result.owned_masks[1])
    assert result.stats() == {
        "selected_mask_count": 2,
        "retained_mask_count": 2,
        "original_pixels": 58,
        "owned_pixels": 49,
        "overlap_pixels_removed": 9,
        "dropped_empty_masks": 0,
    }


def test_disjoint_one_pixel_thin_support_survives():
    masks = np.zeros((2, 5, 8), bool)
    masks[0, 2, :] = True
    masks[1, 0, 0] = True
    result = assign_exclusive_region_support(masks, [7, 2])
    np.testing.assert_array_equal(result.owned_masks, masks)
    assert result.retained_indices.tolist() == [0, 1]


def test_permutation_invariant_when_outputs_are_keyed_by_source_id():
    masks = np.zeros((3, 5, 5), bool)
    masks[0, :4, :4] = True
    masks[1, 1:, 1:] = True
    masks[2, 2, 2] = True
    ids = np.asarray([20, 8, 11])
    first = assign_exclusive_region_support(masks, ids)
    permutation = np.asarray([2, 0, 1])
    second = assign_exclusive_region_support(masks[permutation], ids[permutation])
    first_by_id = {int(key): value for key, value in zip(ids, first.owned_masks)}
    second_by_id = {
        int(key): value for key, value in zip(ids[permutation], second.owned_masks)
    }
    assert first_by_id.keys() == second_by_id.keys()
    for key in first_by_id:
        np.testing.assert_array_equal(first_by_id[key], second_by_id[key])


def test_duplicate_masks_have_one_deterministic_owner_and_one_empty():
    mask = np.zeros((4, 6), bool)
    mask[1:3, 2:5] = True
    result = assign_exclusive_region_support(np.stack((mask, mask)), [9, 4])
    assert not result.owned_masks[0].any()
    np.testing.assert_array_equal(result.owned_masks[1], mask)
    assert result.retained_indices.tolist() == [1]
    assert result.dropped_empty_count == 1


def test_empty_masks_are_not_given_fallback_support():
    masks = np.zeros((2, 3, 4), bool)
    masks[1, 0, 0] = True
    result = assign_exclusive_region_support(masks, [0, 1])
    assert result.retained_indices.tolist() == [1]
    assert result.owned_pixel_counts.tolist() == [0, 1]
    assert result.dropped_empty_count == 1


@pytest.mark.parametrize(
    "masks, source_ids, message",
    [
        (np.zeros((2, 3), bool), [0, 1], "N x H x W"),
        (np.zeros((2, 3, 4), np.uint8), [0, 1], "boolean"),
        (np.zeros((2, 3, 4), bool), [0], "aligned"),
        (np.zeros((2, 3, 4), bool), [0.0, 1.0], "integers"),
        (np.zeros((2, 3, 4), bool), [1, 1], "unique"),
        (np.zeros((2, 3, 4), bool), [-1, 2], "non-negative"),
    ],
)
def test_ownership_input_validation(masks, source_ids, message):
    with pytest.raises(ValueError, match=message):
        assign_exclusive_region_support(masks, source_ids)


def _bare_provider(policy):
    from gmmapro.outdoor.segmentation import ProposalCLIPSemanticProvider

    provider = object.__new__(ProposalCLIPSemanticProvider)
    provider.region_pooling_policy = policy
    provider.last_region_pooling_stats = provider._empty_region_pooling_stats()
    return provider


def _predicting_provider(policy, encoder):
    provider = _bare_provider(policy)
    provider._region_pooling_processed_frames = 0
    provider._region_pooling_original_pixels = 0
    provider._region_pooling_owned_pixels = 0
    provider._region_pooling_dropped_empty_masks = 0
    provider.last_region_features = ()
    provider.last_region_class_evidence = ()
    provider.last_local_class_evidence = None
    provider.proposal_cache = Path("/unused")
    provider.maximum_regions = 48
    provider.local_encoder = None
    provider.joint_encoder = encoder
    provider.dense_region_encoder = None
    provider.persist_region_features = True
    provider.retain_region_class_scores = True
    provider.minimum_confidence = 0.1
    provider.output_label_ids = np.asarray([10, 40], np.uint16)
    provider.text = torch.eye(2)
    provider.torch = torch
    return provider


class _JointEncoder:
    def __init__(self, features, retained):
        self.features = torch.as_tensor(features, dtype=torch.float32)
        self.retained = np.asarray(retained, np.int64)
        self.masks = None

    def encode_joint(self, rgb, masks):
        self.masks = np.asarray(masks).copy()
        shape = rgb.shape[:2]
        scalar = (
            np.zeros(shape, np.int64),
            np.full(shape, 0.5, np.float32),
            np.ones(shape, np.float32),
        )
        return scalar, self.features, self.retained


def test_support_box_is_computed_from_owned_mask_for_crop_encoder():
    provider = _bare_provider("exclusive_support")
    provider.crop_box_policy = "metadata"
    provider.mask_background_value = 0.0
    provider.preprocess = lambda image: np.asarray(image)
    rgb = np.zeros((8, 10, 3), np.uint8)
    owned = np.zeros((8, 10), bool)
    owned[5:7, 6:9] = True
    rgb[owned] = 255
    box = provider._mask_support_box(owned)
    tensor = provider._region_tensor(rgb, owned, box)
    assert tensor.shape == (2, 3, 3)
    assert np.all(tensor == 255)


def test_default_full_mask_policy_preserves_overlap_and_legacy_painting(monkeypatch):
    import gmmapro.outdoor.segmentation as segmentation

    masks = np.zeros((3, 4, 4), bool)
    masks[0] = True
    masks[1, 1:3, 1:3] = True
    masks[2, 1:3, 1:3] = True
    proposals = OutdoorProposalFrame(
        masks,
        np.asarray([0.9, 0.8, 1.0], np.float32),
        np.tile([0, 0, 4, 4], (3, 1)).astype(np.float32),
        np.full(3, -1, np.int16),
        "unit-test",
    )
    monkeypatch.setattr(segmentation, "load_proposal_frame", lambda *a, **k: proposals)
    encoder = _JointEncoder([[1, 0], [0, 1], [1, 0]], [0, 1, 2])
    provider = _predicting_provider("full_mask", encoder)
    frame = SimpleNamespace(
        frame_id=0,
        rgb=np.zeros((4, 4, 3), np.uint8),
        depth_m=np.ones((4, 4), np.float32),
    )
    prediction = provider.predict(frame)
    order = np.asarray([2, 0, 1])
    np.testing.assert_array_equal(encoder.masks, masks[order])
    assert np.all(prediction.labels[1:3, 1:3] == 10)
    outside = np.ones((4, 4), bool)
    outside[1:3, 1:3] = False
    assert np.all(prediction.labels[outside] == 40)
    assert provider.last_region_pooling_stats["overlap_pixels_removed"] == 0


def test_exclusive_support_retention_preserves_original_ids_and_routing(monkeypatch):
    import gmmapro.outdoor.segmentation as segmentation

    masks = np.zeros((3, 4, 4), bool)
    masks[0] = True
    masks[1, 1:3, 1:3] = True
    masks[2, 1:3, 1:3] = True
    scores = np.asarray([0.9, 0.8, 1.0], np.float32)
    proposals = OutdoorProposalFrame(
        masks,
        scores,
        np.tile([0, 0, 4, 4], (3, 1)).astype(np.float32),
        np.full(3, -1, np.int16),
        "unit-test",
    )
    monkeypatch.setattr(segmentation, "load_proposal_frame", lambda *a, **k: proposals)
    # Ownership drops source proposal 2. The encoder then retains only row 1,
    # which must map back to original proposal 1 (entity_id 2), not local row 1.
    encoder = _JointEncoder([[0, 1]], [1])
    provider = _predicting_provider("exclusive_support", encoder)
    frame = SimpleNamespace(
        frame_id=0,
        rgb=np.zeros((4, 4, 3), np.uint8),
        depth_m=np.ones((4, 4), np.float32),
    )
    prediction = provider.predict(frame)

    ring = masks[0] & ~masks[1]
    np.testing.assert_array_equal(encoder.masks[0], ring)
    np.testing.assert_array_equal(encoder.masks[1], masks[1])
    assert [item.entity_id for item in provider.last_region_features] == [2]
    assert [item.entity_id for item in provider.last_region_class_evidence] == [2]
    np.testing.assert_array_equal(provider.last_region_class_evidence[0].mask, masks[1])
    assert np.all(prediction.labels[masks[1]] == 40)
    assert not np.any(prediction.labels[ring])
    # The independent scalar/local quality head remains based on original masks.
    assert np.allclose(provider.last_local_class_evidence.proposal_quality[masks[1]], 1.0)
    assert np.allclose(provider.last_local_class_evidence.proposal_quality[ring], 0.9)
    assert provider.ownership_statistics() == {
        "policy": "exclusive_support",
        "processed_frames": 1,
        "original_pixels": 24,
        "owned_pixels": 16,
        "overlap_pixels_removed": 8,
        "dropped_empty_masks": 1,
    }
