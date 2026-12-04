import numpy as np


def test_empty_mask_pack_preserves_image_shape_and_nonempty_bytes():
    from gmmapro.outdoor.mask_refinement import pack_binary_masks, unpack_binary_masks
    empty=np.zeros((0,480,640),bool)
    packed,shape=pack_binary_masks(empty)
    assert packed.shape==(0,38400)
    assert unpack_binary_masks(packed,shape).shape==empty.shape
    data=np.random.default_rng(0).integers(0,2,(3,7,9),dtype=np.uint8).astype(bool)
    packed,shape=pack_binary_masks(data)
    assert np.array_equal(packed,np.packbits(data.reshape(3,-1),axis=1))
    assert np.array_equal(unpack_binary_masks(packed,shape),data)
import pytest

from gmmapro.outdoor.mask_refinement import (
    MaskRefinementConfig,
    pack_binary_masks,
    refine_with_class_agnostic_masks,
    unpack_binary_masks,
)


def test_pack_masks_round_trip_non_byte_aligned():
    masks = np.zeros((2, 3, 5), bool)
    masks[0, 1, 2] = True
    masks[1, :, 4] = True
    packed, shape = pack_binary_masks(masks)
    assert packed.shape == (2, 2)
    assert np.array_equal(unpack_binary_masks(packed, shape), masks)


def test_stable_mask_interior_recovers_low_confidence_rank2_pixel():
    labels = np.ones((5, 5), np.uint16)
    confidence = np.full((5, 5), 0.95, np.float32)
    labels[2, 2] = 2
    confidence[2, 2] = 0.40
    topk_labels = np.stack((labels, np.ones_like(labels)), axis=2)
    topk_confidence = np.stack(
        (confidence, np.full_like(confidence, 0.01)), axis=2
    )
    topk_confidence[2, 2, 1] = 0.38
    refined, refined_confidence, stats = refine_with_class_agnostic_masks(
        labels,
        confidence,
        np.ones((1, 5, 5), bool),
        np.asarray([0.99]),
        np.asarray([0.99]),
        MaskRefinementConfig(
            minimum_area=4,
            minimum_support_pixels=4,
            maximum_area_fraction=1.0,
            erosion_pixels=0,
            top2_scale=0.1,
            minimum_mask_purity=0.85,
        ),
        topk_labels=topk_labels,
        topk_confidence=topk_confidence,
    )
    assert refined[2, 2] == 1
    assert 0 < refined_confidence[2, 2] < topk_confidence[2, 2, 1]
    assert stats["changed_pixels"] == 1


def test_mask_refinement_never_overwrites_high_confidence_contradiction():
    labels = np.ones((4, 4), np.uint16)
    confidence = np.full((4, 4), 0.95, np.float32)
    labels[1, 1] = 2
    topk_labels = np.stack((labels, np.ones_like(labels)), axis=2)
    topk_confidence = np.stack(
        (confidence, np.full_like(confidence, 0.90)), axis=2
    )
    refined, _, stats = refine_with_class_agnostic_masks(
        labels,
        confidence,
        np.ones((1, 4, 4), bool),
        np.asarray([0.99]),
        np.asarray([0.99]),
        MaskRefinementConfig(
            minimum_area=4,
            minimum_support_pixels=4,
            maximum_area_fraction=1.0,
            erosion_pixels=0,
            top2_scale=0.01,
            minimum_mask_purity=0.85,
        ),
        topk_labels=topk_labels,
        topk_confidence=topk_confidence,
    )
    assert refined[1, 1] == 2
    assert stats["changed_pixels"] == 0


def test_invalid_geometry_and_boundary_are_preserved():
    labels = np.ones((7, 7), np.uint16)
    confidence = np.full((7, 7), 0.95, np.float32)
    labels[0, 0] = 2
    labels[3, 3] = 2
    confidence[0, 0] = confidence[3, 3] = 0.2
    topk_labels = np.stack((labels, np.ones_like(labels)), axis=2)
    topk_confidence = np.stack(
        (confidence, np.full_like(confidence, 0.19)), axis=2
    )
    valid = np.ones_like(labels, bool)
    valid[3, 3] = False
    refined, _, _ = refine_with_class_agnostic_masks(
        labels,
        confidence,
        np.ones((1, 7, 7), bool),
        np.asarray([0.99]),
        np.asarray([0.99]),
        MaskRefinementConfig(
            minimum_area=4,
            minimum_support_pixels=4,
            maximum_area_fraction=1.0,
            erosion_pixels=1,
            top2_scale=0.01,
            minimum_mask_purity=0.85,
        ),
        valid_geometry=valid,
        topk_labels=topk_labels,
        topk_confidence=topk_confidence,
    )
    assert refined[0, 0] == 2  # eroded boundary
    assert refined[3, 3] == 2  # invalid depth support


def test_invalid_mask_refinement_config_is_rejected():
    with pytest.raises(ValueError, match="probabilities"):
        MaskRefinementConfig(minimum_mask_purity=1.1)
