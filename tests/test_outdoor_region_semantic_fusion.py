import numpy as np
import pytest

from gmmapro.outdoor.region_semantic_fusion import (
    RegionSemanticFusionConfig,
    fuse_radseg_ovo_regions,
)


def _example():
    labels = np.ones((4, 4), np.uint16)
    labels[1, 1] = 2
    confidence = np.full((4, 4), 0.4, np.float32)
    topk_labels = np.stack((labels, np.ones_like(labels)), axis=2)
    topk_confidence = np.stack(
        (np.full_like(confidence, 0.8), np.full_like(confidence, 0.2)), axis=2
    )
    masks = np.ones((1, 4, 4), bool)
    scores = np.asarray([[0.9, 0.1]], np.float32)
    return labels, confidence, topk_labels, topk_confidence, masks, scores


def test_product_of_experts_repairs_low_confidence_region_pixel():
    labels, confidence, topk_labels, topk_confidence, masks, scores = _example()
    fused, fused_confidence, stats = fuse_radseg_ovo_regions(
        labels,
        confidence,
        topk_labels,
        topk_confidence,
        masks,
        np.asarray([0.99]),
        np.asarray([0.99]),
        scores,
        RegionSemanticFusionConfig(
            minimum_area=4,
            minimum_support_pixels=4,
            minimum_region_rank=0.01,
        ),
    )
    assert fused[1, 1] == 1
    assert 0.0 < fused_confidence[1, 1] < 1.0
    assert stats["changed_pixels"] == 1


def test_high_confidence_native_label_is_protected():
    labels, confidence, topk_labels, topk_confidence, masks, scores = _example()
    confidence[1, 1] = 0.95
    fused, _, stats = fuse_radseg_ovo_regions(
        labels,
        confidence,
        topk_labels,
        topk_confidence,
        masks,
        np.asarray([0.99]),
        np.asarray([0.99]),
        scores,
        RegionSemanticFusionConfig(
            minimum_area=4,
            minimum_support_pixels=4,
            minimum_region_rank=0.01,
        ),
    )
    assert fused[1, 1] == 2
    assert stats["changed_pixels"] == 0


def test_ovo_cannot_introduce_class_without_radseg_region_evidence():
    labels, confidence, topk_labels, topk_confidence, masks, _ = _example()
    scores = np.asarray([[0.01, 0.01, 0.99]], np.float32)
    fused, _, _ = fuse_radseg_ovo_regions(
        labels,
        confidence,
        topk_labels,
        topk_confidence,
        masks,
        np.asarray([0.99]),
        np.asarray([0.99]),
        scores,
        RegionSemanticFusionConfig(
            minimum_area=4,
            minimum_support_pixels=4,
            minimum_region_rank=0.0,
        ),
    )
    assert not np.any(fused == 3)


def test_region_overlap_tie_is_deterministic_and_first_wins():
    labels, confidence, topk_labels, topk_confidence, masks, scores = _example()
    masks = np.repeat(masks, 2, axis=0)
    scores = np.repeat(scores, 2, axis=0)
    first = fuse_radseg_ovo_regions(
        labels,
        confidence,
        topk_labels,
        topk_confidence,
        masks,
        np.asarray([0.99, 0.99]),
        np.asarray([0.99, 0.99]),
        scores,
        RegionSemanticFusionConfig(
            minimum_area=4,
            minimum_support_pixels=4,
            minimum_region_rank=0.01,
        ),
    )
    second = fuse_radseg_ovo_regions(
        labels,
        confidence,
        topk_labels,
        topk_confidence,
        masks,
        np.asarray([0.99, 0.99]),
        np.asarray([0.99, 0.99]),
        scores,
        RegionSemanticFusionConfig(
            minimum_area=4,
            minimum_support_pixels=4,
            minimum_region_rank=0.01,
        ),
    )
    assert np.array_equal(first[0], second[0])
    assert np.array_equal(first[1], second[1])
    assert first[2] == second[2]


def test_invalid_region_config_is_rejected():
    with pytest.raises(ValueError, match="probabilities"):
        RegionSemanticFusionConfig(maximum_override_confidence=1.1)
