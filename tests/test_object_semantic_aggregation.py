import numpy as np
import pytest
import torch

from gmmapro.semantics import (
    aggregate_object_features,
    confidence_gated_prompt_match,
)


def test_visibility_policy_matches_released_weighted_sum():
    features = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    visibility = torch.tensor([1.0, 3.0])
    expected = torch.sum(
        features * (visibility / (visibility.sum() + 1.0e-6))[:, None], dim=0
    )
    torch.testing.assert_close(
        aggregate_object_features(features, visibility, "visibility"), expected
    )


def test_consensus_medoid_attenuates_large_outlier_deterministically():
    features = torch.tensor([
        [1.0, 0.0], [0.98, 0.02], [0.96, -0.01], [-1.0, 0.0]
    ])
    visibility = torch.tensor([4.0, 4.0, 4.0, 16.0])
    first = aggregate_object_features(
        features, visibility, "consensus_medoid"
    )
    second = aggregate_object_features(
        features.numpy(), visibility.numpy(), "consensus_medoid"
    )
    torch.testing.assert_close(first, second)
    assert float(first[0]) > 0.9


def test_semantic_aggregation_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="unknown semantic"):
        aggregate_object_features(np.ones((2, 2)), np.ones(2), "oracle")
    with pytest.raises(ValueError, match="non-empty rows"):
        aggregate_object_features(np.ones((2, 2)), np.ones(3))


def test_context_prompt_requires_better_score_and_margin():
    feature = torch.tensor([1.0, 0.0])
    canonical = torch.tensor([[0.0, 1.0]])
    # Context is both closer to the feature and farther from its runner-up.
    match, used = confidence_gated_prompt_match(
        feature,
        torch.tensor([[0.8, 0.2], [0.7, 0.3]]), canonical,
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]), canonical,
    )
    assert used and match == 0
    # A higher winner without better separation must retain the bare result.
    match, used = confidence_gated_prompt_match(
        feature,
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]), canonical,
        torch.tensor([[1.0, 0.0], [0.99, 0.01]]), canonical,
    )
    assert not used and match == 0
