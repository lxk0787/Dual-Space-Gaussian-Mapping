import numpy as np
import pytest

from gmmapro.outdoor.semantic_map import GaussianSemanticConfig, GaussianSemanticMap
from gmmapro.outdoor.support_query import query_occupied_ellipsoid_support


class _FakeNativeMap:
    def component_statistics(self):
        return {}


def _component(component_id, mean, covariance, *, is_free=False):
    return {
        "component_id": int(component_id),
        "mean": np.asarray(mean, np.float64),
        "covariance": np.asarray(covariance, np.float64),
        "is_free": bool(is_free),
    }


def _brute_force(points, components, sigma, regularizer, minimum_likelihood):
    points = np.asarray(points, np.float64).reshape(-1, 3)
    best_ids = np.zeros(len(points), np.uint64)
    best_scores = np.zeros(len(points), np.float64)
    second_ids = np.zeros(len(points), np.uint64)
    second_scores = np.zeros(len(points), np.float64)
    occupied = sorted(
        (item for item in components if not item.get("is_free", False)),
        key=lambda item: int(item["component_id"]),
    )
    for row, point in enumerate(points):
        candidates = []
        for item in occupied:
            covariance = np.asarray(item["covariance"], np.float64)
            covariance = 0.5 * (covariance + covariance.T)
            covariance += np.eye(3) * regularizer
            delta = point - np.asarray(item["mean"], np.float64)
            mahalanobis = float(delta @ np.linalg.inv(covariance) @ delta)
            score = float(np.exp(-0.5 * mahalanobis))
            if mahalanobis <= sigma**2 and score >= minimum_likelihood:
                candidates.append((score, int(item["component_id"])))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        if candidates:
            best_scores[row], best_ids[row] = candidates[0]
        if len(candidates) > 1:
            second_scores[row], second_ids[row] = candidates[1]
    return best_ids, best_scores, second_ids, second_scores


def test_support_ellipsoid_matches_brute_force_and_counts_candidates():
    rng = np.random.default_rng(17)
    components = []
    for component_id in range(1, 25):
        rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        scales = rng.uniform(0.04, 1.5, size=3)
        covariance = rotation @ np.diag(scales**2) @ rotation.T
        components.append(
            _component(component_id, rng.uniform(-4.0, 4.0, size=3), covariance)
        )
    points = rng.uniform(-5.0, 5.0, size=(128, 3))
    sigma = 3.0
    regularizer = 1.0e-5
    minimum_likelihood = 1.0e-4

    result = query_occupied_ellipsoid_support(
        points,
        list(reversed(components)),
        support_sigma=sigma,
        covariance_regularizer=regularizer,
        minimum_likelihood=minimum_likelihood,
    )
    expected = _brute_force(
        points, components, sigma, regularizer, minimum_likelihood
    )
    assert np.array_equal(result.component_ids, expected[0])
    assert np.allclose(result.likelihoods, expected[1], rtol=1.0e-12, atol=1.0e-14)
    assert np.array_equal(result.second_component_ids, expected[2])
    assert np.allclose(
        result.second_likelihoods, expected[3], rtol=1.0e-12, atol=1.0e-14
    )
    diagnostics = result.diagnostics
    assert diagnostics.query_points == len(points)
    assert diagnostics.occupied_components == len(components)
    assert diagnostics.exact_tests == diagnostics.aabb_candidates
    assert diagnostics.accepted_candidates >= diagnostics.assigned_points
    assert diagnostics.broad_phase_candidates < len(points) * len(components)


def test_support_ellipsoid_recovers_long_component_outside_mean_knn():
    components = []
    for component_id in range(1, 9):
        components.append(
            _component(
                component_id,
                [4.0, component_id * 0.01, 0.0],
                np.eye(3) * 0.01,
            )
        )
    components.append(
        _component(99, [10.0, 0.0, 0.0], np.diag([16.0, 0.01, 0.01]))
    )
    point = np.asarray([[0.0, 0.0, 0.0]])

    result = query_occupied_ellipsoid_support(
        point,
        components,
        support_sigma=3.0,
        covariance_regularizer=1.0e-5,
        minimum_likelihood=1.0e-4,
    )
    assert result.component_ids.tolist() == [99]
    assert result.likelihoods[0] > 0.0

    mapper = GaussianSemanticMap(
        _FakeNativeMap(),
        GaussianSemanticConfig(
            candidate_components=8,
            semantic_candidate_strategy="support_ellipsoid",
        ),
    )
    ids, scores = mapper._assign(point, components)
    assert ids.tolist() == [99]
    assert scores[0] == pytest.approx(result.likelihoods[0])
    stats = mapper.statistics()
    assert stats["semantic_candidate_ellipsoid_broad_candidates"] > 0
    assert stats["semantic_candidate_ellipsoid_exact_tests"] > 0


def test_support_ellipsoid_uses_fresh_lineage_snapshot_and_excludes_free():
    point = np.asarray([[0.0, 0.0, 0.0]])
    old_snapshot = [_component(7, [0.0, 0.0, 0.0], np.eye(3) * 0.1)]
    old = query_occupied_ellipsoid_support(
        point,
        old_snapshot,
        support_sigma=3.0,
        covariance_regularizer=1.0e-5,
        minimum_likelihood=1.0e-4,
    )
    assert old.component_ids.tolist() == [7]

    # A lineage fuse replaces ID 7 with ID 9.  The batch-local point index
    # cannot retain ID 7, and the closer free component is never considered.
    current_snapshot = [
        _component(1, [0.0, 0.0, 0.0], np.eye(3) * 0.01, is_free=True),
        _component(9, [0.1, 0.0, 0.0], np.eye(3) * 0.1),
    ]
    current = query_occupied_ellipsoid_support(
        point,
        current_snapshot,
        support_sigma=3.0,
        covariance_regularizer=1.0e-5,
        minimum_likelihood=1.0e-4,
    )
    assert current.component_ids.tolist() == [9]
    assert current.diagnostics.input_components == 2
    assert current.diagnostics.occupied_components == 1


def test_support_ellipsoid_ties_are_stable_and_runner_up_is_distinct():
    point = np.asarray([[0.0, 0.0, 0.0]])
    components = [
        _component(5, [0.0, 0.0, 0.0], np.eye(3)),
        _component(3, [0.0, 0.0, 0.0], np.eye(3)),
        _component(8, [0.0, 0.0, 0.0], np.eye(3)),
    ]
    outputs = []
    for snapshot in (components, list(reversed(components))):
        outputs.append(
            query_occupied_ellipsoid_support(
                point,
                snapshot,
                support_sigma=3.0,
                covariance_regularizer=1.0e-5,
                minimum_likelihood=1.0e-4,
            )
        )
    for result in outputs:
        assert result.component_ids.tolist() == [3]
        assert result.second_component_ids.tolist() == [5]
        assert result.component_ids[0] != result.second_component_ids[0]
        assert result.likelihoods[0] == result.second_likelihoods[0]


def test_support_ellipsoid_rejects_duplicate_live_component_ids():
    duplicate_snapshot = [
        _component(4, [0.0, 0.0, 0.0], np.eye(3)),
        _component(4, [1.0, 0.0, 0.0], np.eye(3)),
    ]
    with pytest.raises(ValueError, match="unique positive IDs"):
        query_occupied_ellipsoid_support(
            np.zeros((1, 3)),
            duplicate_snapshot,
            support_sigma=3.0,
            covariance_regularizer=1.0e-5,
            minimum_likelihood=1.0e-4,
        )


def test_support_ellipsoid_fallback_preserves_existing_mean_knn_result_bitwise():
    components = [
        _component(11, [0.0, 0.0, 0.0], np.diag([0.20, 0.10, 0.05])),
        _component(12, [0.3, 0.0, 0.0], np.diag([0.20, 0.10, 0.05])),
        _component(13, [0.0, 0.4, 0.0], np.diag([0.20, 0.10, 0.05])),
        _component(99, [10.0, 0.0, 0.0], np.diag([16.0, 0.01, 0.01])),
    ]
    points = np.asarray(
        [[0.05, 0.02, 0.0], [0.20, 0.05, 0.0], [-1.5, 0.0, 0.0]],
        np.float64,
    )
    mean_mapper = GaussianSemanticMap(
        _FakeNativeMap(),
        GaussianSemanticConfig(
            candidate_components=2,
            semantic_candidate_strategy="mean_knn",
        ),
    )
    fallback_mapper = GaussianSemanticMap(
        _FakeNativeMap(),
        GaussianSemanticConfig(
            candidate_components=2,
            semantic_candidate_strategy="support_ellipsoid_fallback",
        ),
    )
    mean_result = mean_mapper._assign(points, components, return_second=True)
    fallback_result = fallback_mapper._assign(points, components, return_second=True)
    for mean_array, fallback_array in zip(mean_result, fallback_result):
        assert mean_array.dtype == fallback_array.dtype
        assert mean_array[:2].tobytes() == fallback_array[:2].tobytes()
    assert mean_result[0][2] == 0
    assert fallback_result[0][2] == 99
    assert (
        fallback_mapper.statistics()["semantic_candidate_ellipsoid_fallback_queries"]
        == 1
    )


def test_support_ellipsoid_fallback_only_fills_mean_knn_hole():
    components = []
    for component_id in range(1, 9):
        components.append(
            _component(
                component_id,
                [4.0, component_id * 0.01, 0.0],
                np.eye(3) * 0.01,
            )
        )
    components.append(
        _component(99, [10.0, 0.0, 0.0], np.diag([16.0, 0.01, 0.01]))
    )
    point = np.asarray([[0.0, 0.0, 0.0]])
    mapper = GaussianSemanticMap(
        _FakeNativeMap(),
        GaussianSemanticConfig(
            candidate_components=8,
            semantic_candidate_strategy="support_ellipsoid_fallback",
        ),
    )
    ids, scores, second = mapper._assign(point, components, return_second=True)
    assert ids.tolist() == [99]
    assert scores[0] > 0.0
    assert second[0] == 0.0
    stats = mapper.statistics()
    assert stats["semantic_candidate_ellipsoid_fallback_queries"] == 1
    assert stats["semantic_candidate_ellipsoid_fallback_recovered"] == 1
    assert stats["semantic_candidate_ellipsoid_fallback_broad_candidates"] > 0
    assert stats["semantic_candidate_ellipsoid_fallback_exact_tests"] > 0


def test_support_ellipsoid_fallback_never_assigns_free_component():
    mapper = GaussianSemanticMap(
        _FakeNativeMap(),
        GaussianSemanticConfig(
            semantic_candidate_strategy="support_ellipsoid_fallback",
        ),
    )
    ids, scores, second = mapper._assign(
        np.asarray([[0.0, 0.0, 0.0]]),
        [_component(1, [0.0, 0.0, 0.0], np.eye(3), is_free=True)],
        return_second=True,
    )
    assert ids.tolist() == [0]
    assert scores.tolist() == [0.0]
    assert second.tolist() == [0.0]


def test_support_ellipsoid_fallback_rejects_sparse_multi_assignment():
    with pytest.raises(ValueError, match="require one semantic assignment"):
        GaussianSemanticConfig(
            semantic_candidate_strategy="support_ellipsoid_fallback",
            semantic_assignment_components=2,
        )
