from pathlib import Path

import numpy as np

from gmmapro.evaluation.gmm_compression import (
    GaussianModel,
    MODEL_HEADER,
    MODEL_RECORD_DTYPE,
    allocate_component_budget,
    allocations_for_budgets,
    decode_model,
    fit_per_instance_hierarchies,
    fragmentation_merge_diagnostics,
    load_model,
    model_for_budget,
    representation_fidelity,
    save_model,
)


def _manual_model(rows, support_sigma=3.0):
    records = np.empty(len(rows), dtype=MODEL_RECORD_DTYPE)
    for index, (label, weight, mean) in enumerate(rows):
        records[index]["label"] = label
        records[index]["count"] = 1
        records[index]["weight"] = weight
        records[index]["mean"] = np.asarray(mean, np.float32)
        records[index]["covariance_upper"] = np.asarray(
            [1.0, 0.0, 0.0, 1.0, 0.0, 1.0], np.float32
        )
    return GaussianModel(
        records=records,
        requested_budget=len(records),
        source_instance_count=len({int(row[0]) for row in rows}),
        covariance_floor_m=0.01,
        support_sigma=float(support_sigma),
    )


def _componentwise_occupancy_reference(model, points):
    output = []
    support_squared = float(model.support_sigma) ** 2
    for point in np.asarray(points, np.float64):
        best = (-np.inf, 0)
        for record in model.records:
            delta = point - np.asarray(record["mean"], np.float64)
            score = np.log(max(float(record["weight"]), 1.0e-30)) - (
                0.5 * float(delta @ delta)
            )
            if float(delta @ delta) <= support_squared:
                best = max(best, (score, -int(record["label"])))
        output.append(0 if not np.isfinite(best[0]) else -best[1])
    return np.asarray(output, np.uint32)


def test_max_occupancy_support_does_not_reward_duplicate_components():
    single = _manual_model([
        (1, 0.4, (0.0, 0.0, 0.0)),
        (2, 0.6, (0.0, 0.0, 0.0)),
    ])
    model = _manual_model([
        (1, 0.4, (0.0, 0.0, 0.0)),
        (1, 0.4, (0.0, 0.0, 0.0)),
        (2, 0.6, (0.0, 0.0, 0.0)),
    ])
    point = np.zeros((1, 3), np.float32)
    legacy, _ = decode_model(
        model, point, candidate_components=3, score_mode="occupancy_support"
    )
    corrected, _ = decode_model(
        model, point, candidate_components=3,
        score_mode="max_occupancy_support",
    )
    corrected_single, _ = decode_model(
        single, point, candidate_components=2,
        score_mode="max_occupancy_support",
    )
    # Legacy log-sum-exp turns two 0.4 confidences into 0.8.  The componentwise
    # decision must instead select the single stronger 0.6 responsibility.
    assert legacy.tolist() == [1]
    assert corrected.tolist() == [2]
    np.testing.assert_array_equal(corrected, corrected_single)


def test_max_occupancy_support_preserves_frozen_support_cutoff():
    model = _manual_model([(7, 1.0, (0.0, 0.0, 0.0))], support_sigma=3.0)
    decoded, _ = decode_model(
        model,
        np.asarray([[2.99, 0.0, 0.0], [3.01, 0.0, 0.0]], np.float32),
        candidate_components=1,
        score_mode="max_occupancy_support",
    )
    assert decoded.tolist() == [7, 0]


def test_max_occupancy_support_matches_cpu_reference_deterministically():
    model = _manual_model([
        (1, 0.4, (0.0, 0.0, 0.0)),
        (1, 0.4, (0.0, 0.0, 0.0)),
        (2, 0.6, (0.0, 0.0, 0.0)),
        (3, 0.9, (4.0, 0.0, 0.0)),
    ])
    points = np.asarray([
        [0.0, 0.0, 0.0], [2.0, 0.0, 0.0],
        [4.0, 0.0, 0.0], [20.0, 0.0, 0.0],
    ], np.float32)
    expected = _componentwise_occupancy_reference(model, points)
    first, first_audit = decode_model(
        model, points, candidate_components=4, chunk_size=2,
        score_mode="max_occupancy_support",
    )
    second, second_audit = decode_model(
        model, points, candidate_components=4, chunk_size=3,
        score_mode="max_occupancy_support",
    )
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, expected)
    assert first_audit["score_mode"] == "max_occupancy_support"
    assert second_audit["score_mode"] == "max_occupancy_support"


def synthetic_surface():
    grid = np.linspace(-0.12, 0.12, 12)
    first = np.asarray([[x, y, 0.0] for x in grid for y in grid], np.float32)
    second = first + np.asarray([0.45, 0.0, 0.0], np.float32)
    background = np.asarray([[2.0, 2.0, 2.0], [-2.0, -2.0, -2.0]], np.float32)
    points = np.concatenate([first, second, background])
    labels = np.concatenate(
        [
            np.full(len(first), 11, np.uint32),
            np.full(len(second), 22, np.uint32),
            np.zeros(len(background), np.uint32),
        ]
    )
    return points, labels


def test_budget_allocation_is_exact_deterministic_and_protects_small_instances():
    counts = {1: 10000, 2: 100, 3: 25}
    first = allocate_component_budget(counts, 20, minimum_points_per_component=5)
    second = allocate_component_budget(counts, 20, minimum_points_per_component=5)
    assert first == second
    assert sum(first.values()) == 20
    assert all(value >= 1 for value in first.values())
    assert first[3] >= 1


def test_per_instance_fit_decode_and_serialization_are_deterministic(tmp_path):
    points, labels = synthetic_surface()
    allocations = allocations_for_budgets(
        labels, [4, 8], minimum_points_per_component=8
    )
    hierarchies = fit_per_instance_hierarchies(
        points,
        labels,
        allocations,
        covariance_floor_m=0.01,
        minimum_points_per_component=8,
    )
    assert set(hierarchies) == {11, 22}
    model = model_for_budget(
        hierarchies, allocations[8], 8, covariance_floor_m=0.01, support_sigma=3.0
    )
    assert model.component_count == 8
    assert set(model.records["label"].tolist()) == {11, 22}
    path = tmp_path / "model.gmmoracle"
    accounting = save_model(model, path)
    assert accounting["actual_serialized_bytes"] == (
        MODEL_HEADER.size + 8 * MODEL_RECORD_DTYPE.itemsize
    )
    restored = load_model(path)
    np.testing.assert_array_equal(restored.records, model.records)
    decoded, audit = decode_model(
        restored,
        points,
        candidate_components=8,
        chunk_size=64,
        source_labels_for_audit=labels,
    )
    assert audit["same_instance_candidate_recall"] == 1.0
    np.testing.assert_array_equal(decoded, labels)
    fidelity = representation_fidelity(labels, decoded)
    assert fidelity["all_vertex_id_accuracy"] == 1.0
    repeated = fit_per_instance_hierarchies(
        points,
        labels,
        allocations,
        covariance_floor_m=0.01,
        minimum_points_per_component=8,
    )
    repeated_model = model_for_budget(
        repeated, allocations[8], 8, covariance_floor_m=0.01, support_sigma=3.0
    )
    np.testing.assert_array_equal(repeated_model.records, model.records)


def test_non_power_of_two_component_capacity_is_reachable():
    points = np.column_stack(
        [np.linspace(0.0, 1.0, 40), np.zeros(40), np.zeros(40)]
    ).astype(np.float32)
    labels = np.ones(40, dtype=np.uint32)
    allocations = allocations_for_budgets(
        labels, [5], minimum_points_per_component=8
    )
    hierarchies = fit_per_instance_hierarchies(
        points,
        labels,
        allocations,
        covariance_floor_m=0.01,
        minimum_points_per_component=8,
    )
    assert len(hierarchies[1].cuts[5]) == 5


def test_fragmentation_and_merge_are_separate_from_unlabeled():
    gt = np.asarray([1, 1, 1, 1, 2, 2, 2, 2], np.uint32)
    predicted = np.asarray([10, 10, 11, 0, 10, 20, 20, 0], np.uint32)
    metrics = fragmentation_merge_diagnostics(
        gt,
        predicted,
        minimum_overlap_vertices=1,
        minimum_overlap_fraction=0.0,
    )
    assert metrics["foreground_unlabeled_fraction"] == 0.25
    assert metrics["fragmented_gt_instances"] == 2
    assert metrics["merged_pred_instances"] == 1
    assert metrics["fragmentation_error"] > 0.0
    assert metrics["merge_error"] > 0.0
