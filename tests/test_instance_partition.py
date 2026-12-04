import numpy as np

from gmmapro.evaluation.instance_partition import instance_partition_diagnostics


def test_multiple_disconnected_supports_with_one_id_are_one_instance():
    gt = np.zeros(20, np.uint32)
    gt[:16] = 1
    predicted = np.zeros_like(gt)
    # Two disconnected spatial supports, but one object ID (as with multiple
    # Gaussians in the same object table entry).
    predicted[:8] = 7
    predicted[8:16] = 7
    result = instance_partition_diagnostics(gt, predicted, minimum_region_vertices=1)
    assert result["num_predicted_instances"] == 1
    assert result["metrics"]["one_to_one_precision75"] == 1.0
    assert result["metrics"]["one_to_one_recall75"] == 1.0


def test_two_instance_ids_for_one_object_are_fragmentation_not_multi_gaussian():
    gt = np.ones(20, np.uint32)
    predicted = np.r_[np.full(10, 4), np.full(10, 5)].astype(np.uint32)
    result = instance_partition_diagnostics(gt, predicted, minimum_region_vertices=1)
    assert result["num_predicted_instances"] == 2
    assert result["metrics"]["one_to_one_precision50"] == 0.5
    assert result["metrics"]["one_to_one_recall50"] == 1.0
    assert result["fragmentation_merge"]["fragmented_gt_instances"] == 1


def test_one_to_one_matching_prevents_duplicate_true_positives():
    gt = np.r_[np.ones(10), np.full(10, 2)].astype(np.uint32)
    predicted = np.r_[np.full(5, 8), np.full(5, 9), np.full(10, 10)].astype(np.uint32)
    result = instance_partition_diagnostics(gt, predicted, minimum_region_vertices=1)
    assert result["metrics"]["one_to_one_precision50"] == 2 / 3
    assert result["metrics"]["one_to_one_recall50"] == 1.0
