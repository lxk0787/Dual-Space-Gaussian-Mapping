import importlib.util
from pathlib import Path

import numpy as np


def _module():
    path = Path(__file__).parents[1] / "scripts" / "generate-replica-radseg-cache.py"
    spec = importlib.util.spec_from_file_location("replica_radseg_cache", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_radseg_topk_keeps_replica_one_based_ids_without_background_shift():
    probability = np.asarray([
        [[0.0, 0.0]],  # ignore/background channel inserted by RADSeg
        [[0.2, 0.8]],  # Replica class 1
        [[0.7, 0.1]],  # Replica class 2
        [[0.1, 0.3]],  # Replica class 3
    ], np.float32)
    prediction = np.asarray([[2, 1]], np.uint16)
    labels, confidence = _module()._topk(probability, prediction, top_k=2)
    np.testing.assert_array_equal(labels, [[[2, 1], [1, 3]]])
    np.testing.assert_allclose(confidence, [[[0.7, 0.2], [0.8, 0.3]]])


def test_radseg_topk_zeros_evidence_for_ignored_pixels():
    probability = np.asarray([[[0.0]], [[0.9]], [[0.1]]], np.float32)
    labels, confidence = _module()._topk(
        probability, np.zeros((1, 1), np.uint16), top_k=2
    )
    np.testing.assert_array_equal(labels, [[[1, 2]]])
    np.testing.assert_array_equal(confidence, np.zeros((1, 1, 2), np.float32))
