import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from gmmapro.evaluation.kitti360 import align_surface_to_window

spec = importlib.util.spec_from_file_location(
    "historical_outdoor_audit",
    Path(__file__).resolve().parents[1] / "scripts/audit-kitti360-historical-reproduction.py",
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_historical_projection_exactly_matches_existing_adapter():
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(80, 3)).astype(np.float32)
    query = rng.normal(size=(90, 3)).astype(np.float32)
    labels = rng.choice([0, 7, 11, 26], len(xyz)).astype(np.uint8)
    distance, index = module.cKDTree(xyz).query(query, k=5)
    for radius in (.5, 2.):
        result = module.projection_labels(labels[index], distance, radius)
        expected = align_surface_to_window(xyz, labels, query, k=5, max_distance_m=radius)
        np.testing.assert_array_equal(result, expected)
    with pytest.raises(ValueError):
        module.projection_labels(labels[index], distance, float("nan"))


def test_absent_official_classes_stay_null_not_zero():
    raw = {"classScores": {"absent": float("nan"), "missed": 0., "good": .5}}
    clean = module.finite_json(raw)
    assert clean["classScores"] == {"absent": None, "missed": 0., "good": .5}
    json.dumps(clean, allow_nan=False)
    assert np.isnan(raw["classScores"]["absent"])


def test_array_audit_rejects_dtype_and_schema_changes(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    np.savez(a, labels=np.asarray([1, 2], np.uint8))
    np.savez(b, labels=np.asarray([1, 2], np.uint32))
    assert module.compare_arrays(a, b) == {"labels": False}
    np.savez(b, changed=np.asarray([1, 2], np.uint8))
    with pytest.raises(ValueError):
        module.compare_arrays(a, b)
