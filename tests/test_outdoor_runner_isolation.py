"""Adapters may skip non-native diagnostics without altering semantic output."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / name
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_explicit_native_build_rejects_fallback_or_cached_other_binding(tmp_path):
    runner = script("run-semantickitti-outdoor-benchmark.py")
    runner.verify_native_binding_location(
        SimpleNamespace(__file__=str(tmp_path / "python/native.so")), tmp_path,
    )
    with pytest.raises(RuntimeError, match="does not belong"):
        runner.verify_native_binding_location(
            SimpleNamespace(__file__=str(tmp_path / "other/native.so")), tmp_path,
        )


def test_skip_cc_does_not_call_any_instance_path_or_modify_semantic_arrays(tmp_path):
    runner = script("run-kitti360-rayfronts-baseline.py")
    args = SimpleNamespace(skip_instance_diagnostic=True)
    xyz = np.asarray([[1., 2., 3.], [4., 5., 6.]], np.float32)
    labels = np.asarray([26, 11], np.uint8)
    xyz.setflags(write=False)
    labels.setflags(write=False)
    xyz_before, labels_before = xyz.tobytes(), labels.tobytes()

    def forbidden(*unused, **kwargs):
        raise AssertionError("non-native instance diagnostic ran")

    ids = runner.optional_instance_ids(xyz, labels, args, forbidden)
    assert np.array_equal(ids, np.zeros(2, dtype=np.int64))
    assert runner.optional_instance_evaluation(
        args, [], xyz, labels, ids, tmp_path, forbidden, forbidden, forbidden,
    ) == (None, None)
    assert xyz.tobytes() == xyz_before and labels.tobytes() == labels_before


def test_default_cc_keeps_original_arguments_and_evaluation(tmp_path):
    runner = script("run-kitti360-rayfronts-baseline.py")
    args = SimpleNamespace(skip_instance_diagnostic=False, instance_radius_m=1.5,
        instance_min_points=5, eval_k=5, eval_max_distance_m=2., dataset_root=tmp_path)
    xyz, labels = np.zeros((2, 3)), np.asarray([26, 11])
    expected_ids = np.asarray([1, 0])
    calls = []

    def cluster(points, classes, **kwargs):
        assert points is xyz and classes is labels
        assert kwargs == dict(radius_m=1.5, min_points=5)
        return expected_ids

    def project(windows, points, ids, classes, root, **kwargs):
        assert points is xyz and classes is labels and ids is expected_ids
        assert kwargs == dict(k=5, max_distance_m=2.)
        calls.append("project")
        return {"count": 2}

    def write_gt(windows, path):
        calls.append("gt")
        return path

    def evaluate(command):
        assert "run-kitti360-official-instance-eval.py" in command[1]
        calls.append("eval")
        return {"score": .2}

    ids = runner.optional_instance_ids(xyz, labels, args, cluster)
    assert ids is expected_ids
    assert runner.optional_instance_evaluation(
        args, [], xyz, labels, ids, tmp_path, project, write_gt, evaluate,
    ) == ({"count": 2}, {"score": .2})
    assert calls == ["project", "gt", "eval"]
