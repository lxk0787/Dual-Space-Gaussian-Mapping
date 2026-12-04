import numpy as np
import pytest
from gmmapro.outdoor.surface_identity import transfer_surface_identity
from gmmapro.outdoor.config import load_extended_benchmark_json
from pathlib import Path


def test_round_not_floor_and_class_cannot_link():
    points = np.array([[.6, 0, 0], [1.1, 0, 0], [.1, 0, 0], [-.6, 0, 0]])
    labels = np.array([26, 11, 26, 26])
    ids = np.array([8, 90, 7, 9])
    targets = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 0], [-1, 0, 0], [2, 0, 0]])
    output = transfer_surface_identity(points, labels, ids, np.array([1., 100., 1., 1.]),
                                       targets, np.array([26, 11, 26, 26, 26]), 1.)
    np.testing.assert_array_equal(output, [8, 90, 7, 9, 0])


def test_weighted_tie_deterministic_and_no_new_ids():
    xyz = np.zeros((4, 3)); labels = np.full(4, 26); ids = np.array([2, 1, 2, 1])
    weights = np.array([.1, .2, .2, .1])
    for order in ([0, 1, 2, 3], [3, 0, 1, 2], [3, 2, 1, 0]):
        output = transfer_surface_identity(xyz[order], labels[order], ids[order], weights[order],
                                           xyz[:1], labels[:1], 1.)
        np.testing.assert_array_equal(output, [1])


def test_unknown_and_invalid_support_cannot_create_identity():
    output = transfer_surface_identity(np.zeros((3, 3)), np.array([26, 0, 26]),
        np.array([0, 8, 9]), np.array([1., 1., np.nan]), np.zeros((1, 3)), np.array([26]), 1.)
    np.testing.assert_array_equal(output, [0])
    with pytest.raises(ValueError):
        transfer_surface_identity(np.zeros((1, 3)), np.array([26.]), np.array([1]),
                                  np.ones(1), np.zeros((1, 3)), np.array([26]), 1.)


def test_v45_does_not_change_geometry_semantics_or_existing_thresholds():
    root = Path(__file__).resolve().parents[1] / "configs/benchmark"
    base = load_extended_benchmark_json(root / "kitti360_outdoor_v22_appearance_ellipsoid_dev.json")
    candidate = load_extended_benchmark_json(root / "kitti360_outdoor_v45_identity_transfer_dev.json")
    for key in ("gmmap", "dataset", "input"):
        assert base[key] == candidate[key]
    expected = dict(base["evaluation"], instance_export_identity="raw_class_compatible_transfer")
    assert candidate["evaluation"] == expected
    assert "instance_export_identity" not in base["evaluation"]
