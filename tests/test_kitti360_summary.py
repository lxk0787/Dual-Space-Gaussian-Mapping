import numpy as np

from gmmapro.evaluation.kitti360_summary import (
    _official_static_directory,
    instance_diagnostics,
)


def test_instance_diagnostics_counts_fragment_merge_and_unlabeled() -> None:
    semantic = np.full(72, 26, dtype=np.uint16)
    truth = np.asarray([1] * 24 + [2] * 24 + [3] * 24, dtype=np.uint32)
    prediction = np.asarray(
        [10] * 12 + [11] * 12 + [20] * 24 + [0] * 24, dtype=np.uint32
    )
    row = instance_diagnostics(semantic, truth, prediction)
    assert row["num_gt_instances"] == 3
    assert row["num_predicted_instances"] == 3
    assert row["foreground_unlabeled_fraction"] == 1.0 / 3.0
    assert row["fragmentation_error"] > 0.0
    assert row["merge_error"] == 0.0


def test_instance_diagnostics_ignores_non_thing_ground_truth() -> None:
    semantic = np.asarray([7] * 20 + [26] * 20, dtype=np.uint16)
    truth = np.asarray([1] * 20 + [2] * 20, dtype=np.uint32)
    prediction = np.asarray([5] * 20 + [9] * 20, dtype=np.uint32)
    row = instance_diagnostics(semantic, truth, prediction)
    assert row["num_gt_instances"] == 1
    assert row["instance_miou"] == 1.0


def test_official_static_directory_accepts_nested_and_flat_layouts(tmp_path) -> None:
    nested = tmp_path / "nested/semantic/static/eval"
    nested.mkdir(parents=True)
    assert _official_static_directory(tmp_path / "nested", "semantic") == nested.parent
    flat = tmp_path / "flat/semantic/eval"
    flat.mkdir(parents=True)
    assert _official_static_directory(tmp_path / "flat", "semantic") == flat.parent
