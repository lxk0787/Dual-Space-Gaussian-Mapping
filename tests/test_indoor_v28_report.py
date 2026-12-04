import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location("v28_report", Path(__file__).parents[1] / "scripts/generate-indoor-v28-performance-report.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_report_rejects_missing_frames(tmp_path):
    with pytest.raises(ValueError, match="missing or extra"):
        module.prediction_comparison(tmp_path / "a", tmp_path / "b")


def test_report_discloses_instead_of_hiding_prediction_differences(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for directory in (a, b):
        (directory / "predictions").mkdir(parents=True)
        for frame in range(0, 2000, 10):
            np.save(directory / f"predictions/{frame:06d}.npy", np.zeros((2, 3), np.uint32))
    changed = np.zeros((2, 3), np.uint32); changed[0, 0] = 9
    np.save(b / "predictions/000000.npy", changed)
    audit = module.prediction_comparison(a, b)
    assert audit["changed_frames"] == 1
    assert audit["changed_pixels"] == 1
    assert audit["total_pixels"] == 1200
    assert audit["frames"][0]["frame_id"] == 0
