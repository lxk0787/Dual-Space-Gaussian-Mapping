import copy
import importlib.util
from pathlib import Path

import pytest


def module():
    spec = importlib.util.spec_from_file_location("v27_report", Path(__file__).resolve().parents[1] / "scripts/generate-indoor-v27-index-report.py")
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_only_output_and_physical_gpu_differences_are_allowed():
    m = module()
    old = {"arguments": {"result_folder": "old", "support_sigma": 3},
           "derived": {"frame_ids": list(range(0, 2000, 10)), "cuda_visible_devices": "1"}}
    new = copy.deepcopy(old)
    new["arguments"]["result_folder"] = "new"
    new["derived"]["cuda_visible_devices"] = "6"
    assert m.config_pair(old, new)["arguments"] == {"result_folder": ["old", "new"]}
    new["arguments"]["support_sigma"] = 4
    with pytest.raises(ValueError, match="unexpected resolved"):
        m.config_pair(old, new)


def test_missing_selected_frames_are_rejected():
    m = module()
    value = {"arguments": {}, "derived": {"frame_ids": [0, 10]}}
    with pytest.raises(ValueError, match="200 selected"):
        m.config_pair(value, value)


def test_two_scene_bootstrap_does_not_invent_seed_variance():
    result = module().descriptive([.2, .4])
    assert result["scene_mean"] == pytest.approx(.3)
    assert result["seed_std"] is None
    assert result["n_scenes"] == 2
    with pytest.raises(ValueError):
        module().descriptive([.2])
