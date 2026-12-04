import importlib.util
from pathlib import Path

import numpy as np
import pytest


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts/generate-outdoor-v37-residual-report.py"
)


def _module():
    spec = importlib.util.spec_from_file_location("outdoor_v37_report", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_fill_transition_counts_only_unknown_to_semantic():
    module = _module()
    before = np.zeros((20, 20), np.int64)
    before[-1, 0] = 4
    before[-1, 1] = 3
    after = before.copy()
    after[-1, 0] -= 4
    after[-1, 1] -= 3
    after[0, 0] += 3
    after[1, 0] += 1
    after[1, 1] += 3
    result = module.fill_transitions(
        {"semantic_official": {"confusion": before.tolist()}},
        {"semantic_official": {"confusion": after.tolist()}},
    )
    assert result["official_valid_filled"] == 7
    assert result["correct"] == 6
    assert result["wrong"] == 1


def test_fill_transition_rejects_overwrite_of_existing_label():
    module = _module()
    before = np.zeros((20, 20), np.int64)
    before[0, 0] = 1
    after = before.copy()
    after[0, 0] = 0
    after[1, 0] = 1
    with pytest.raises(ValueError, match="unlabeled-only"):
        module.fill_transitions(
            {"semantic_official": {"confusion": before.tolist()}},
            {"semantic_official": {"confusion": after.tolist()}},
        )


def test_artifact_tree_validation_is_not_treated_as_a_file(tmp_path):
    module = _module()
    tree = tmp_path / "predictions"
    tree.mkdir()
    (tree / "000000.label").write_bytes(b"abc")
    expected = module.tree_record(tree)
    module.validate_artifact(expected)
    (tree / "000000.label").write_bytes(b"abd")
    with pytest.raises(ValueError, match="artifact tree sha256 mismatch"):
        module.validate_artifact(expected)


def test_run_validation_rejects_rayfronts_failures(tmp_path, monkeypatch):
    module = _module()
    baseline = (tmp_path / "baseline").resolve()
    current = (tmp_path / "current").resolve()
    initial = (tmp_path / "initial").resolve()
    ray = (tmp_path / "ray").resolve()
    manifests = {
        baseline: {
            "sequence": 8,
            "seed": 0,
            "selected_frames": list(range(100)),
            "failures": [],
        },
        current: {
            "sequence": 8,
            "seed": 0,
            "selected_frames": list(range(100)),
            "failures": [],
            "status": "complete",
            "source_run": str(baseline),
            "inputs": {},
            "outputs": {"official_predictions": {"sha256": "same"}},
            "source_code": {},
            "primary_equivalence": {
                "semantic_mismatches": 0,
                "output_instance_mismatches": 0,
            },
        },
        initial: {"outputs": {"official_predictions": {"sha256": "same"}}},
        ray: {
            "sequence": 8,
            "seed": 0,
            "selected_frames": list(range(100)),
            "max_depth_m": 80.0,
            "voxel_m": 0.5,
            "failures": [{"error": "preserved adapter failure"}],
        },
    }
    monkeypatch.setattr(module, "read", lambda path: manifests[Path(path).parent.resolve()])
    monkeypatch.setattr(
        module,
        "tree_record",
        lambda *args, **kwargs: {"sha256": "same", "files": 100},
    )
    with pytest.raises(ValueError, match="RayFronts has non-empty failures"):
        module.validate_run_cases(baseline, current, initial, ray)
