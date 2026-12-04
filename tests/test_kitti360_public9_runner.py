from argparse import Namespace
from pathlib import Path
import importlib.util
import json

import pytest


def _module():
    script = Path(__file__).parents[1] / "scripts/run-kitti360-public9-eval.py"
    spec = importlib.util.spec_from_file_location("kitti360_public9", script)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_registered_range_rejects_hidden_drive():
    module = _module()
    config = {
        "protocol": {
            "public_local_gt_sequences": [0, 2],
            "selected_frame_ranges": {"0": {"start": 0, "end": 11, "step": 11}},
        }
    }

    with pytest.raises(ValueError, match="not a registered public-label drive"):
        module.registered_range(config, 8)


def test_build_command_uses_registered_range(tmp_path):
    module = _module()
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({
        "protocol": {
            "public_local_gt_sequences": [2],
            "selected_frame_ranges": {"2": {"start": 4391, "end": 16224, "step": 11}},
        }
    }), encoding="utf-8")
    args = Namespace(
        config=config_path, runs_root=tmp_path / "runs", sequence=2, seed=0,
        gpu=3, num_threads=10, methods="semantic_voxel,gmmap",
        semantic_source="naradio", prediction_cache=None,
        instance_proposal_cache=None,
    )

    command = module.build_command(args)

    assert command[command.index("--start") + 1] == "4391"
    assert command[command.index("--end") + 1] == "16224"
    assert command[command.index("--step") + 1] == "11"
    assert command[command.index("--gpu") + 1] == "3"
    assert "--official-eval" in command
    assert "--reuse-existing-frozen-cache" in command


def test_completed_run_requires_successful_manifest_and_official_outputs(tmp_path):
    module = _module()
    run = tmp_path / "seq0002" / "seed-0"
    run.mkdir(parents=True)
    semantic = run / "semantic.json"; instance = run / "instance.json"
    semantic.write_text("{}", encoding="utf-8"); instance.write_text("{}", encoding="utf-8")
    (run / "resolved_config.json").write_text("{}", encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({"failures": []}), encoding="utf-8")
    (run / "scene_metrics.json").write_text(json.dumps({
        "gmmap": {"official_eval_by_kind": {"static": {
            "semantic_eval": {"result": str(semantic)},
            "instance_eval": {"result": str(instance)},
        }}}
    }), encoding="utf-8")

    assert module.completed_run(tmp_path, 2, 0, "gmmap")
    assert not module.completed_run(tmp_path, 2, 0, "semantic_voxel,gmmap")


def test_sequence_lock_is_nonblocking_and_released(tmp_path):
    module = _module()

    first = module.try_sequence_lock(tmp_path, 2, 0)
    second = module.try_sequence_lock(tmp_path, 2, 0)

    assert first is not None
    assert second is None
    first.close()
    third = module.try_sequence_lock(tmp_path, 2, 0)
    assert third is not None
    third.close()
