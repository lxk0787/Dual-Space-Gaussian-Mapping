import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "recover-replica-ovi-baseline.py"
SPEC = importlib.util.spec_from_file_location("recover_replica_ovi", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def frozen_command():
    return [
        "python", "panoptic_mapping_.py",
        "--dataset", "replica", "--task", "Nyu40",
        "--scene_num", "office3", "--result_folder", "/old",
        "--start", "0", "--end", "2000", "--step", "10",
        "--data_association", "2", "--inst_association", "4",
        "--seg_graph_confidence", "3", "--map_backend", "ovi_tsdf",
        "--vlm_name", "siglip-l-16-384", "--seed", "1",
        "--deterministic", "--use_temp_geometrics",
    ]


def test_frozen_launcher_validation_and_only_value_replacement():
    command = frozen_command()
    MODULE.validate_template(command, "office3")
    before = list(command)
    MODULE.replace_flag(command, "--result_folder", "/new")
    MODULE.replace_flag(command, "--seed", 2)
    assert MODULE.flag_value(command, "--result_folder") == "/new"
    assert MODULE.flag_value(command, "--seed") == "2"
    changed = [index for index, pair in enumerate(zip(before, command)) if pair[0] != pair[1]]
    assert changed == [9, 27]


def test_frozen_launcher_rejects_protocol_or_scene_change():
    command = frozen_command()
    MODULE.replace_flag(command, "--end", 500)
    with pytest.raises(ValueError, match="violates frozen protocol"):
        MODULE.validate_template(command, "office3")
    with pytest.raises(ValueError, match="violates frozen protocol"):
        MODULE.validate_template(frozen_command(), "room0")
