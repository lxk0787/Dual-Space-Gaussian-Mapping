import importlib.util
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "run-semantickitti-rayfronts-baseline.py"


def load_script():
    spec = importlib.util.spec_from_file_location("semantickitti_rayfronts_baseline", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_max_depth_defaults_to_reproducible_10m(tmp_path):
    module = load_script()

    args = module.parse_args(["--output", str(tmp_path), "--gpu", "7"])

    assert args.max_depth_m == 10.0


def test_max_depth_accepts_explicit_80m(tmp_path):
    module = load_script()

    args = module.parse_args([
        "--output", str(tmp_path), "--gpu", "7", "--max-depth-m", "80",
    ])

    assert args.max_depth_m == 80.0


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf", "-inf", "not-a-number"])
def test_max_depth_rejects_nonpositive_or_nonfinite_values(tmp_path, value):
    module = load_script()

    with pytest.raises(SystemExit):
        module.parse_args([
            "--output", str(tmp_path), "--gpu", "7", "--max-depth-m", value,
        ])
