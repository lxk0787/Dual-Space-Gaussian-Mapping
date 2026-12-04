import importlib.util
import json
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "generate-unified-baseline-report.py"
)
SPEC = importlib.util.spec_from_file_location("unified_baseline_report", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_write_coverage_keeps_machine_readable_payload_in_sync(tmp_path: Path):
    payload = {
        "summary": {
            "replica": {
                "old_causal_gmmap": {
                    "complete": True,
                    "expected_cells": 24,
                    "status_counts": {"success": 24},
                }
            }
        }
    }
    MODULE.write_coverage(payload, tmp_path)
    assert json.loads((tmp_path / "coverage.json").read_text()) == payload
