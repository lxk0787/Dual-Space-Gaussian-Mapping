import json
import subprocess
import sys
from pathlib import Path


def test_compare_methods_writes_paired_scene_differences(tmp_path):
    aggregate = {
        "by_method": {
            "baseline": {
                "per_scene": {
                    "a": {"metrics": {"ap50": {"mean": 0.2}}},
                    "b": {"metrics": {"ap50": {"mean": 0.5}}},
                }
            },
            "candidate": {
                "per_scene": {
                    "a": {"metrics": {"ap50": {"mean": 0.4}}},
                    "b": {"metrics": {"ap50": {"mean": 0.6}}},
                }
            },
        }
    }
    source = tmp_path / "aggregate.json"
    output = tmp_path / "comparison.json"
    source.write_text(json.dumps(aggregate))
    script = Path(__file__).resolve().parents[1] / "scripts" / "compare-methods.py"
    subprocess.run(
        [
            sys.executable,
            str(script),
            str(source),
            str(output),
            "--candidate",
            "candidate",
            "--baseline",
            "baseline",
            "--metrics",
            "ap50",
        ],
        check=True,
    )
    result = json.loads(output.read_text())
    comparison = result["comparisons"]["ap50"]
    assert comparison["num_paired_scenes"] == 2
    assert abs(comparison["candidate_minus_baseline"]["mean"] - 0.15) < 1e-12
