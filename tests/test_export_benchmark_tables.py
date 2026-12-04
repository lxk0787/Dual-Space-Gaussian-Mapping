import csv
import json
import subprocess
import sys
from pathlib import Path


def test_export_benchmark_tables_writes_summary_scene_and_markdown(tmp_path):
    metric = {
        "macro_mean": 0.5,
        "std_across_scenes": 0.1,
        "scene_bootstrap_95_ci": [0.4, 0.6],
        "num_scenes": 1,
    }
    payload = {
        "by_method": {
            "candidate": {
                "aggregate": {"ap50": metric},
                "per_scene": {
                    "office0": {
                        "metrics": {
                            "ap50": {
                                "mean": 0.5,
                                "std_across_seeds": 0.02,
                                "successful_seeds": 3,
                            }
                        }
                    }
                },
                "failures": [],
            }
        }
    }
    source = tmp_path / "aggregate.json"
    prefix = tmp_path / "table"
    source.write_text(json.dumps(payload))
    script = Path(__file__).resolve().parents[1] / "scripts" / "export-benchmark-tables.py"
    subprocess.run(
        [sys.executable, str(script), str(source), str(prefix), "--metrics", "ap50"],
        check=True,
    )
    with (tmp_path / "table.summary.csv").open() as stream:
        assert list(csv.DictReader(stream))[0]["mean"] == "0.5"
    with (tmp_path / "table.scene.csv").open() as stream:
        assert list(csv.DictReader(stream))[0]["successful_seeds"] == "3"
    assert "0.5000 ± 0.1000" in (tmp_path / "table.md").read_text()
    assert json.loads((tmp_path / "table.failures.json").read_text()) == {"candidate": []}
