import json
from pathlib import Path
import subprocess
import sys


def test_merge_records_preserves_failure_for_missing_cell(tmp_path):
    leaf = tmp_path / "office0" / "gmmap_common" / "office0" / "seed-0"
    leaf.mkdir(parents=True)
    with (leaf / "metrics_per_scene.json").open("w") as stream:
        json.dump(
            {"records": [{
                "method": "gmmap_common", "scene": "office0", "seed": 0,
                "status": "success", "metrics": {"instance_miou": 0.5},
            }]},
            stream,
        )
    output = tmp_path / "merged.json"
    script = Path(__file__).parents[1] / "scripts" / "merge-benchmark-records.py"
    subprocess.run(
        [
            sys.executable, str(script), "--input-root", str(tmp_path),
            "--output", str(output), "--methods", "gmmap_common",
            "--scenes", "office0,room0", "--seeds", "0",
        ],
        check=True,
    )
    records = json.load(output.open())["records"]
    assert len(records) == 2
    assert records[0]["status"] == "success"
    assert records[1]["status"] == "failed"
    assert records[1]["failure"]["stage"] == "merge"
