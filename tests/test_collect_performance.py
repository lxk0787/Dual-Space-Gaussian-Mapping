import json
from pathlib import Path
import subprocess
import sys


def test_collect_performance_flattens_and_keeps_missing(tmp_path):
    run = tmp_path / "office0" / "gmmap_common" / "office0" / "seed-0"
    run.mkdir(parents=True)
    with (run / "performance.json").open("w") as stream:
        json.dump({"end_to_end_fps": 2.0, "serialization": {"total_serialized": 12}}, stream)
    output = tmp_path / "performance.json"
    script = Path(__file__).parents[1] / "scripts" / "collect-performance.py"
    subprocess.run([
        sys.executable, str(script), "--input-root", str(tmp_path),
        "--output", str(output), "--methods", "gmmap_common",
        "--scenes", "office0,room0", "--seeds", "0",
    ], check=True)
    records = json.load(output.open())["records"]
    assert records[0]["metrics"]["serialization.total_serialized"] == 12.0
    assert records[1]["status"] == "failed"
