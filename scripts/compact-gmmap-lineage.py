#!/usr/bin/env python3
"""Discard consumed lineage history while preserving a GMMap snapshot."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.backends.gmmap_instance import load_native_module  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    module = load_native_module()
    config = module.MapConfig()
    config.use_cuda = False
    native_map = module.InstanceMap(config)
    native_map.load(str(Path(args.input).resolve()))
    before = dict(native_map.component_statistics())
    discarded = int(native_map.discard_lineage_events())
    after = dict(native_map.component_statistics())
    for key in ("occupied_components", "free_components", "occupied_evidence_entries"):
        if int(before[key]) != int(after[key]):
            raise RuntimeError("lineage compaction changed {}".format(key))
    if discarded != int(before["lineage_events"]) or int(after["lineage_events"]) != 0:
        raise RuntimeError("lineage compaction count mismatch")

    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    native_map.save(str(output))
    reloaded = module.InstanceMap(config)
    reloaded.load(str(output))
    reloaded_stats = dict(reloaded.component_statistics())
    for key in ("occupied_components", "free_components", "occupied_evidence_entries"):
        if int(after[key]) != int(reloaded_stats[key]):
            raise RuntimeError("compacted reload changed {}".format(key))

    input_bytes = Path(args.input).resolve().stat().st_size
    output_bytes = output.stat().st_size
    output_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    report = {
        "input": str(Path(args.input).resolve()),
        "output": str(output),
        "input_bytes": input_bytes,
        "output_bytes": output_bytes,
        "output_sha256": output_sha256,
        "bytes_removed": input_bytes - output_bytes,
        "compression_ratio": input_bytes / output_bytes,
        "discarded_lineage_events": discarded,
        "statistics_before": before,
        "statistics_after": after,
        "statistics_reloaded": reloaded_stats,
    }
    report_path = Path(args.report).resolve()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
