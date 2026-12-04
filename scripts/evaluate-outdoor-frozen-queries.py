#!/usr/bin/env python3
"""Evaluate saved native surfaces without rebuilding immutable sensor queries."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from gmmapro.evaluation.outdoor_common import (
    COMMON_TAXONOMY, CommonSurfaceEvaluator, OutdoorCommonProtocol,
    assert_comparable, common_semantic_ids,
)
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, remap_official
from gmmapro.outdoor.findanything_gt_input import record

SPEC = importlib.util.spec_from_file_location(
    "common_summary", Path(__file__).with_name("evaluate-outdoor-common-semantic-dev.py"))
SUMMARY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SUMMARY)


def write(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--surface", action="append", required=True, help="method=/runs/surface.npz")
    p.add_argument("--no-native-instances", action="append", default=[])
    p.add_argument("--queries", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    pairs = [value.split("=", 1) for value in a.surface]
    if len({name for name, _ in pairs}) != len(pairs):
        raise ValueError("duplicate method names")
    if any(not name.replace("_", "").replace("-", "").isalnum() for name, _ in pairs):
        raise ValueError("method names must be filename-safe")
    paths = sorted(a.queries.glob("*.npz"))
    if [int(path.stem) for path in paths] != list(range(100)):
        raise ValueError("this frozen development protocol requires exactly frames 0..99")
    a.output.mkdir(parents=True, exist_ok=False)
    frame_dir = a.output / "frame_metrics"
    frame_dir.mkdir()
    manifest = dict(schema="outdoor-frozen-query-v1", status="running", failures=[],
        temporal_mode="retrospective", sequence="08", selected_frames=list(range(100)),
        query_packets=[record(path) for path in paths],
        sources={name: record(path) for name, path in pairs},
        evaluation_code=[record(__file__), record(SPEC.origin),
            record(Path(__file__).parents[1] / "src/gmmapro/evaluation/outdoor_common.py")],
        class_agnostic_instance_diagnostic=True, seed_std=None, scene_bootstrap_ci=None)
    try:
        engines = {}
        for name, path in pairs:
            with np.load(path, allow_pickle=False) as data:
                if name not in a.no_native_instances and "instance_ids" not in data:
                    raise ValueError(f"native instance IDs missing: {name}")
                ids = data["instance_ids"] if "instance_ids" in data else np.zeros(len(data["xyz"]), np.uint32)
                engines[name] = CommonSurfaceEvaluator(data["xyz"], data["labels"], ids)
        rows = {}
        for path in paths:
            with np.load(path, allow_pickle=False) as data:
                packet = {key: data[key] for key in data.files}
            raw = packet.pop("gt_semantic_raw")
            for vocab, taxonomy, things, mapping in (
                ("native19", {i: OFFICIAL_CLASS_NAMES[i] for i in range(1, 20)}, tuple(range(1, 9)), remap_official),
                ("common13_secondary", COMMON_TAXONOMY, (9, 10, 11, 12, 13), lambda x: common_semantic_ids(x, "semantickitti")),
            ):
                reference = None
                for name, engine in engines.items():
                    row = engine.evaluate(**packet, gt_semantic=mapping(raw), taxonomy=taxonomy,
                        thing_ids=things, dataset="semantickitti", sequence="08",
                        frame_id=int(path.stem), snapshot_last_frame=99,
                        protocol=OutdoorCommonProtocol(temporal_mode="retrospective", max_projection_distance_m=.5),
                        semantic_mapping=mapping)
                    if reference is not None:
                        assert_comparable(reference, row)
                    reference = row
                    if name in a.no_native_instances:
                        for scope in row["scopes"].values():
                            scope["instance"] = None
                    key = f"{name}/{vocab}/radius-0.5m"
                    rows.setdefault(key, []).append(row)
                    write(frame_dir / f"{path.stem}-{key.replace('/', '--')}.json", row)
        aggregate = {key: SUMMARY.summarize(value, 19 if "/native19/" in key else 13,
            key.split("/")[0] not in a.no_native_instances) for key, value in rows.items()}
        write(a.output / "aggregate.json", aggregate)
        manifest.update(status="complete", frames=100, aggregate=record(a.output / "aggregate.json"))
    except BaseException as exc:
        manifest.update(status="failed", failures=[dict(type=type(exc).__name__, message=str(exc))])
        raise
    finally:
        write(a.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
