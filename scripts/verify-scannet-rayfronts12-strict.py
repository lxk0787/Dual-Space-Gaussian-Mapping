#!/usr/bin/env python3
"""Fail closed unless the strict RayFronts ScanNet-12 matrix is complete."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SCENES = (
    "scene0011_00", "scene0011_01",
    "scene0050_00", "scene0050_01", "scene0050_02",
    "scene0231_00", "scene0231_01", "scene0231_02",
    "scene0378_00", "scene0378_01", "scene0378_02", "scene0518_00",
)
SEEDS = (0, 1, 2)
SOURCE_METHODS = ("ovi_tsdf", "gmmap_ovi_instance_gmm")
ADAPTED_METHODS = tuple(method + "_rayfronts_adapted" for method in SOURCE_METHODS)
STEP = 11


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def unique(paths: list[Path], description: str, failures: list[dict]) -> Path | None:
    paths = sorted(set(path.resolve() for path in paths if path.exists()))
    if len(paths) != 1:
        failures.append({
            "stage": "uniqueness", "cell": description,
            "reason": "expected exactly one path", "paths": [str(path) for path in paths],
        })
        return None
    return paths[0]


def find_cell(roots: tuple[Path, ...], parts: tuple[str, ...], description: str,
              failures: list[dict]) -> Path | None:
    return unique([root.joinpath(*parts) for root in roots], description, failures)


def require_success(path: Path | None, description: str, failures: list[dict]) -> dict | None:
    if path is None:
        return None
    metrics_path = path / "scene_metrics.json"
    if not metrics_path.is_file():
        failures.append({
            "stage": "metrics", "cell": description,
            "reason": "missing scene_metrics.json", "path": str(path),
        })
        return None
    record = load_json(metrics_path)
    if record.get("status") != "success":
        failures.append({
            "stage": "metrics", "cell": description,
            "reason": "cell did not succeed", "record": record,
        })
        return None
    return record


def command_value(command: list[str], option: str) -> str | None:
    try:
        return command[command.index(option) + 1]
    except (ValueError, IndexError):
        return None


def audit_caches(cache_manifests: tuple[Path, ...], failures: list[dict]) -> dict:
    records = {}
    for manifest in cache_manifests:
        packet = load_json(manifest)
        for record in packet.get("records", ()):
            scene = record.get("scene")
            if scene in records:
                failures.append({"stage": "cache", "cell": scene, "reason": "duplicate"})
                continue
            records[scene] = record
    for scene in SCENES:
        record = records.get(scene)
        if record is None:
            failures.append({"stage": "cache", "cell": scene, "reason": "missing"})
            continue
        selected = record.get("selected_frame_ids", [])
        expected = list(range(record.get("start", 0), record.get("end", 0), STEP))
        if record.get("status") != "success" or record.get("step") != STEP:
            failures.append({"stage": "cache", "cell": scene, "reason": "status/step mismatch"})
        if selected != expected:
            failures.append({"stage": "cache", "cell": scene, "reason": "selected IDs mismatch"})
    return {"scene_count": len(records), "selected_frames": sum(
        len(records.get(scene, {}).get("selected_frame_ids", ())) for scene in SCENES
    )}


def audit_source_protocol(source_roots: tuple[Path, ...], failures: list[dict]) -> dict:
    records = {}
    for root in source_roots:
        path = root / "rayfronts12_source_protocol.json"
        if not path.is_file():
            failures.append({"stage": "source_protocol", "path": str(path), "reason": "missing"})
            continue
        for record in load_json(path).get("records", ()):
            scene = record.get("scene")
            if scene in records:
                failures.append({"stage": "source_protocol", "cell": scene, "reason": "duplicate"})
                continue
            records[scene] = record
    for scene in SCENES:
        record = records.get(scene)
        if record is None:
            failures.append({"stage": "source_protocol", "cell": scene, "reason": "missing"})
            continue
        command = record.get("command", [])
        selected = record.get("selected_frame_ids", [])
        expected = list(range(record.get("start", 0), record.get("end", 0), STEP))
        if record.get("returncode") != 0 or record.get("step") != STEP:
            failures.append({"stage": "source_protocol", "cell": scene, "reason": "return/step mismatch"})
        if command_value(command, "--step") != str(STEP) or selected != expected:
            failures.append({"stage": "source_protocol", "cell": scene, "reason": "command/IDs mismatch"})
    return {"scene_count": len(records), "selected_frames": sum(
        len(records.get(scene, {}).get("selected_frame_ids", ())) for scene in SCENES
    )}


def audit_cells(source_roots: tuple[Path, ...], adapted_roots: tuple[Path, ...],
                official_roots: tuple[Path, ...], failures: list[dict]) -> dict:
    counts = {"source": 0, "adapted": 0, "official": 0}
    official_hashes: dict[tuple[str, int], str] = {}
    for scene in SCENES:
        for seed in SEEDS:
            description = "rayfronts_naradio/{}/seed-{}".format(scene, seed)
            official = find_cell(
                official_roots, ("rayfronts_naradio", scene, "seed-{}".format(seed)),
                description, failures,
            )
            if require_success(official, description, failures) is not None:
                counts["official"] += 1
            if official is not None:
                gt = official / "ScanNetDataset" / scene / "semseg_gt.pt"
                if not gt.is_file():
                    failures.append({"stage": "ground_truth", "cell": description, "reason": "missing"})
                else:
                    official_hashes[(scene, seed)] = sha256(gt)
            for source_method, adapted_method in zip(SOURCE_METHODS, ADAPTED_METHODS):
                source_description = "{}/{}/seed-{}".format(source_method, scene, seed)
                source = find_cell(
                    source_roots, (source_method, scene, "seed-{}".format(seed)),
                    source_description, failures,
                )
                if require_success(source, source_description, failures) is not None:
                    required = (
                        "launcher.resolved.json", "config.resolved.yaml", "performance.json",
                        "postprocessed/semantic_map_gt.ply", "serialized_map/object_table.npz",
                    )
                    native_map = (
                        "serialized_map/map.ovi_tsdf"
                        if source_method == "ovi_tsdf"
                        else "serialized_map/map.gmmap"
                    )
                    required = required + (native_map,)
                    missing = [name for name in required if not source.joinpath(name).is_file()]
                    if missing:
                        failures.append({
                            "stage": "source_artifacts", "cell": source_description,
                            "reason": "missing required artifacts", "missing": missing,
                        })
                    launcher = load_json(source / "launcher.resolved.json")
                    mapping = launcher.get("mapping", [])
                    if command_value(mapping, "--step") != str(STEP):
                        failures.append({
                            "stage": "source_artifacts", "cell": source_description,
                            "reason": "resolved mapping is not step 11",
                        })
                    if not missing:
                        counts["source"] += 1

                adapted_description = "{}/{}/seed-{}".format(adapted_method, scene, seed)
                adapted = find_cell(
                    adapted_roots, (adapted_method, scene, "seed-{}".format(seed)),
                    adapted_description, failures,
                )
                if require_success(adapted, adapted_description, failures) is not None:
                    launcher_path = adapted / "launcher.resolved.json"
                    summary = adapted / "evaluation" / "summary.json"
                    if not launcher_path.is_file() or not summary.is_file():
                        failures.append({
                            "stage": "adapted_artifacts", "cell": adapted_description,
                            "reason": "missing launcher or evaluation summary",
                        })
                    else:
                        launcher = load_json(launcher_path)
                        expected_hash = official_hashes.get((scene, seed))
                        if expected_hash is None or launcher.get("ground_truth_sha256") != expected_hash:
                            failures.append({
                                "stage": "ground_truth", "cell": adapted_description,
                                "reason": "GT hash differs from official cell",
                            })
                        if source is not None and Path(launcher.get("source_run", "")).resolve() != source:
                            failures.append({
                                "stage": "adapted_artifacts", "cell": adapted_description,
                                "reason": "adapted source_run mismatch",
                            })
                        counts["adapted"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-manifest", type=Path, action="append", required=True)
    parser.add_argument("--source-root", type=Path, action="append", required=True)
    parser.add_argument("--adapted-root", type=Path, action="append", required=True)
    parser.add_argument("--official-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    failures: list[dict] = []
    cache = audit_caches(tuple(args.cache_manifest), failures)
    source_protocol = audit_source_protocol(tuple(args.source_root), failures)
    cells = audit_cells(
        tuple(args.source_root), tuple(args.adapted_root), tuple(args.official_root), failures
    )
    audit = {
        "schema_version": 1,
        "status": "success" if not failures else "failed",
        "expected": {"scenes": 12, "seeds": 3, "source_cells": 72,
                     "adapted_cells": 72, "official_cells": 36,
                     "selected_frames_per_seed": 3405, "step": STEP},
        "cache": cache, "source_protocol": source_protocol, "cells": cells,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit("strict RayFronts-12 audit failed: {} issues".format(len(failures)))


if __name__ == "__main__":
    main()
