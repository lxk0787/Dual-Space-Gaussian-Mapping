#!/usr/bin/env python3
"""Run one frozen KITTI-360 public-label drive with its registered frame range."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs/benchmark/kitti360_outdoor_v22_public9_eval.json"


def read_config(path: Path) -> Mapping[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def registered_range(config: Mapping[str, Any], sequence: int) -> dict[str, int]:
    protocol = config.get("protocol", {})
    public = {int(value) for value in protocol.get("public_local_gt_sequences", [])}
    if sequence not in public:
        raise ValueError(
            f"sequence {sequence:04d} is not a registered public-label drive: "
            f"{sorted(public)}"
        )
    raw = protocol.get("selected_frame_ranges", {}).get(str(sequence))
    if not isinstance(raw, Mapping):
        raise ValueError(f"missing selected frame range for sequence {sequence:04d}")
    result = {name: int(raw[name]) for name in ("start", "end", "step")}
    if result["start"] < 0 or result["end"] <= result["start"] or result["step"] <= 0:
        raise ValueError(f"invalid selected frame range: {result}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--sequence", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--num-threads", type=int, default=10)
    parser.add_argument("--methods", default="semantic_voxel,gmmap")
    parser.add_argument(
        "--semantic-source", choices=("naradio", "cached"), default="naradio"
    )
    parser.add_argument("--prediction-cache", type=Path)
    parser.add_argument("--instance-proposal-cache", type=Path)
    parser.add_argument(
        "--force", action="store_true",
        help="rerun even when a validated completed artifact already exists",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def completed_run(root: Path, sequence: int, seed: int, methods: str) -> bool:
    run = root / f"seq{sequence:04d}" / f"seed-{seed}"
    required = (run / "scene_metrics.json", run / "manifest.json", run / "resolved_config.json")
    if not all(path.is_file() for path in required):
        return False
    try:
        scene = read_config(required[0])
        manifest = read_config(required[1])
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    if manifest.get("failures"):
        return False
    for method in (value.strip() for value in methods.split(",") if value.strip()):
        record = scene.get(method)
        if not isinstance(record, Mapping):
            return False
        static = record.get("official_eval_by_kind", {}).get("static", {})
        for task in ("semantic_eval", "instance_eval"):
            result = static.get(task, {}).get("result")
            if not result or not Path(result).is_file():
                return False
    return True


def try_sequence_lock(root: Path, sequence: int, seed: int):
    lock_dir = root / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    path = lock_dir / f"seq{sequence:04d}-seed{seed}.lock"
    stream = path.open("a+", encoding="utf-8")
    try:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    stream.seek(0); stream.truncate()
    stream.write(json.dumps({"pid": os.getpid(), "sequence": sequence, "seed": seed}) + "\n")
    stream.flush()
    return stream


def build_command(args: argparse.Namespace) -> list[str]:
    frame_range = registered_range(read_config(args.config), args.sequence)
    command = [
        sys.executable,
        str(ROOT / "scripts/run-kitti360-semantic-benchmark.py"),
        "--config", str(args.config),
        "--runs-root", str(args.runs_root),
        "--sequence", str(args.sequence),
        "--seed", str(args.seed),
        "--start", str(frame_range["start"]),
        "--end", str(frame_range["end"]),
        "--step", str(frame_range["step"]),
        "--methods", args.methods,
        "--semantic-source", args.semantic_source,
        "--gpu", str(args.gpu),
        "--num-threads", str(args.num_threads),
        "--gmmap-cuda",
        "--official-eval",
        "--eval-overlap-only",
    ]
    if args.semantic_source == "naradio":
        command.append("--reuse-existing-frozen-cache")
    else:
        if args.prediction_cache is None:
            raise ValueError("--prediction-cache is required for cached semantics")
        command += ["--prediction-cache", str(args.prediction_cache)]
    if args.instance_proposal_cache is not None:
        command += ["--instance-proposal-cache", str(args.instance_proposal_cache)]
    return command


def main() -> None:
    args = parse_args()
    if not args.force and completed_run(args.runs_root, args.sequence, args.seed, args.methods):
        print(json.dumps({
            "status": "skipped_validated_complete",
            "run": str(args.runs_root / f"seq{args.sequence:04d}" / f"seed-{args.seed}"),
        }, indent=2))
        return
    command = build_command(args)
    print(json.dumps({"command": command}, indent=2), flush=True)
    if args.dry_run:
        return
    lock = try_sequence_lock(args.runs_root, args.sequence, args.seed)
    if lock is None:
        print(json.dumps({
            "status": "skipped_active_lock", "sequence": args.sequence,
            "seed": args.seed,
        }, indent=2))
        return
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT / "src")
    try:
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
    finally:
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


if __name__ == "__main__":
    main()
