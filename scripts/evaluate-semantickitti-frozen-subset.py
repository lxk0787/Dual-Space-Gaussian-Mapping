#!/usr/bin/env python3
"""Run pinned semantic/PQ/LSTQ APIs on an explicitly frozen development subset.

Official CLIs glob every label in a sequence; --limit limits POINTS, not
frames. Use read-only label/prediction symlinks for exactly the run manifest's
selected frames. No point, category, ignore policy or distance gate changes.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("semantic_runner", ROOT / "scripts/run-semantickitti-outdoor-benchmark.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def record(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def prepare_subset(dataset, predictions, sequence, frames, output):
    if not frames or any(type(f) is not int or f < 0 for f in frames) or frames != sorted(set(frames)):
        raise ValueError("frames must be sorted unique nonnegative integer IDs")
    if type(sequence) is not int or not 0 <= sequence <= 10:
        raise ValueError("public labeled sequence 00..10 required")
    names = [f"{f:06d}.label" for f in frames]
    pred_dir = predictions / f"sequences/{sequence:02d}/predictions"
    gt_dir = dataset / f"sequences/{sequence:02d}/labels"
    if sorted(p.name for p in pred_dir.glob("*.label")) != names:
        raise ValueError("prediction filenames do not exactly match the selected manifest")
    sources = []
    for name in names:
        gt, pred = gt_dir / name, pred_dir / name
        if not gt.is_file() or not pred.is_file() or gt.stat().st_size != pred.stat().st_size or gt.stat().st_size % 4:
            raise ValueError(f"missing/misaligned full-scan labels: {name}")
        sources.append({"frame_id": int(name[:-6]), "ground_truth": record(gt), "prediction": record(pred)})
    output.mkdir(parents=True, exist_ok=False)
    labels = output / f"dataset/sequences/{sequence:02d}/labels"
    predicted = output / f"predictions/sequences/{sequence:02d}/predictions"
    labels.mkdir(parents=True); predicted.mkdir(parents=True)
    for source in sources:
        name = f"{source['frame_id']:06d}.label"
        (labels / name).symlink_to(source["ground_truth"]["path"])
        (predicted / name).symlink_to(source["prediction"]["path"])
    return sources


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dataset", type=Path, default=Path("/data/datasets/semantic_kitti/dataset"))
    p.add_argument("--semantic-api", type=Path, default=Path("/data/external/semantic-kitti-api"))
    p.add_argument("--four-d-api", type=Path, default=Path("/data/external/4D-StOP"))
    args = p.parse_args()
    run = args.run.resolve(); output = args.output.resolve()
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest.get("failures") or (run / "scene_metrics.json").is_file() is False:
        raise ValueError("mapping run failed or is incomplete")
    frames, sequence = manifest["selected_frames"], manifest["sequence"]
    inputs = prepare_subset(args.dataset.resolve(), run / "official_predictions/gmmap", sequence, frames, output)
    info = {"scope": "official API on explicit development subset; not full-sequence benchmark/server submission",
            "status": "running", "sequence": sequence, "frames": frames, "inputs": inputs,
            "source_run_manifest": record(run / "manifest.json"), "script": record(Path(__file__)),
            "runner_helper": record(Path(runner.__file__)), "failures": [],
            "semantic_api": runner.git_snapshot(args.semantic_api), "four_d_api": runner.git_snapshot(args.four_d_api),
            "no_point_limit": True, "no_category_filter_change": True, "read_only_source_symlinks": True}
    runner.write_json(output / "manifest.json", info)
    try:
        result = runner.official_scripts(args.semantic_api.resolve(), args.four_d_api.resolve(),
            output / "dataset", output / "predictions", output / "official_api", sequence)
        bad = [r for r in result["commands"] if r["returncode"] != 0]
        if bad or any(result["scores"].get(k) is None for k in ("semantic", "panoptic", "four_d_panoptic")):
            raise RuntimeError("one or more official APIs failed; see commands.json, no silent exclusion")
        # Confirm that evaluator execution did not modify either source.
        if any(record(r[k]["path"]) != r[k] for r in inputs for k in ("ground_truth", "prediction")):
            raise RuntimeError("a frozen input changed during evaluation")
        info["status"] = "complete"
        info["official_summary"] = record(output / "official_api/summary.json")
        runner.write_json(output / "manifest.json", info)
        print(json.dumps({"output": str(output), "scores": result["scores"]}, indent=2))
    except Exception as error:
        info["status"] = "failed"
        info["failures"].append({"type": type(error).__name__, "message": str(error)})
        runner.write_json(output / "manifest.json", info)
        raise


if __name__ == "__main__":
    main()
