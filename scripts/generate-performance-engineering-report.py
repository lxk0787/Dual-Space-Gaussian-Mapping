#!/usr/bin/env python3
"""Generate the reproducible performance-engineering diagnostic report."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CORE_STAGES = (
    "integration_s", "structure_s", "entity_fusion_s", "raycast_s", "vlm_s"
)


def timing(path, frames):
    with (path / "timing_per_frame.csv").open() as source:
        rows = list(csv.DictReader(source))[:frames]
    result = {
        "frames": len(rows),
        "latency_mean_s": float(np.mean([float(row["latency_s"]) for row in rows])),
        "latency_p50_s": float(np.percentile([float(row["latency_s"]) for row in rows], 50)),
        "latency_p95_s": float(np.percentile([float(row["latency_s"]) for row in rows], 95)),
    }
    for key in CORE_STAGES:
        result[key.replace("_s", "_mean_s")] = float(
            np.mean([float(row[key]) for row in rows])
        )
    detail_keys = sorted(
        key for key in rows[0]
        if key.startswith(("timing_", "runtime_", "structure_timing_"))
    )
    result["detail_mean_s"] = {
        key: float(np.mean([float(row[key]) for row in rows])) / 1.0e6
        for key in detail_keys
    }
    result["latency_per_frame_s"] = [float(row["latency_s"]) for row in rows]
    return rows, result


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def equivalence(reference, candidate, folders, frames):
    result = {}
    for folder in folders:
        files = sorted((candidate / folder).glob("*"))[:frames]
        equal = sum(
            (reference / folder / path.name).is_file()
            and digest(path) == digest(reference / folder / path.name)
            for path in files
        )
        result[folder] = {"equal": equal, "total": len(files)}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--office-reference", type=Path, required=True)
    parser.add_argument("--office-optimized", type=Path, required=True)
    parser.add_argument("--office-live20", type=Path, required=True)
    parser.add_argument("--office-cached", type=Path, required=True)
    parser.add_argument("--room-reference", type=Path, required=True)
    parser.add_argument("--room-optimized", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    runs = {
        "office0_reference_50f": (args.office_reference, 50),
        "office0_optimized_50f": (args.office_optimized, 50),
        "office0_live_surface_20f": (args.office_live20, 20),
        "office0_cached_surface_20f": (args.office_cached, 20),
        "room0_reference_50f": (args.room_reference, 50),
        "room0_optimized_50f": (args.room_optimized, 50),
    }
    rows, summary = {}, {}
    for name, (path, frames) in runs.items():
        rows[name], summary[name] = timing(path, frames)
        performance_path = path / "performance.json"
        if performance_path.is_file():
            with performance_path.open() as source:
                performance = json.load(source)
            summary[name]["surface_export_s"] = performance.get("surface_export_s")
            summary[name]["map_statistics"] = {
                key: performance.get("map_statistics", {}).get(key)
                for key in (
                    "evidence_batch_calls", "evidence_records_written",
                    "object_geometry_refreshes", "object_geometry_deferred_frames",
                )
            }

    summary["equivalence"] = {
        "office0_50f": equivalence(
            args.office_reference,
            args.office_optimized,
            ("predictions", "gmmap_structure", "fused_entities"),
            50,
        ),
        "room0_50f": equivalence(
            args.room_reference,
            args.room_optimized,
            ("predictions", "gmmap_structure", "fused_entities"),
            50,
        ),
        "office0_cached_surface_20f": equivalence(
            args.office_live20,
            args.office_cached,
            ("predictions",),
            20,
        ),
    }
    cached_surface = (
        args.office_cached / "cropformer_inst"
        / "instance_mesh_gmmap_common_surface_20.ply"
    )
    live_surface = (
        args.office_live20 / "cropformer_inst"
        / "instance_mesh_gmmap_common_surface_20.ply"
    )
    summary["surface_protocol"] = {
        "office0_cached_launcher": json.load(
            (args.office_cached / "launcher.resolved.json").open()
        ).get("gmmap_common_surface_cache"),
        "live_output_sha256": digest(live_surface),
        "cached_output_sha256": digest(cached_surface),
        "outputs_byte_identical": digest(live_surface) == digest(cached_surface),
        "note": "Cached labels/colors are discarded; only vertex and face geometry is read.",
    }
    with (args.output / "benchmark_summary.json").open("w") as destination:
        json.dump(summary, destination, indent=2, sort_keys=True)

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), constrained_layout=True)
    for scene, reference_key, optimized_key, axis in (
        ("office0", "office0_reference_50f", "office0_optimized_50f", axes[0]),
        ("room0", "room0_reference_50f", "room0_optimized_50f", axes[1]),
    ):
        axis.plot(summary[reference_key]["latency_per_frame_s"], label="D7 before perf")
        axis.plot(summary[optimized_key]["latency_per_frame_s"], label="optimized")
        axis.set(title=scene, xlabel="selected frame index", ylabel="latency (s)")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.savefig(args.output / "01_latency_curves.png", dpi=180)
    plt.close(figure)

    labels = ["office0 old", "office0 optimized", "room0 old", "room0 optimized"]
    keys = [
        "office0_reference_50f", "office0_optimized_50f",
        "room0_reference_50f", "room0_optimized_50f",
    ]
    figure, axis = plt.subplots(figsize=(10, 5), constrained_layout=True)
    bottom = np.zeros(len(keys))
    for stage in CORE_STAGES:
        metric = stage.replace("_s", "_mean_s")
        values = np.asarray([summary[key][metric] for key in keys])
        axis.bar(labels, values, bottom=bottom, label=stage.replace("_s", ""))
        bottom += values
    axis.set(ylabel="mean seconds per frame", title="Measured stage cost")
    axis.legend(ncol=3)
    axis.tick_params(axis="x", rotation=15)
    figure.savefig(args.output / "02_stage_breakdown.png", dpi=180)
    plt.close(figure)

    detail = summary["office0_optimized_50f"]["detail_mean_s"]
    selected = [
        "structure_timing_projection_setup_us", "structure_timing_raster_us",
        "structure_timing_region_label_us", "timing_association_prediction_us",
        "timing_association_us", "runtime_common_surface_us",
    ]
    figure, axis = plt.subplots(figsize=(10, 4.5), constrained_layout=True)
    axis.barh(
        [key[:-3] if key.endswith("_us") else key for key in selected],
        [detail.get(key, 0.0) for key in selected],
    )
    axis.set(xlabel="mean seconds per frame", title="Optimized internal timing")
    axis.grid(axis="x", alpha=0.25)
    figure.savefig(args.output / "03_internal_timing.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
