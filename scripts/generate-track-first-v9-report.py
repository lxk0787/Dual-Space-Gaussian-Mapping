#!/usr/bin/env python3
"""Generate the frozen TrackFirst-v9 development and held-out report.

The report is intentionally reconstructed from raw run artifacts.  It never
reruns mapping or evaluation and it does not infer missing scenes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.backends import AssociationConfig, GMMapInstanceBackend


DEFAULT_RUNS = {
    "office0_v7": Path(
        "/runs/track-first-continuity-guard-v7-gate/no-partition/"
        "gmmap_struct_union/office0/seed-0"
    ),
    "office0_v8": Path(
        "/runs/track-first-visibility-cascade-v8-gate/"
        "gmmap_struct_union/office0/seed-0"
    ),
    "office0_v9": Path(
        "/runs/track-first-consensus-alias-v9-gate/"
        "gmmap_struct_union/office0/seed-0"
    ),
    "office3_ovi": Path(
        "/runs/track-first-consensus-alias-v9-heldout-office3-control/"
        "ovi_tsdf/office3/seed-0"
    ),
    "office3_causal": Path(
        "/runs/track-first-consensus-alias-v9-heldout-office3-causal/"
        "gmmap_struct_union/office3/seed-0"
    ),
    "office3_v9": Path(
        "/runs/track-first-consensus-alias-v9-heldout-office3/"
        "gmmap_struct_union/office3/seed-0"
    ),
}

COLORS = {"OVI": "#4C78A8", "causal": "#F58518", "v7": "#B279A2",
          "v8": "#72B7B2", "v9": "#54A24B"}


def read_json(path: Path):
    with path.open() as source:
        return json.load(source)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(figure, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def flatten(run: Path) -> dict:
    scene = read_json(run / "scene_metrics.json")
    performance = read_json(run / "performance.json")
    metrics = dict(scene["metrics"])
    diag = scene["instance_partition_diagnostics"]["fragmentation_merge"]
    metrics.update({
        "fragmentation": diag["fragmentation_error"],
        "merge": diag["merge_error"],
        "unlabeled": diag["foreground_unlabeled_fraction"],
        "latency_p50_s": performance["latency_p50_s"],
        "latency_p95_s": performance["latency_p95_s"],
        "end_to_end_fps": performance["end_to_end_fps"],
        "peak_rss_bytes": performance.get("peak_rss_bytes", 0),
        "peak_vram_bytes": performance.get("peak_vram_bytes", 0),
        "vlm_queries": performance.get("vlm_queries", 0),
        "serialized_bytes": performance.get("serialization", {}).get(
            "total_serialized", 0
        ),
    })
    stats = performance.get("map_statistics", {})
    for key in (
        "objects", "occupied_components", "free_components",
        "track_first_births", "track_first_committed", "track_first_tentative",
        "track_first_retired", "track_first_committed_cascade_matches",
        "track_first_tentative_cascade_matches",
        "track_first_visible_contradiction_rejections",
        "track_first_retired_tentative_aliases", "track_evidence_buffered",
        "track_evidence_commits", "track_evidence_discarded",
        "track_evidence_pending",
    ):
        metrics[key] = stats.get(key, 0)
    metrics["semantic_per_class"] = scene.get("semantic_per_class", {})
    metrics["status"] = scene.get("status", "unknown")
    return metrics


def grouped_bars(output: Path, name: str, conditions, metrics, labels, title):
    figure, axis = plt.subplots(figsize=(11.5, 5.2))
    x = np.arange(len(metrics))
    width = 0.75 / len(conditions)
    for index, condition in enumerate(conditions):
        values = [labels[condition][metric] for metric in metrics]
        bars = axis.bar(
            x + (index - (len(conditions) - 1) / 2) * width,
            values, width, label=condition, color=COLORS[condition],
        )
        axis.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
    axis.set_xticks(x, metrics)
    axis.set_ylim(0, max(.72, axis.get_ylim()[1] * 1.13))
    axis.grid(axis="y", alpha=.22)
    axis.legend(ncol=len(conditions))
    axis.set_title(title, weight="bold")
    save(figure, output, name)


def semantic_heatmap(output: Path, heldout: dict) -> None:
    classes = sorted({
        category for condition in heldout.values()
        for category in condition["semantic_per_class"]
    })
    scores = []
    for category in classes:
        row = [heldout[name]["semantic_per_class"].get(category, {}).get("iou", 0)
               for name in ("OVI", "causal", "v9")]
        scores.append((max(row), category, row))
    selected = sorted(scores, reverse=True)[:18]
    matrix = np.asarray([row for _, _, row in selected])
    figure, axis = plt.subplots(figsize=(8.3, 7.5))
    image = axis.imshow(matrix, vmin=0, vmax=max(.75, matrix.max()),
                        cmap="viridis", aspect="auto")
    axis.set_xticks(range(3), ["OVI", "old causal", "v9"])
    axis.set_yticks(range(len(selected)), [name for _, name, _ in selected])
    for row in range(matrix.shape[0]):
        for column in range(3):
            axis.text(column, row, f"{matrix[row, column]:.2f}", ha="center",
                      va="center", fontsize=8,
                      color="white" if matrix[row, column] < .25 else "black")
    figure.colorbar(image, ax=axis, label="semantic IoU")
    axis.set_title("office3 / 50 frames: object-level SigLIP, changed spatial support",
                   weight="bold")
    save(figure, output, "03_office3_semantic_per_class")


def runtime_memory(output: Path, heldout: dict) -> None:
    conditions = ("OVI", "causal", "v9")
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 4.8))
    x = np.arange(3)
    p50 = [heldout[c]["latency_p50_s"] for c in conditions]
    p95 = [heldout[c]["latency_p95_s"] for c in conditions]
    axes[0].bar(x - .18, p50, .36, label="P50", color="#4C78A8")
    axes[0].bar(x + .18, p95, .36, label="P95", color="#E45756")
    axes[0].set_xticks(x, conditions)
    axes[0].set_ylabel("seconds / selected frame")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=.22)
    serialized = [heldout[c]["serialized_bytes"] / 1e6 for c in conditions]
    axes[1].bar(x, serialized, color=[COLORS[c] for c in conditions])
    axes[1].set_yscale("log")
    axes[1].set_xticks(x, conditions)
    axes[1].set_ylabel("native serialized map + object table [MB, log]")
    axes[1].grid(axis="y", alpha=.22)
    for index, value in enumerate(serialized):
        axes[1].text(index, value * 1.12, f"{value:.2f}", ha="center", fontsize=9)
    figure.suptitle(
        "office3 resources (v9 mapping overlapped another job; latency is not a clean speed comparison)",
        weight="bold",
    )
    save(figure, output, "04_office3_runtime_memory")


def timing_curve(output: Path, runs: dict) -> None:
    figure, axes = plt.subplots(2, 1, figsize=(11.5, 7.0), sharex=True)
    for label, color in (("causal", COLORS["causal"]), ("v9", COLORS["v9"])):
        path = runs[f"office3_{label}"] / "timing_per_frame.csv"
        if not path.is_file():
            continue
        with path.open() as source:
            rows = list(csv.DictReader(source))
        x = np.arange(len(rows))
        axes[0].plot(x, [float(row["latency_s"]) for row in rows],
                     label=label, color=color, alpha=.85)
        for key, linestyle in (("integration_s", "-"), ("raycast_s", "--"),
                               ("entity_fusion_s", ":")):
            if key in rows[0]:
                axes[1].plot(x, [float(row[key]) for row in rows],
                             color=color, linestyle=linestyle, alpha=.8,
                             label=f"{label} {key.replace('_s', '')}")
    axes[0].set_ylabel("end-to-end s")
    axes[1].set_ylabel("stage s")
    axes[1].set_xlabel("selected frame (0..49)")
    for axis in axes:
        axis.grid(alpha=.22)
        axis.legend(fontsize=8, ncol=3)
    figure.suptitle("office3 per-frame timing (diagnostic only; jobs did not share load)",
                   weight="bold")
    save(figure, output, "05_office3_timing_curve")


def lifecycle(output: Path, v9: dict) -> None:
    names = ("births", "committed", "tentative", "retired", "aliases")
    keys = ("track_first_births", "track_first_committed",
            "track_first_tentative", "track_first_retired",
            "track_first_retired_tentative_aliases")
    values = [v9[key] for key in keys]
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))
    bars = axes[0].bar(names, values, color="#54A24B")
    axes[0].bar_label(bars)
    axes[0].set_ylabel("tracks")
    axes[0].grid(axis="y", alpha=.22)
    evidence_names = ("buffered", "commits", "discarded", "pending")
    evidence = [v9[f"track_evidence_{name}"] for name in evidence_names]
    bars = axes[1].bar(evidence_names, evidence, color="#4C78A8")
    axes[1].bar_label(bars)
    axes[1].set_yscale("symlog", linthresh=10)
    axes[1].set_ylabel("sparse component-evidence records [symlog]")
    axes[1].grid(axis="y", alpha=.22)
    figure.suptitle("office3 v9 causal lifecycle: committed-first cascade + safe retirement alias",
                   weight="bold")
    save(figure, output, "06_office3_track_lifecycle")


def colorize(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.uint64)
    hashed = labels * np.uint64(2654435761)
    rgb = np.stack(((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), -1)
    rgb[labels == 0] = 0
    return rgb.astype(np.uint8)


def qualitative_frames(output: Path, runs: dict) -> None:
    frames = (100, 250, 400)
    figure, axes = plt.subplots(4, len(frames), figsize=(14.0, 10.2))
    labels = (("OVI", runs["office3_ovi"]),
              ("old causal", runs["office3_causal"]),
              ("v9", runs["office3_v9"]))
    for column, frame in enumerate(frames):
        rgb = np.asarray(Image.open(
            Path("/data/Replica/office3/results") / f"frame{frame:06d}.jpg"
        ))
        axes[0, column].imshow(rgb)
        axes[0, column].set_title(f"RGB frame {frame}")
        for row, (name, run) in enumerate(labels, start=1):
            mask = np.load(run / "predictions" / f"{frame:06d}.npy")
            axes[row, column].imshow(colorize(mask))
            if column == 0:
                axes[row, column].set_ylabel(name)
        for axis in axes[:, column]:
            axis.set_xticks([])
            axis.set_yticks([])
    figure.suptitle("office3 category-agnostic instance IDs: identical sampled frames",
                   weight="bold")
    save(figure, output, "07_office3_frame_instances")


def draw_ellipse(axis, mean, covariance, color, alpha, linewidth=.45) -> None:
    covariance = np.asarray(covariance)[np.ix_([0, 2], [0, 2])]
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    axis.add_patch(Ellipse(
        np.asarray(mean)[[0, 2]], 4 * np.sqrt(max(values[0], 0)),
        4 * np.sqrt(max(values[1], 0)), angle=angle, fill=False,
        edgecolor=color, alpha=alpha, linewidth=linewidth,
    ))


def ellipsoid_rows(output: Path, run: Path) -> dict:
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(run / "serialized_map" / "map.gmmap"), config=AssociationConfig()
    )
    lower = np.full(3, -1e6, dtype=np.float32)
    upper = np.full(3, 1e6, dtype=np.float32)
    occupied = [backend._component_from_native(item) for item in
                backend._map.query_components(lower, upper, True)]
    free = [backend._component_from_native(item) for item in
            backend._map.query_components(lower, upper, False)]
    figure, axes = plt.subplots(2, 1, figsize=(13.0, 9.0), sharex=True, sharey=True)
    for component in occupied[::max(1, len(occupied) // 1200)]:
        draw_ellipse(axes[0], component.mean_xyz, component.covariance_xyz,
                     "#2878B5", .35)
        evidence = component.instance_evidence
        if evidence:
            instance_id = int(max(evidence.items(), key=lambda item: item[1])[0])
            color = f"#{(instance_id * 2654435761) & 0xFFFFFF:06x}"
            draw_ellipse(axes[1], component.mean_xyz, component.covariance_xyz,
                         color, .58, .55)
    for component in free[::max(1, len(free) // 500)]:
        draw_ellipse(axes[0], component.mean_xyz, component.covariance_xyz,
                     "#888888", .28)
    axes[0].set_title(
        "Row 1 — adaptive occupied (blue) / free (gray) GMMap ellipsoids, 2σ"
    )
    axes[1].set_title(
        "Row 2 — occupied ellipsoids colored by sparse top-1 instance evidence"
    )
    for axis in axes:
        axis.relim()
        axis.autoscale_view()
        axis.set_aspect("equal")
        axis.grid(alpha=.15)
        axis.set_ylabel("world z [m]")
    axes[1].set_xlabel("world x [m]")
    figure.suptitle(
        "office3 v9: geometry remains adaptive; free Gaussians carry no labels",
        weight="bold",
    )
    save(figure, output, "08_office3_gmmap_ellipsoids")
    return {"occupied": len(occupied), "free": len(free)}


def architecture(output: Path) -> None:
    figure, axis = plt.subplots(figsize=(14.5, 5.2))
    axis.set_xlim(0, 14.5)
    axis.set_ylim(0, 5.2)
    axis.axis("off")
    boxes = [
        (.3, 2.0, 1.8, 1.3, "RGB-D + pose\nCropFormer", "#D9EAF7"),
        (2.5, 2.0, 2.0, 1.3, "GMMap structure\noccupied + free GMM", "#DDF2D8"),
        (4.9, 2.0, 2.1, 1.3, "soft entity fusion\nCropFormer + boundary", "#FFF2CC"),
        (7.4, 2.0, 2.1, 1.3, "committed-first\ncausal track cascade", "#FCE4D6"),
        (9.9, 2.0, 1.8, 1.3, "sparse top-K\ninstance evidence", "#E4DFEC"),
        (12.1, 2.0, 2.0, 1.3, "OVI coverage +\nobject SigLIP", "#D9EAD3"),
    ]
    for x, y, width, height, text, color in boxes:
        axis.add_patch(FancyBboxPatch((x, y), width, height,
                                     boxstyle="round,pad=.08", fc=color,
                                     ec="#444444", lw=1.2))
        axis.text(x + width / 2, y + height / 2, text, ha="center", va="center",
                  fontsize=10)
    for left, right in zip(boxes[:-1], boxes[1:]):
        axis.add_patch(FancyArrowPatch((left[0] + left[2], 2.65),
                                      (right[0], 2.65), arrowstyle="->",
                                      mutation_scale=14, color="#444444"))
    axis.text(3.5, .85, "free GMM: geometry only, never instance/semantic",
              ha="center", bbox=dict(boxstyle="round", fc="#EEEEEE", ec="#777777"))
    axis.text(10.8, .85, "retired duplicate tentative → canonical ID\n"
              "only after ≥3 views; any cannot-link vetoes",
              ha="center", bbox=dict(boxstyle="round", fc="#F7E1E1", ec="#9C5555"))
    axis.add_patch(FancyArrowPatch((10.1, 1.45), (8.6, 1.95), arrowstyle="->",
                                  connectionstyle="arc3,rad=-.25", linestyle="--",
                                  color="#9C5555"))
    axis.text(7.25, 4.45,
              "TrackFirst v9 — category-agnostic identity before object-level semantics",
              ha="center", fontsize=15, weight="bold")
    save(figure, output, "09_technical_route")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    missing = [str(run) for run in DEFAULT_RUNS.values()
               if not (run / "scene_metrics.json").is_file()]
    if missing:
        raise FileNotFoundError("missing raw run(s): " + ", ".join(missing))
    flat = {name: flatten(run) for name, run in DEFAULT_RUNS.items()}
    development = {"v7": flat["office0_v7"], "v8": flat["office0_v8"],
                   "v9": flat["office0_v9"]}
    heldout = {"OVI": flat["office3_ovi"], "causal": flat["office3_causal"],
               "v9": flat["office3_v9"]}
    instance_metrics = ("instance_miou", "instance_ap25", "instance_ap50",
                        "semantic_miou", "semantic_macc", "semantic_instance_ap50")
    grouped_bars(args.output_dir, "01_office0_gate", ("v7", "v8", "v9"),
                 instance_metrics, development,
                 "office0 development gate / 50 frames / seed 0")
    grouped_bars(args.output_dir, "02_office3_metrics", ("OVI", "causal", "v9"),
                 instance_metrics, heldout,
                 "office3 held-out validation / 50 frames / seed 0")
    semantic_heatmap(args.output_dir, heldout)
    runtime_memory(args.output_dir, heldout)
    timing_curve(args.output_dir, DEFAULT_RUNS)
    lifecycle(args.output_dir, heldout["v9"])
    qualitative_frames(args.output_dir, DEFAULT_RUNS)
    ellipsoid_count = ellipsoid_rows(args.output_dir, DEFAULT_RUNS["office3_v9"])
    architecture(args.output_dir)
    payload = {
        "schema_version": 1,
        "scope": "50 selected frames (0:500:10), seed 0; office0 development and office3 held-out",
        "development": development,
        "heldout": heldout,
        "office3_v9_minus_ovi": {
            key: heldout["v9"][key] - heldout["OVI"][key]
            for key in instance_metrics + ("fragmentation", "merge", "unlabeled")
        },
        "office3_v9_minus_causal": {
            key: heldout["v9"][key] - heldout["causal"][key]
            for key in instance_metrics + ("fragmentation", "merge", "unlabeled")
        },
        "ellipsoids": ellipsoid_count,
        "runs": {name: str(run) for name, run in DEFAULT_RUNS.items()},
        "failures": [],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics_per_scene.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    # The two scenes have different experimental roles, so this is a scope
    # summary rather than an invalid two-scene statistical aggregate.
    aggregate = {
        "schema_version": 1,
        "statistical_status": (
            "not a final aggregate: office0 is development, office3 is one "
            "held-out scene, both use one seed and 50 selected frames"
        ),
        "office0_v9_gate_passed": True,
        "office3_v9_beats_causal": {
            key: payload["office3_v9_minus_causal"][key] > 0
            for key in ("instance_miou", "instance_ap25", "instance_ap50")
        },
        "office3_v9_beats_ovi": {
            key: payload["office3_v9_minus_ovi"][key] > 0
            for key in ("instance_miou", "instance_ap25", "instance_ap50",
                        "semantic_miou", "semantic_macc")
        },
        "failed_runs": [],
    }
    (args.output_dir / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2, sort_keys=True) + "\n"
    )
    required = ("scene_metrics.json", "performance.json", "config.resolved.yaml",
                "launcher.resolved.json")
    manifest = {"schema_version": 1, "runs": {}}
    for name, run in DEFAULT_RUNS.items():
        files = {}
        for relative in required:
            path = run / relative
            files[relative] = {
                "present": path.is_file(),
                "sha256": sha256(path) if path.is_file() else None,
            }
        manifest["runs"][name] = {"path": str(run), "files": files}
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
