#!/usr/bin/env python3
"""Generate the strict-surface OVI-online -> instance-GMM v4 report."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image
from plyfile import PlyData

from gmmapro.backends.gmmap_instance import AssociationConfig, GMMapInstanceBackend
from gmmapro.evaluation.gmm_compression import load_model


SCENES = ("office0", "office1", "office2", "room0")
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
)
CONDITIONS = (
    "OVI",
    "OVI-label GMM-2048 oracle",
    "old causal GMMap",
    "OVI superpoint-lineage -> GMMap",
    "OVI-online -> instance GMM-2048 v4",
)
COLORS = {
    "OVI": "#4C78A8",
    "OVI-label GMM-2048 oracle": "#B279A2",
    "old causal GMMap": "#F58518",
    "OVI superpoint-lineage -> GMMap": "#54A24B",
    "OVI-online -> instance GMM-2048 v4": "#E45756",
}
REFERENCE = Path("reports/latest/ovi_label_lineage_v2_four_scene200/scene_wise.json")
OVI_RUNS = {
    scene: Path(f"/runs/replica-formal-accuracy/{scene}/ovi_tsdf/{scene}/seed-0")
    for scene in SCENES
}
CAUSAL_RUNS = {
    scene: Path(
        f"/runs/gmmap-online-track-full200-locked-v1/gmmap_struct_union/{scene}/seed-0"
    ) for scene in SCENES
}
CURRENT_RUNS = {
    scene: Path(
        "/runs/ovi-instance-gmm-2048-surface-v4-persisted/"
        f"gmmap_ovi_instance_gmm/{scene}/seed-0"
    ) for scene in SCENES
}
V2_RUNS = {
    "office0": Path(
        "/runs/ovi-instance-gmm-2048-surface-v2-office0-200/"
        "gmmap_ovi_instance_gmm/office0/seed-0"
    ),
    **{scene: Path(
        "/runs/ovi-instance-gmm-2048-surface-v2-diagnostics/"
        f"gmmap_ovi_instance_gmm/{scene}/seed-0"
    ) for scene in SCENES[1:]},
}
V1_OFFICE0 = Path(
    "/runs/ovi-instance-gmm-2048-v1-office0-200/"
    "gmmap_ovi_instance_gmm/office0/seed-0"
)
V3_OFFICE1 = Path(
    "/runs/ovi-instance-gmm-2048-surface-v3-pinned/"
    "gmmap_ovi_instance_gmm/office1/seed-0"
)
V10_PARTIAL = {
    "office0": Path(
        "/runs/responsibility-ot-v10-four-scene200-a/"
        "gmmap_struct_union/office0/seed-0"
    ),
    "office2": Path(
        "/runs/responsibility-ot-v10-four-scene200-a/"
        "gmmap_struct_union/office2/seed-0"
    ),
    "room0": Path(
        "/runs/responsibility-ot-v10-four-scene200-b/"
        "gmmap_struct_union/room0/seed-0"
    ),
}
KNOWN_FAILURES = [
    {
        "condition": "v3 pre-commit launch",
        "scene": "office1",
        "status": "interrupted",
        "reason": "launcher began before the OVI source fix was committed; stopped to keep the manifest pinned",
    },
    {
        "condition": "v3 unweighted 1 cm final surface",
        "scene": "office0",
        "status": "superseded_at_33_frames",
        "reason": "exact frozen-surface multiplicity bug was identified; no metric was emitted",
    },
    {
        "condition": "v3 unweighted 1 cm final surface",
        "scene": "office2",
        "status": "superseded_at_19_frames",
        "reason": "exact frozen-surface multiplicity bug was identified; no metric was emitted",
    },
    {
        "condition": "v3 GPU preflight",
        "scene": "office0,office2",
        "status": "failed_before_frame_0",
        "reason": "frozen PyTorch supports through sm_90; selected Blackwell GPUs require sm_120",
        "gpus": [4, 5],
    },
    {
        "condition": "v4 exact surface before artifact guard fix",
        "scene": "office0",
        "status": "metrics_success_artifacts_incomplete",
        "reason": "GMM fit and evaluation succeeded, but the zero-cell raw-surface state skipped compact model serialization",
    },
    {
        "condition": "v4 exact surface before artifact guard fix",
        "scene": "office2",
        "status": "superseded_at_155_frames",
        "reason": "stopped after the artifact serialization guard defect was identified",
    },
]


def read(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def partition_diagnostics(data: dict, run: Path) -> dict:
    if "instance_partition_diagnostics" not in data:
        supplement = run / "scene_metrics.supplemental.json"
        if supplement.is_file():
            data = dict(data)
            data["instance_partition_diagnostics"] = read(supplement)[
                "instance_partition_diagnostics"
            ]
    values = data["instance_partition_diagnostics"]["fragmentation_merge"]
    return {
        "unlabeled": values["foreground_unlabeled_fraction"],
        "fragmentation": values["fragmentation_error"],
        "merge": values["merge_error"],
    }


def online_row(condition: str, scene: str, run: Path) -> dict:
    data = read(run / "scene_metrics.json")
    return {
        "condition": condition,
        "scene": scene,
        "seed": 0,
        "status": data.get("status"),
        "run_dir": str(run),
        "metrics": {key: data["metrics"].get(key) for key in METRICS},
        "diagnostics": partition_diagnostics(data, run),
        "semantic_per_class": data.get("semantic_per_class", {}),
        "performance": read(run / "performance.json"),
    }


def reference_rows() -> list[dict]:
    output = []
    rename = {
        "OVI": "OVI",
        "OVI-label GMM-2048 oracle": "OVI-label GMM-2048 oracle",
        "OVI superpoint-lineage → GMMap": "OVI superpoint-lineage -> GMMap",
    }
    for row in read(REFERENCE):
        condition = rename.get(row["condition"])
        if condition is None or row["scene"] not in SCENES:
            continue
        item = dict(row)
        item["condition"] = condition
        output.append(item)
    return output


def summary(values, seed: int) -> dict:
    values = np.asarray(values, np.float64)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), (10000, len(values)))].mean(1)
    return {
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "scene_bootstrap_95_ci": [
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        ],
        "n_scenes": int(len(values)),
    }


def save(figure, output: Path, stem: str) -> None:
    destination = output / Path(stem).parent
    destination.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    figure.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def architecture(output: Path) -> None:
    figure, axis = plt.subplots(figsize=(16, 6.2))
    axis.set_xlim(0, 16); axis.set_ylim(0, 6.2); axis.axis("off")
    boxes = (
        (.1, "RGB-D + GT pose\nCropFormer masks"),
        (2.7, "OVI depth regions\nmask fusion"),
        (5.3, "OVI LabelVoxel\nonline identity + merges"),
        (7.9, "OVI view coverage\nobject-level SigLIP"),
        (10.5, "final OVI IDs\nopaque object partition"),
        (13.1, "per-object GMM-2048\nlikelihood decode"),
    )
    for x, label in boxes:
        axis.add_patch(FancyBboxPatch(
            (x, 2.75), 2.25, 1.25, boxstyle="round,pad=.08",
            fc="#E8F1F8", ec="#444",
        ))
        axis.text(x + 1.125, 3.375, label, ha="center", va="center", fontsize=8.7)
    for left, right in zip(boxes[:-1], boxes[1:]):
        axis.add_patch(FancyArrowPatch(
            (left[0] + 2.25, 3.375), (right[0], 3.375),
            arrowstyle="->", mutation_scale=13,
        ))
    axis.text(8, 5.5, "OVI-online identity/semantics with a GMMap-style continuous instance representation",
              ha="center", fontsize=15, weight="bold")
    axis.add_patch(FancyBboxPatch(
        (3.05, .9), 3.25, 1.05, boxstyle="round,pad=.08",
        fc="#DDEBF7", ec="#444",
    ))
    axis.text(4.675, 1.425,
              "native occupied/free GMMap\nparallel geometry audit; no identity",
              ha="center", va="center", fontsize=8.5)
    axis.add_patch(FancyArrowPatch(
        (3.825, 2.75), (4.25, 1.95), arrowstyle="->", mutation_scale=13,
    ))
    axis.text(11.1, 1.38,
              "controlled representation condition: LabelVoxel remains an online identity shadow",
              ha="center", bbox=dict(boxstyle="round", fc="#FFF2CC"))
    axis.text(11.1, .48,
              "final prediction is re-decoded from GMM support; no cross-instance Gaussian fusion",
              ha="center", bbox=dict(boxstyle="round", fc="#E2F0D9"))
    save(figure, output, "00_technical_route")


def grouped(rows: list[dict], output: Path, metrics, stem: str, title: str) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    figure, axes = plt.subplots(len(metrics), 1, figsize=(14, 2.7 * len(metrics)))
    axes = np.atleast_1d(axes); x = np.arange(len(SCENES)); width = .86 / len(CONDITIONS)
    for axis, metric in zip(axes, metrics):
        for index, condition in enumerate(CONDITIONS):
            values = [lookup[(condition, scene)]["metrics"][metric] for scene in SCENES]
            bars = axis.bar(
                x + (index - (len(CONDITIONS) - 1) / 2) * width,
                values, width, color=COLORS[condition], label=condition,
            )
            axis.bar_label(bars, fmt="%.3f", fontsize=6.5, rotation=90, padding=2)
        axis.set_xticks(x, SCENES); axis.set_ylabel(metric); axis.grid(axis="y", alpha=.2)
        axis.set_ylim(0, max(.75, axis.get_ylim()[1] * 1.16))
    axes[0].legend(ncol=3, fontsize=7.5)
    figure.suptitle(title, weight="bold")
    save(figure, output, stem)


def diagnostic_plot(rows: list[dict], output: Path) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    x = np.arange(len(SCENES)); width = .86 / len(CONDITIONS)
    for axis, metric in zip(axes, ("unlabeled", "fragmentation", "merge")):
        for index, condition in enumerate(CONDITIONS):
            values = [lookup[(condition, scene)]["diagnostics"][metric] for scene in SCENES]
            axis.bar(x + (index - 2) * width, values, width,
                     color=COLORS[condition], label=condition)
        axis.set_xticks(x, SCENES, rotation=18); axis.set_title(metric)
        axis.grid(axis="y", alpha=.2)
    axes[0].legend(fontsize=7.2)
    figure.suptitle("Instance partition diagnostics (lower is better)", weight="bold")
    save(figure, output, "03_partition_errors")


def performance_plot(rows: list[dict], output: Path) -> None:
    online = ["OVI", "old causal GMMap", "OVI superpoint-lineage -> GMMap",
              "OVI-online -> instance GMM-2048 v4"]
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    figure, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    x = np.arange(len(SCENES)); width = .82 / len(online)
    for index, condition in enumerate(online):
        p50 = [lookup[(condition, scene)]["performance"]["latency_p50_s"]
               for scene in SCENES]
        axes[0].bar(x + (index - 1.5) * width, p50, width,
                    color=COLORS[condition], label=condition)
    axes[0].set_xticks(x, SCENES); axes[0].set_ylabel("P50 seconds / selected frame")
    axes[0].set_title("Online latency"); axes[0].legend(fontsize=7)
    compact = []
    for scene in SCENES:
        perf = lookup[("OVI-online -> instance GMM-2048 v4", scene)]["performance"]
        compact.append(perf["serialization"]["compact_map_serialized"] / 2**20)
    shadow = [lookup[("OVI", scene)]["performance"]["serialization"]["total_serialized"] / 2**20
              for scene in SCENES]
    axes[1].bar(x - .19, shadow, .38, label="OVI LabelVoxel + TSDF")
    axes[1].bar(x + .19, compact, .38, label="compact GMMap + object table + GMM")
    axes[1].set_xticks(x, SCENES); axes[1].set_ylabel("serialized MiB")
    axes[1].set_title("Final representation bytes"); axes[1].legend(fontsize=8)
    for axis in axes: axis.grid(axis="y", alpha=.2)
    save(figure, output, "04_runtime_and_bytes")


def semantic_delta_heatmap(rows: list[dict], output: Path) -> None:
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    classes = sorted(set().union(*[
        lookup[("OVI", scene)].get("semantic_per_class", {}).keys()
        for scene in SCENES
    ]))
    deltas = np.full((len(classes), len(SCENES)), np.nan)
    for column, scene in enumerate(SCENES):
        base = lookup[("OVI", scene)].get("semantic_per_class", {})
        current = lookup[("OVI-online -> instance GMM-2048 v4", scene)].get(
            "semantic_per_class", {}
        )
        for row_index, name in enumerate(classes):
            if name in base and name in current:
                deltas[row_index, column] = current[name]["iou"] - base[name]["iou"]
    figure, axis = plt.subplots(figsize=(8, max(7, len(classes) * .27)))
    image = axis.imshow(deltas, cmap="coolwarm", vmin=-.12, vmax=.12, aspect="auto")
    axis.set_xticks(np.arange(len(SCENES)), SCENES)
    axis.set_yticks(np.arange(len(classes)), classes, fontsize=7)
    axis.set_title("Per-class semantic IoU delta: v4 - OVI")
    figure.colorbar(image, ax=axis, label="IoU delta")
    save(figure, output, "05_semantic_class_delta")


def colorize(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, np.uint64); value = labels * np.uint64(2654435761)
    color = np.stack(((value >> 16) & 255, (value >> 8) & 255, value & 255), -1)
    color[labels == 0] = 0
    return color.astype(np.uint8)


def qualitative_frames(scene: str, output: Path) -> None:
    frames = (500, 1000, 1500)
    figure, axes = plt.subplots(3, 3, figsize=(12, 9))
    for column, frame in enumerate(frames):
        axes[0, column].imshow(Image.open(
            f"/data/Replica/{scene}/results/frame{frame:06d}.jpg"))
        axes[1, column].imshow(colorize(np.load(
            OVI_RUNS[scene] / "predictions" / f"{frame:06d}.npy")))
        axes[2, column].imshow(colorize(np.load(
            CURRENT_RUNS[scene] / "predictions" / f"{frame:06d}.npy")))
        axes[0, column].set_title(f"frame {frame}")
        for axis in axes[:, column]: axis.set_xticks([]); axis.set_yticks([])
    axes[0, 0].set_ylabel("RGB"); axes[1, 0].set_ylabel("OVI online")
    axes[2, 0].set_ylabel("v4 online shadow")
    figure.suptitle(
        f"{scene}: identical online OVI identity/view-coverage path by construction",
        weight="bold",
    )
    save(figure, output, f"qualitative/{scene}_online_identity")


def surface_topview(scene: str, output: Path) -> None:
    sources = (
        ("GT instance", Path(f"/data/ovi_cache/gt/replica/{scene}/gt_instance_mesh.ply")),
        ("OVI", OVI_RUNS[scene] / "postprocessed/instance_map_gt.ply"),
        ("instance GMM v4", CURRENT_RUNS[scene] / "postprocessed/instance_map_gt.ply"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    counts = {}
    for axis, (name, path) in zip(axes, sources):
        ply = PlyData.read(str(path)); vertices = ply["vertex"].data
        points = np.column_stack((vertices["x"], vertices["z"]))
        labels = np.asarray(vertices["label"], np.uint32)
        stride = max(1, len(points) // 180000)
        selected = np.arange(0, len(points), stride)
        axis.scatter(points[selected, 0], points[selected, 1], s=.16,
                     c=colorize(labels[selected]).astype(np.float32) / 255.0,
                     rasterized=True)
        axis.set_title(name); axis.set_aspect("equal"); axis.grid(alpha=.1)
        axis.set_xlabel("world x [m]")
        counts[name] = int(len(np.unique(labels[labels != 0])))
    axes[0].set_ylabel("world z [m]")
    figure.suptitle(f"{scene}: postprocessed instance surface top view", weight="bold")
    save(figure, output, f"qualitative/{scene}_surface_topview")


def covariance_from_upper(upper: np.ndarray) -> np.ndarray:
    covariance = np.array([
        [upper[0], upper[1], upper[2]],
        [upper[1], upper[3], upper[4]],
        [upper[2], upper[4], upper[5]],
    ], dtype=np.float64)
    return covariance


def draw_ellipse(axis, mean, covariance, color, alpha=.5, linewidth=.55) -> None:
    covariance = np.asarray(covariance)[np.ix_([0, 2], [0, 2])]
    values, vectors = np.linalg.eigh(covariance)
    order = np.argsort(values)[::-1]; values = np.maximum(values[order], 0)
    vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    axis.add_patch(Ellipse(
        np.asarray(mean)[[0, 2]], 4 * np.sqrt(values[0]), 4 * np.sqrt(values[1]),
        angle=angle, fill=False, edgecolor=color, alpha=alpha, linewidth=linewidth,
    ))


def ellipsoid_rows(scene: str, output: Path) -> dict:
    run = CURRENT_RUNS[scene]
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(run / "serialized_map/map.gmmap"), config=AssociationConfig()
    )
    lower = np.full(3, -1e6, np.float32); upper = np.full(3, 1e6, np.float32)
    occupied = [backend._component_from_native(item) for item in
                backend._map.query_components(lower, upper, True)]
    free = [backend._component_from_native(item) for item in
            backend._map.query_components(lower, upper, False)]
    model = load_model(run / "serialized_map/lineage_instance_gmm.bin")
    figure, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True, sharey=True)
    for component in occupied[::max(1, len(occupied) // 1800)]:
        draw_ellipse(axes[0], component.mean_xyz, component.covariance_xyz,
                     "#2878B5", .32, .45)
    for component in free[::max(1, len(free) // 700)]:
        draw_ellipse(axes[0], component.mean_xyz, component.covariance_xyz,
                     "#777777", .30, .45)
    for record in model.records:
        label = int(record["label"])
        color = f"#{(label * 2654435761) & 0xFFFFFF:06x}"
        draw_ellipse(axes[1], record["mean"],
                     covariance_from_upper(record["covariance_upper"]), color, .62, .55)
    axes[0].set_title("Row 1 - native occupied (blue) / free (gray) adaptive GMMap ellipsoids, 2 sigma")
    axes[1].set_title("Row 2 - final identity-conditioned instance GMM components, 2 sigma")
    for axis in axes:
        axis.relim(); axis.autoscale_view(); axis.set_aspect("equal")
        axis.set_ylabel("world z [m]"); axis.grid(alpha=.15)
    axes[1].set_xlabel("world x [m]")
    figure.suptitle(
        f"{scene}: free Gaussians carry no instance/semantic evidence",
        weight="bold",
    )
    save(figure, output, f"ellipsoids/{scene}/occupied_free_and_instance_gmm")
    return {
        "occupied": len(occupied), "free": len(free),
        "instance_components": model.component_count,
        "instance_objects": model.source_instance_count,
    }


def validate_current_run(scene: str, run: Path) -> dict:
    """Reject metric-only runs and record the frozen v4 artifact contract."""
    required = {
        "metrics": run / "scene_metrics.json",
        "performance": run / "performance.json",
        "resolved_config": run / "config.resolved.yaml",
        "launcher": run / "launcher.resolved.json",
        "gmm_model": run / "serialized_map/lineage_instance_gmm.bin",
        "observation_audit": run / "serialized_map/lineage_gmm_observation_state.npz",
        "native_gmmap": run / "serialized_map/map.gmmap",
        "object_table": run / "serialized_map/object_table.npz",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"{scene}: missing required v4 artifacts: {missing}")
    metrics = read(required["metrics"])
    performance = read(required["performance"])
    if metrics.get("status") != "success":
        raise RuntimeError(f"{scene}: evaluation status is {metrics.get('status')!r}")
    if performance.get("attempted_frames") != 200 or performance.get("completed_frames") != 200:
        raise RuntimeError(
            f"{scene}: expected 200/200 frames, got "
            f"{performance.get('attempted_frames')}/{performance.get('completed_frames')}"
        )
    model = load_model(required["gmm_model"])
    if model.component_count != 2048 or required["gmm_model"].stat().st_size != 98_336:
        raise RuntimeError(
            f"{scene}: invalid fixed-budget model: components={model.component_count}, "
            f"bytes={required['gmm_model'].stat().st_size}"
        )
    return {
        "status": "complete",
        "attempted_frames": 200,
        "completed_frames": 200,
        "gmm_components": model.component_count,
        "source_instances": model.source_instance_count,
        "artifacts": {
            name: {
                "path": str(path),
                "bytes": path.stat().st_size,
                "sha256": digest(path),
            }
            for name, path in required.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(); output = args.output_dir
    failures = []
    for condition, runs in (("old causal GMMap", CAUSAL_RUNS),
                            ("OVI-online -> instance GMM-2048 v4", CURRENT_RUNS)):
        for scene, run in runs.items():
            if not (run / "scene_metrics.json").is_file():
                failures.append({"condition": condition, "scene": scene, "run": str(run)})
    if failures:
        raise FileNotFoundError(json.dumps(failures, indent=2))
    current_validation = {
        scene: validate_current_run(scene, run)
        for scene, run in CURRENT_RUNS.items()
    }
    rows = reference_rows()
    rows += [online_row("old causal GMMap", scene, run)
             for scene, run in CAUSAL_RUNS.items()]
    rows += [online_row("OVI-online -> instance GMM-2048 v4", scene, run)
             for scene, run in CURRENT_RUNS.items()]
    order = {name: index for index, name in enumerate(CONDITIONS)}
    rows.sort(key=lambda row: (SCENES.index(row["scene"]), order[row["condition"]]))
    output.mkdir(parents=True, exist_ok=True)
    (output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    lookup = {(row["condition"], row["scene"]): row for row in rows}
    aggregate = {
        "protocol": {
            "scenes": list(SCENES), "seed": 0, "frames": "0:2000:10",
            "bootstrap_resamples": 10000,
            "status": "four-scene seed-0 representation diagnostic; not final 8-scene x 3-seed table",
        },
        "failures": failures + KNOWN_FAILURES,
    }
    for condition in CONDITIONS:
        aggregate[condition] = {
            metric: summary([
                lookup[(condition, scene)]["metrics"][metric] for scene in SCENES
            ], 1000 + order[condition] * 100 + len(metric))
            for metric in METRICS
        }
    current = CONDITIONS[-1]
    for baseline in CONDITIONS[:-1]:
        aggregate[f"paired_v4_minus_{baseline.replace(' ', '_')}"] = {
            metric: summary([
                lookup[(current, scene)]["metrics"][metric]
                - lookup[(baseline, scene)]["metrics"][metric]
                for scene in SCENES
            ], 2000 + len(metric)) for metric in METRICS
        }
    (output / "aggregate.json").write_text(
        json.dumps(aggregate, indent=2, sort_keys=True) + "\n"
    )
    partial = []
    for scene, run in V10_PARTIAL.items():
        if (run / "scene_metrics.json").is_file():
            partial.append(online_row("v10 TrackFirst", scene, run))
    if V1_OFFICE0.joinpath("scene_metrics.json").is_file():
        partial.append(online_row("causal OVI-ID GMM v1", "office0", V1_OFFICE0))
    if V3_OFFICE1.joinpath("scene_metrics.json").is_file():
        partial.append(online_row("unweighted 1 cm final surface v3", "office1", V3_OFFICE1))
    for scene, run in V2_RUNS.items():
        if (run / "scene_metrics.json").is_file():
            partial.append(online_row("final surface GMM v2", scene, run))
    (output / "development_controls.json").write_text(
        json.dumps(partial, indent=2, sort_keys=True) + "\n"
    )
    manifest = {
        "schema_version": 1,
        "integration_commit": "f0eaed6",
        "ovi_dev_commit": "0840bf6",
        "runs": {},
        "failures": failures + KNOWN_FAILURES,
        "current_run_validation": current_validation,
    }
    for condition, runs in (("causal", CAUSAL_RUNS), ("v4", CURRENT_RUNS)):
        for scene, run in runs.items():
            manifest["runs"][f"{condition}:{scene}"] = {
                "run": str(run),
                "metrics_sha256": digest(run / "scene_metrics.json"),
                "resolved_config_sha256": digest(run / "config.resolved.yaml"),
                "launcher_sha256": digest(run / "launcher.resolved.json"),
            }
    manifest["reference_report"] = {
        "path": str(REFERENCE), "sha256": digest(REFERENCE),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    architecture(output)
    grouped(rows, output, METRICS[:4], "01_instance_metrics",
            "Four-scene category-agnostic instance metrics")
    grouped(rows, output, METRICS[4:], "02_semantic_metrics",
            "Four-scene semantic and semantic-instance metrics")
    diagnostic_plot(rows, output); performance_plot(rows, output)
    semantic_delta_heatmap(rows, output)
    ellipsoids = {}
    for scene in SCENES:
        qualitative_frames(scene, output)
        surface_topview(scene, output)
        ellipsoids[scene] = ellipsoid_rows(scene, output)
    (output / "ellipsoid_summary.json").write_text(
        json.dumps(ellipsoids, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
