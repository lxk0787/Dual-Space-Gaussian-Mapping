#!/usr/bin/env python3
"""Generate the audited KITTI-360 v18 outdoor instance development report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Ellipse
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, "/data/external/kitti360Scripts")

from gmmapro.evaluation.gmm_compression import (  # noqa: E402
    fragmentation_merge_diagnostics,
)
from gmmapro.evaluation.instance_partition import instance_iou_matrix  # noqa: E402
from gmmapro.evaluation.kitti360 import (
    discover_windows,
    read_window_points,
)  # noqa: E402


V17 = Path("/runs/kitti360-v17-dev/frozen-seq0000/seq0000/seed-0")
SEMANTIC = Path("/runs/kitti360-v17-dev/semantic-ablation-v1/strong/seq0000/seed-0")
CROP_TRACK = Path("/runs/kitti360-v17-dev/causal-track-core-v1/summary.json")
LINEAR = Path("/runs/kitti360-v17-dev/reprojection-track-v1/summary.json")
SAM_CACHE = Path("/runs/kitti360-v18-dev/sam2-entity-selected")
SAM_GEOMETRY = Path("/runs/kitti360-v18-dev/sam2-track-geometry-v2")
SAM_RESCUE = Path("/runs/kitti360-v18-dev/sam2-track-projection-rescue-v2")
SAM_MERGE = Path("/runs/kitti360-v18-dev/sam2-track-fragment-merge-v1")
BASELINES = ROOT / "reports/latest/outdoor_kitti360_seq0000_baselines/aggregate.json"
THING = (11, 26)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports/latest/outdoor_kitti360_v18_instance_dev",
    )
    return parser.parse_args()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def prediction_directory(root: Path, row: dict) -> Path:
    return root / (
        f"track-r{row['tracker_support_radius_m']:g}"
        f"_a{row['tracker_minimum_affinity']:g}"
        f"_p{row['projection_affinity_weight']:g}"
        f"_o{row['minimum_projection_overlap']:g}"
    )


def mask_ids_for_scored_classes(directory: Path, stem: str) -> np.ndarray:
    predicted = np.load(directory / f"{stem}.npy").astype(np.uint32)
    labels = [
        int(line.split()[0])
        for line in (directory / f"{stem}.txt").read_text().splitlines()
        if line.strip()
    ]
    keep = np.asarray(
        [index + 1 for index, label in enumerate(labels) if label in THING], np.uint32
    )
    return np.where(np.isin(predicted, keep), predicted, 0).astype(np.uint32)


def diagnostics(gt: dict, predicted: np.ndarray) -> dict:
    truth = np.where(np.isin(gt["semantic"], THING), gt["instance"], 0).astype(
        np.uint32
    )
    gt_ids, pred_ids, matrix = instance_iou_matrix(
        truth, predicted, minimum_region_vertices=10
    )
    matched = np.zeros(len(gt_ids), np.float64)
    if matrix.size:
        rows, columns = linear_sum_assignment(-matrix)
        matched[rows] = matrix[rows, columns]
    return {
        "instance_miou": float(np.mean(matched)) if len(matched) else 0.0,
        "num_gt_instances": int(len(gt_ids)),
        "num_predicted_instances": int(len(pred_ids)),
        **fragmentation_merge_diagnostics(truth, predicted),
    }


def macro(rows: dict) -> dict:
    keys = (
        "instance_miou",
        "foreground_unlabeled_fraction",
        "fragmentation_error",
        "merge_error",
    )
    return {key: float(np.mean([row[key] for row in rows.values()])) for key in keys}


def save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=190, bbox_inches="tight")
    plt.close(fig)


def scatter(axis, xyz, values, title, maximum=180_000):
    step = max(1, len(xyz) // maximum)
    values = np.asarray(values)[::step].astype(np.uint64)
    color = np.where(values > 0, ((values * 2654435761) % 251) + 1, 0)
    axis.scatter(
        xyz[::step, 0],
        xyz[::step, 1],
        c=color,
        cmap="turbo",
        s=0.3,
        vmin=0,
        vmax=252,
        rasterized=True,
    )
    axis.set_title(title)
    axis.set_xlabel("world x [m]")
    axis.set_ylabel("world y [m]")
    axis.set_aspect("equal", adjustable="box")


def official(row: dict) -> dict:
    return {
        **{key: row[key] for key in ("ap", "ap25", "ap50")},
        "classes": row["classes"],
    }


def lifecycle(track_stats: dict) -> dict:
    return {
        key: track_stats[key]
        for key in (
            "births",
            "matches",
            "rejections",
            "tracks_total",
            "tracks_retained",
        )
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    windows = tuple(
        window
        for window in discover_windows(Path("/data/datasets/kitti360"), 0, "train")
        if window.kind == "static"
        and window.end_frame >= 22
        and window.start_frame <= 1056
        and len(read_window_points(window.path)["xyz"]) > 0
    )
    v17_official = load(
        V17
        / "official_predictions/gmmap/instance/static/eval/resultInstanceLevelSemanticLabeling.json"
    )["averages"]
    geometry_summary = load(SAM_GEOMETRY / "summary.json")
    rescue_summary = load(SAM_RESCUE / "summary.json")
    merge_summary = load(SAM_MERGE / "summary.json")
    geometry_row, rescue_row = geometry_summary["rows"][0], rescue_summary["rows"][0]
    merge_row = max(merge_summary["rows"], key=lambda row: (row["ap50"], row["ap25"]))
    methods = {
        "v17_query_scale": {
            "display": "v17 GMMap query-scale",
            "directory": V17 / "official_predictions/gmmap/instance/static",
            "official": {
                "ap": v17_official["allAp"],
                "ap25": v17_official["allAp25%"],
                "ap50": v17_official["allAp50%"],
                "classes": v17_official["classes"],
            },
        },
        "sam2_geometry": {
            "display": "SAM2 + geometry track",
            "directory": prediction_directory(SAM_GEOMETRY, geometry_row),
            "official": official(geometry_row),
            "track": lifecycle(geometry_row["track_stats"]),
            "tracking_s": geometry_row["tracking_s"],
        },
        "sam2_projection_rescue": {
            "display": "SAM2 + geometry-first projection rescue",
            "directory": prediction_directory(SAM_RESCUE, rescue_row),
            "official": official(rescue_row),
            "track": lifecycle(rescue_row["track_stats"]),
            "tracking_s": rescue_row["tracking_s"],
        },
        "sam2_conservative_merge": {
            "display": "SAM2 track consensus · merge-only",
            "directory": SAM_MERGE
            / (
                f"radius-{merge_row['support_radius_m']:g}"
                f"_fraction-{merge_row['minimum_component_fraction']:g}"
            ),
            "official": official(merge_row),
        },
    }
    for method in methods.values():
        per_window = {}
        for window in windows:
            gt = read_window_points(window.path)
            predicted = mask_ids_for_scored_classes(
                method["directory"], window.prediction_stem
            )
            per_window[window.prediction_stem] = diagnostics(gt, predicted)
        method["windows"] = per_window
        method["macro"] = macro(per_window)
        method["directory"] = str(method["directory"])

    crop_rows = load(CROP_TRACK)["rows"]
    crop_best = max(crop_rows, key=lambda row: (row["ap50"], row["ap25"]))
    linear_rows = load(LINEAR)["rows"]
    linear_best = max(linear_rows, key=lambda row: (row["ap50"], row["ap25"]))
    semantic = load(
        SEMANTIC
        / "official_predictions/gmmap/semantic/static/eval/resultPixelLevelSemanticLabeling.json"
    )
    sam_manifest = load(SAM_CACHE / "manifest.json")
    baseline_aggregate = load(BASELINES)
    baseline_keys = ("gmmap_v1", "gmmap_v17", "rayfronts", "naclip_3d", "ovi_sparse")
    baselines = {key: baseline_aggregate["methods"][key] for key in baseline_keys}
    payload = {
        "schema_version": 1,
        "protocol": "KITTI-360 sequence 0000 development, 87 frames, seed 0, four static official windows",
        "methods": methods,
        "controls": {
            "cropformer_causal_best": {
                **official(crop_best),
                "track_stats": lifecycle(crop_best["track_stats"]),
            },
            "reprojection_linear_best_rejected": {
                **official(linear_best),
                "track_stats": lifecycle(linear_best["track_stats"]),
            },
        },
        "semantic_selected": {
            "method": "v17 strong boundary-gated Gaussian graph",
            "miou": semantic["averageScoreClasses"],
            "category_miou": semantic["averageScoreCategories"],
            "run": str(SEMANTIC),
        },
        "sam2_frontend": {
            "manifest": str(SAM_CACHE / "manifest.json"),
            "frames": len(sam_manifest["frames"]),
            "raw_masks": int(
                sum(frame["raw_masks"] for frame in sam_manifest["frames"])
            ),
            "retained_entities": int(
                sum(frame["retained_entities"] for frame in sam_manifest["frames"])
            ),
            "timing_s": sam_manifest["timing_s"],
            "failures": sam_manifest["failures"],
        },
        "same_protocol_baselines": baselines,
        "baseline_failures": baseline_aggregate["failures"],
        "selection_rule": "retain only if AP25 or AP50 improves over v17 without instance-mIoU dropping by more than .01; no SAM2 threshold uses GT",
        "disclosure": "sequence-0000 development only; not held-out or final evidence",
    }
    candidate = max(
        ("sam2_geometry", "sam2_projection_rescue", "sam2_conservative_merge"),
        key=lambda key: (
            methods[key]["official"]["ap50"],
            methods[key]["official"]["ap25"],
        ),
    )
    base, selected = methods["v17_query_scale"], methods[candidate]
    payload["selected_candidate"] = candidate
    payload["selected_minus_v17"] = {
        **{
            key: selected["official"][key] - base["official"][key]
            for key in ("ap", "ap25", "ap50")
        },
        "instance_miou": selected["macro"]["instance_miou"]
        - base["macro"]["instance_miou"],
    }
    payload["accepted"] = bool(
        (
            payload["selected_minus_v17"]["ap25"] > 0
            or payload["selected_minus_v17"]["ap50"] > 0
        )
        and payload["selected_minus_v17"]["instance_miou"] >= -0.01
    )
    (args.output / "summary.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    (args.output / "scene_wise.json").write_text(
        json.dumps(
            {name: row["windows"] for name, row in methods.items()},
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    (args.output / "aggregate.json").write_text(
        json.dumps(
            {
                "methods": {
                    name: {"official": row["official"], "macro": row["macro"]}
                    for name, row in methods.items()
                },
                "semantic_selected": payload["semantic_selected"],
                "same_protocol_baselines": baselines,
                "failures": payload["baseline_failures"]
                + payload["sam2_frontend"]["failures"],
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    audit = args.output / "audit"
    audit.mkdir(exist_ok=True)
    (audit / "resolved_conditions.json").write_text(
        json.dumps(
            {
                "sam2": sam_manifest["config"],
                "sam2_checkpoint": sam_manifest["checkpoint"],
                "sam2_commit": sam_manifest["sam2_commit"],
                "geometry_track": {
                    key: geometry_row[key]
                    for key in (
                        "tracker_support_radius_m",
                        "tracker_minimum_affinity",
                        "projection_affinity_weight",
                        "minimum_projection_overlap",
                    )
                },
                "projection_rescue_track": {
                    key: rescue_row[key]
                    for key in (
                        "tracker_support_radius_m",
                        "tracker_minimum_affinity",
                        "projection_affinity_weight",
                        "minimum_projection_overlap",
                    )
                },
                "merge_only": {
                    key: merge_row[key]
                    for key in (
                        "support_radius_m",
                        "minimum_component_fraction",
                        "minimum_independent_cores",
                        "minimum_track_frames",
                    )
                },
                "open3dis_source_pin": "bc2a3b3ee7161f5754ad7a7fe77202e9a66adc8e",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    names = list(methods)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for axis, key, title in zip(
        axes,
        ("ap25", "ap50", "instance_miou"),
        ("official AP25", "official AP50", "macro instance mIoU"),
    ):
        values = [
            (
                methods[name]["macro"][key]
                if key == "instance_miou"
                else methods[name]["official"][key]
            )
            for name in names
        ]
        axis.bar([methods[name]["display"] for name in names], values)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=22)
    save(fig, args.output / "instance_metrics.png")

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for axis, key in zip(
        axes,
        ("foreground_unlabeled_fraction", "fragmentation_error", "merge_error"),
    ):
        axis.bar(
            [methods[name]["display"] for name in names],
            [methods[name]["macro"][key] for name in names],
        )
        axis.set_title(key.replace("_", " "))
        axis.tick_params(axis="x", rotation=22)
    save(fig, args.output / "partition_errors.png")

    fig, axis = plt.subplots(figsize=(10, 5.2))
    track_names = ("sam2_geometry", "sam2_projection_rescue")
    x = np.arange(2)
    width = 0.22
    for offset, key in zip(
        (-1.5, -0.5, 0.5, 1.5), ("births", "matches", "rejections", "tracks_retained")
    ):
        axis.bar(
            x + offset * width,
            [methods[name]["track"][key] for name in track_names],
            width,
            label=key,
        )
    axis.set_xticks(x, [methods[name]["display"] for name in track_names])
    axis.legend()
    axis.set_title("SAM2 causal track lifecycle · 87 frames")
    save(fig, args.output / "track_lifecycle.png")

    ellipsoids = np.load(V17 / "raw_predictions/gmmap_ellipsoids.npz")
    means, covariances = ellipsoids["means"], ellipsoids["covariances"]
    free = ellipsoids["is_free"].astype(bool)
    track_core = np.load(
        prediction_directory(SAM_RESCUE, rescue_row) / "track_cores.npz"
    )
    source_manifest = load(
        Path(
            "/runs/kitti360-baselines-seq0000-v1/ovi_cache/seq0000/ovi_adapter_manifest.json"
        )
    )
    source_by_index = {
        int(record["ovi_index"]): int(record["source_frame_id"])
        for record in source_manifest["records"]
    }
    for window in windows:
        gt = read_window_points(window.path)
        stem = window.prediction_stem
        frame_index = min(
            (
                index
                for index, source_frame in source_by_index.items()
                if window.start_frame <= source_frame <= window.end_frame
            ),
            key=lambda index: abs(
                source_by_index[index] - 0.5 * (window.start_frame + window.end_frame)
            ),
        )
        rgb = cv2.cvtColor(
            cv2.imread(
                f"/runs/kitti360-baselines-seq0000-v1/ovi_cache/seq0000/color/{frame_index}.jpg"
            ),
            cv2.COLOR_BGR2RGB,
        )
        entities = cv2.imread(
            str(SAM_CACHE / f"{frame_index}.png"), cv2.IMREAD_UNCHANGED
        )
        fig, axes = plt.subplots(4, 2, figsize=(14, 22))
        truth = np.where(np.isin(gt["semantic"], THING), gt["instance"], 0)
        scatter(axes[0, 0], gt["xyz"], truth, "GT building/car instances")
        scatter(
            axes[0, 1],
            gt["xyz"],
            mask_ids_for_scored_classes(
                Path(methods["v17_query_scale"]["directory"]), stem
            ),
            "v17 GMMap query-scale",
        )
        for axis, name in zip(
            axes[1], ("sam2_projection_rescue", "sam2_conservative_merge")
        ):
            scatter(
                axis,
                gt["xyz"],
                mask_ids_for_scored_classes(Path(methods[name]["directory"]), stem),
                methods[name]["display"],
            )
        low, high = np.percentile(gt["xyz"][:, :2], (0.25, 99.75), axis=0)
        local = np.all((means[:, :2] >= low - 5) & (means[:, :2] <= high + 5), axis=1)
        for axis, mask, color, title, maximum in (
            (axes[2, 0], ~free, "tab:blue", "occupied GMMap ellipsoids · 2σ", 1200),
            (axes[2, 1], free, "0.45", "free GMMap ellipsoids · 2σ", 900),
        ):
            indices = np.flatnonzero(mask & local)
            indices = indices[:: max(1, len(indices) // maximum)]
            patches = []
            for index in indices:
                values, vectors = np.linalg.eigh(covariances[index, :2, :2])
                order = np.argsort(values)[::-1]
                values = np.maximum(values[order], 0)
                vector = vectors[:, order[0]]
                patches.append(
                    Ellipse(
                        means[index, :2],
                        4 * np.sqrt(values[0]),
                        4 * np.sqrt(values[1]),
                        angle=np.degrees(np.arctan2(vector[1], vector[0])),
                    )
                )
            axis.add_collection(
                PatchCollection(
                    patches,
                    facecolor=color,
                    edgecolor=color,
                    alpha=0.28,
                    linewidth=0.1,
                )
            )
            axis.set_xlim(low[0], high[0])
            axis.set_ylim(low[1], high[1])
            axis.set_aspect("equal")
            axis.set_title(title)
            axis.set_xlabel("world x [m]")
            axis.set_ylabel("world y [m]")
        axes[3, 0].imshow(rgb)
        axes[3, 0].imshow(
            np.ma.masked_where(entities == 0, entities), cmap="turbo", alpha=0.48
        )
        axes[3, 0].set_title(
            f"SAM2 disjoint entities · source frame {source_by_index[frame_index]}"
        )
        axes[3, 0].axis("off")
        cores_local = np.all(
            (track_core["xyz"][:, :2] >= low - 5)
            & (track_core["xyz"][:, :2] <= high + 5),
            axis=1,
        )
        scatter(
            axes[3, 1],
            track_core["xyz"][cores_local],
            track_core["track_ids"][cores_local],
            "SAM2 multi-view track cores · object-level identity",
        )
        save(fig, args.output / f"{stem}.png")

    readme = [
        "# KITTI-360 v18 outdoor instance development",
        "",
        "Sequence 0000, seed 0, 87 selected RGB/sparse-depth/pose frames and four static official windows. This is development evidence, not a held-out main table.",
        "",
        "| method | AP25 | AP50 | AP | instance mIoU | unlabeled | fragment | merge |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, row in methods.items():
        readme.append(
            f"| {row['display']} | {row['official']['ap25']:.4f} | {row['official']['ap50']:.4f} | {row['official']['ap']:.4f} | {row['macro']['instance_miou']:.4f} | {row['macro']['foreground_unlabeled_fraction']:.4f} | {row['macro']['fragmentation_error']:.4f} | {row['macro']['merge_error']:.4f} |"
        )
    readme += [
        "",
        f"Selected candidate: `{candidate}`; accepted over v17: **{payload['accepted']}**.",
        "",
        f"The separately selected semantic condition remains the boundary-gated Gaussian graph: semantic mIoU/category mIoU `{semantic['averageScoreClasses']:.4f}/{semantic['averageScoreCategories']:.4f}`. It does not influence category-agnostic track identity.",
        "",
        "SAM2 parameters were frozen using valid sparse-depth coverage on two frames without reading semantic or instance GT. The geometry-first decoder preserves the original Hungarian geometry score; reprojected overlap is allowed only as a second-pass fallback over still-unmatched entities and tracks.",
        "",
        "Every qualitative panel includes dedicated occupied/free Gaussian ellipsoid rows, the disjoint SAM2 entity map, and persistent track cores. Free Gaussians and track cores carry no semantic or language vector.",
        "",
        "## Same-protocol baseline context",
        "",
        "| method | semantic mIoU | category mIoU | AP25 | AP50 | instance mIoU |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, display in (
        ("gmmap_v1", "early GMMap v1"),
        ("gmmap_v17", "GMMap v17 query-scale"),
        ("rayfronts", "RayFronts adapted"),
        ("naclip_3d", "NACLIP-3D adapted"),
        ("ovi_sparse", "OVI sparse-depth adapted"),
    ):
        row = baselines[key]
        readme.append(
            f"| {display} | {row['semantic_miou_official']:.4f} | {row['semantic_category_miou_official']:.4f} | {row['instance_ap25_official']:.4f} | {row['instance_ap50_official']:.4f} | {row['instance_miou_supplemental']:.4f} |"
        )
    readme += [
        "",
        "RayFronts/NACLIP-3D instance rows are the shared geometry connected-component diagnostic because those methods do not publish persistent KITTI-360 instances. OVI is a disclosed sparse-depth adapter; the unchanged indoor depth-segmentation path failed on all 87 frames and remains recorded in `aggregate.json`.",
    ]
    (args.output / "README.md").write_text("\n".join(readme) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
