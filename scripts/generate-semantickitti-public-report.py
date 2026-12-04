#!/usr/bin/env python3
"""Generate the audited public-label SemanticKITTI outdoor report.

The report keeps the public 19-class protocol and the reconstructed
FindAnything class policy separate.  It never combines published paper
numbers with locally rerun predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.collections import PatchCollection
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SEQUENCES = tuple(f"{value:02d}" for value in (*range(8), 8, 9, 10))
CLASS_NAMES = (
    "car", "bicycle", "motorcycle", "truck", "other-vehicle", "person",
    "bicyclist", "motorcyclist", "road", "parking", "sidewalk",
    "other-ground", "building", "fence", "vegetation", "trunk", "terrain",
    "pole", "traffic-sign",
)
METRIC_ORDER = (
    "official_semantic_miou", "official_semantic_macc", "official_semantic_fmiou",
    "official_instance_miou", "official_instance_f1_25", "official_instance_f1_50",
    "official_instance_f1_75", "official_pq", "official_lstq",
    "findanything_semantic_miou", "findanything_semantic_fmiou",
    "findanything_instance_miou", "findanything_instance_f1_25",
    "findanything_instance_f1_50", "findanything_instance_f1_75",
)
DISPLAY = {
    "semantic_voxel": "same-input 0.5 m voxel",
    "gmmap_v22": "GMMap outdoor v22",
    "gmmap_v25": "GMMap v25 identity candidate",
    "rayfronts": "RayFronts open-source rerun",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--gmmap-root", type=Path,
        default=Path("/runs/semantickitti-v22-public-full"),
    )
    parser.add_argument(
        "--gmmap-validation-root", type=Path,
        default=Path("/runs/semantickitti-v22-seq08-gmmap-final"),
    )
    parser.add_argument("--gmmap-method-key", default="gmmap_v22")
    parser.add_argument("--gmmap-display-name", default="GMMap outdoor v22")
    parser.add_argument(
        "--voxel-root", type=Path,
        help="Optional root containing separately recovered voxel results.",
    )
    parser.add_argument(
        "--voxel-validation-root", type=Path,
        help="Optional sequence-08 root containing separately recovered voxel results.",
    )
    parser.add_argument("--v25-root", type=Path)
    parser.add_argument(
        "--rayfronts-root", type=Path,
        default=Path("/runs/semantickitti-rayfronts-public-full"),
    )
    parser.add_argument(
        "--rayfronts-validation-root", type=Path,
        default=Path("/runs/semantickitti-rayfronts-seq08-full"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "reports/latest/outdoor_semantickitti_v25",
    )
    return parser.parse_args()


def read_json(path: Path) -> Mapping[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def nested(mapping: Mapping[str, Any], *keys: str) -> Any:
    value: Any = mapping
    for key in keys:
        if not isinstance(value, Mapping) or key not in value:
            return None
        value = value[key]
    return value


def extract_metrics(payload: Mapping[str, Any]) -> dict[str, float]:
    official_semantic = payload.get("semantic_official", {})
    findanything_semantic = payload.get("semantic_findanything_reconstructed", {})
    official_instance = payload.get("instance_official_scan_macro", {})
    findanything_instance = payload.get(
        "instance_findanything_reconstructed_scan_macro", {}
    )
    official_scores = nested(payload, "official_api", "scores") or {}
    # The shared mapper runner names these folders ``semantic``/``panoptic``;
    # the standalone RayFronts evaluator uses the more explicit
    # ``official_semantic``/``official_panoptic`` keys.  They contain the same
    # official API score schema and must land in the same report columns.
    official_semantic_scores = (
        official_scores.get("official_semantic")
        or official_scores.get("semantic")
        or {}
    )
    panoptic = (
        official_scores.get("official_panoptic")
        or official_scores.get("panoptic")
        or {}
    )
    four_d = official_scores.get("four_d_panoptic", {}) or {}
    candidates = {
        "official_semantic_miou": official_semantic_scores.get(
            "iou_mean",
            float(np.mean(official_semantic["class_iou"]))
            if len(official_semantic.get("class_iou", [])) == 19 else None,
        ),
        # API accuracy_mean omits ignored predictions from its denominator.
        # It is NOT macro recall, nor overall accuracy when predictions are 0.
        "official_semantic_macc": official_semantic.get("mean_accuracy"),
        "official_api_conditional_accuracy": official_semantic_scores.get("accuracy_mean"),
        "semantic_present_class_miou_diagnostic": official_semantic.get("miou"),
        "official_semantic_fmiou": official_semantic.get("frequency_weighted_iou"),
        "official_semantic_accuracy": official_semantic.get("accuracy"),
        "official_instance_miou": official_instance.get("matched_instance_miou"),
        "official_instance_f1_25": official_instance.get("one_to_one_f1_25"),
        "official_instance_f1_50": official_instance.get("one_to_one_f1_50"),
        "official_instance_f1_75": official_instance.get("one_to_one_f1_75"),
        "official_pq": panoptic.get("pq_mean"),
        "official_pq_dagger": panoptic.get("pq_dagger"),
        "official_lstq": four_d.get("lstq"),
        "official_s_assoc": four_d.get("association_quality"),
        "official_s_cls": four_d.get("classification_quality"),
        "findanything_semantic_miou": findanything_semantic.get("miou"),
        "findanything_semantic_macc": findanything_semantic.get("mean_accuracy"),
        "findanything_semantic_fmiou": findanything_semantic.get(
            "frequency_weighted_iou"
        ),
        "findanything_semantic_accuracy": findanything_semantic.get("accuracy"),
        "findanything_instance_miou": findanything_instance.get(
            "matched_instance_miou"
        ),
        "findanything_instance_f1_25": findanything_instance.get(
            "one_to_one_f1_25"
        ),
        "findanything_instance_f1_50": findanything_instance.get(
            "one_to_one_f1_50"
        ),
        "findanything_instance_f1_75": findanything_instance.get(
            "one_to_one_f1_75"
        ),
        "map_integration_mean_s": nested(payload, "integration_s", "mean"),
        "map_integration_p95_s": nested(payload, "integration_s", "p95"),
        "online_identity_mean_s": nested(payload, "online_instance_s", "mean"),
        "projection_mean_s": nested(payload, "projection_s", "mean"),
        "map_bytes": nested(payload, "serialized", "total_serialized"),
        "serialized_bytes": nested(payload, "serialized", "total_serialized"),
        "accounted_memory_bytes": nested(payload, "memory", "total_accounted"),
        "native_map_serialized_bytes": nested(payload, "serialized", "native_map_serialized"),
        "semantic_table_serialized_bytes": nested(payload, "serialized", "semantic_table_serialized"),
        "semantic_local_modes_serialized_bytes": nested(payload, "serialized", "semantic_local_modes_serialized"),
        "instance_appearance_serialized_bytes": nested(payload, "serialized", "instance_appearance_serialized"),
        "surface_coverage": payload.get("coverage_within_knn"),
        "predicted_instances": payload.get("predicted_instances"),
    }
    return {name: value for name, raw in candidates.items() if (value := finite(raw)) is not None}


def class_iou(payload: Mapping[str, Any]) -> list[float] | None:
    scores = (
        nested(payload, "official_api", "scores", "official_semantic")
        or nested(payload, "official_api", "scores", "semantic")
        or {}
    )
    if all(f"iou_{name}" in scores for name in CLASS_NAMES):
        return [float(scores[f"iou_{name}"]) for name in CLASS_NAMES]
    values = nested(payload, "semantic_official", "class_iou")
    if values is None or len(values) != len(CLASS_NAMES):
        return None
    return [float(value) for value in values]


def local_run(root: Path, sequence: str) -> Path:
    return root / f"seq{sequence}" / "seed-0"


def prediction_frame_signature(directory: Path) -> dict[str, Any]:
    """A sequence ID alone does not prove matching evaluation frames."""
    names = sorted(path.stem for path in directory.glob("*.label"))
    return {
        "count": len(names),
        "frame_ids_sha256": hashlib.sha256("\n".join(names).encode()).hexdigest()
        if names else None,
    }


def nonzero_returncodes(value: Any, path: str = "root") -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    if isinstance(value, Mapping):
        if "returncode" in value and int(value["returncode"]) != 0:
            failures.append({"path": path, "returncode": int(value["returncode"])})
        for key, child in value.items():
            failures.extend(nonzero_returncodes(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            failures.extend(nonzero_returncodes(child, f"{path}[{index}]"))
    return failures


def audit_mapper_run(run: Path, sequence: str, method: str) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    manifest_path = run / "manifest.json"
    resolved_path = run / "resolved_config.json"
    if not manifest_path.is_file():
        return [{"reason": "missing manifest.json", "run": str(run)}]
    manifest = read_json(manifest_path)
    if not resolved_path.is_file():
        failures.append({"reason": "missing resolved_config.json", "run": str(run)})
    for detail in manifest.get("failures", []):
        failures.append({"reason": "runner-reported failure", "detail": detail, "run": str(run)})
    selected = manifest.get("selected_frames")
    if not isinstance(selected, list) or not selected:
        failures.append({"reason": "manifest has no selected frames", "run": str(run)})
        return failures
    prediction_dir = run / "official_predictions" / method / "sequences" / sequence / "predictions"
    predictions = sum(1 for _ in prediction_dir.glob("*.label")) if prediction_dir.is_dir() else 0
    if predictions != len(selected):
        failures.append({
            "reason": "official prediction count mismatch", "run": str(run),
            "method": method, "selected_frames": len(selected),
            "official_predictions": predictions,
        })
    metrics_path = run / "scene_metrics.json"
    if metrics_path.is_file():
        commands = nested(read_json(metrics_path).get(method, {}), "official_api", "commands")
        for detail in nonzero_returncodes(commands):
            failures.append({"reason": "official command failed", "detail": detail, "run": str(run), "method": method})
    return failures


def collect_gmmap(
    root: Path, validation_root: Path | None, method_name: str,
    *, include_gmmap: bool = True, include_voxel: bool = True,
    sequences: tuple[str, ...] = SEQUENCES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, failures = [], []
    missing_method = method_name if include_gmmap else "semantic_voxel"
    for sequence in sequences:
        selected_root = validation_root if sequence == "08" and validation_root else root
        run = local_run(selected_root, sequence)
        path = run / "scene_metrics.json"
        if not path.is_file():
            failures.append({"method": missing_method, "sequence": sequence, "reason": "missing scene_metrics.json", "run": str(run)})
            continue
        payload = read_json(path)
        manifest = read_json(run / "manifest.json") if (run / "manifest.json").is_file() else {}
        requested_methods = tuple(
            method for method, enabled in (
                ("semantic_voxel", include_voxel), ("gmmap", include_gmmap)
            ) if enabled
        )
        found = False
        for method in requested_methods:
            if method not in payload:
                continue
            found = True
            output_method = method_name if method == "gmmap" else "semantic_voxel"
            if output_method == "semantic_voxel" and method_name != "gmmap_v22":
                continue
            item = payload[method]
            metrics = extract_metrics(item)
            if finite(manifest.get("peak_rss_bytes")) is not None:
                metrics["peak_rss_bytes"] = float(manifest["peak_rss_bytes"])
            if finite(manifest.get("peak_vram_bytes")) is not None:
                metrics["peak_vram_bytes"] = float(manifest["peak_vram_bytes"])
            rows.append({
                "method": output_method, "sequence": sequence, "seed": 0,
                "status": "success", "metrics": metrics,
                "class_iou": class_iou(item), "run": str(run),
                "manifest": str(run / "manifest.json"),
                "evaluation_frames": prediction_frame_signature(
                    run / "official_predictions" / method / "sequences" / sequence / "predictions"
                ),
            })
            for failure in audit_mapper_run(run, sequence, method):
                failures.append({
                    "method": output_method, "sequence": sequence, **failure,
                })
        if not found:
            failures.append({
                "method": missing_method,
                "sequence": sequence,
                "reason": "requested method is absent from scene_metrics.json",
                "run": str(run),
                "requested_methods": list(requested_methods),
            })
    return rows, failures


def collect_rayfronts(root: Path, validation_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, failures = [], []
    for sequence in SEQUENCES:
        run = (validation_root / "seq08") if sequence == "08" else root / f"seq{sequence}"
        path = run / "evaluation" / "metrics.json"
        if not path.is_file():
            failures.append({"method": "rayfronts", "sequence": sequence, "reason": "missing evaluation/metrics.json", "run": str(run)})
            continue
        item = read_json(path)
        metrics = extract_metrics(item)
        manifest = read_json(run / "manifest.json") if (run / "manifest.json").is_file() else {}
        timing = manifest.get("timing_s", {})
        if finite(timing.get("mean")) is not None:
            metrics["map_integration_mean_s"] = float(timing["mean"])
        if finite(timing.get("p95")) is not None:
            metrics["map_integration_p95_s"] = float(timing["p95"])
        if finite(manifest.get("serialized_bytes")) is not None:
            metrics["map_bytes"] = float(manifest["serialized_bytes"])
            metrics["serialized_bytes"] = float(manifest["serialized_bytes"])
        if finite(manifest.get("peak_rss_bytes")) is not None:
            metrics["peak_rss_bytes"] = float(manifest["peak_rss_bytes"])
        if finite(manifest.get("peak_vram_bytes")) is not None:
            metrics["peak_vram_bytes"] = float(manifest["peak_vram_bytes"])
        rows.append({
            "method": "rayfronts", "sequence": sequence, "seed": 0,
            "status": "success", "metrics": metrics, "class_iou": class_iou(item),
            "run": str(run), "manifest": str(run / "manifest.json"),
            "evaluation_frames": prediction_frame_signature(
                run / "evaluation/predictions/sequences" / sequence / "predictions"
            ),
        })
        manifest_path = run / "manifest.json"
        if not manifest_path.is_file():
            failures.append({"method": "rayfronts", "sequence": sequence, "reason": "missing manifest.json", "run": str(run)})
        else:
            manifest = read_json(manifest_path)
            frames = int(manifest.get("frames", 0))
            prediction_dir = run / "evaluation/predictions/sequences" / sequence / "predictions"
            predictions = sum(1 for _ in prediction_dir.glob("*.label")) if prediction_dir.is_dir() else 0
            if frames <= 0 or predictions != frames:
                failures.append({
                    "method": "rayfronts", "sequence": sequence,
                    "reason": "official prediction count mismatch", "frames": frames,
                    "official_predictions": predictions, "run": str(run),
                })
        for detail in nonzero_returncodes(nested(item, "official_api", "commands")):
            failures.append({"method": "rayfronts", "sequence": sequence, "reason": "official command failed", "detail": detail, "run": str(run)})
    return rows, failures


def bootstrap(values: np.ndarray, seed: int = 20260909) -> list[float]:
    if len(values) == 1:
        return [float(values[0]), float(values[0])]
    rng = np.random.RandomState(seed)
    indices = rng.randint(0, len(values), size=(20000, len(values)))
    return [float(value) for value in np.percentile(values[indices].mean(1), (2.5, 97.5))]


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    methods = sorted({row["method"] for row in rows})
    for method in methods:
        selected = [row for row in rows if row["method"] == method]
        metrics: dict[str, Any] = {}
        names = sorted({name for row in selected for name in row["metrics"]})
        for index, name in enumerate(names):
            values = np.asarray([row["metrics"][name] for row in selected if name in row["metrics"]], np.float64)
            if not len(values):
                continue
            metrics[name] = {
                "macro_mean": float(values.mean()),
                "std_across_sequences": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "sequence_bootstrap_95_ci": bootstrap(values, 20260909 + index),
                "num_sequences": int(len(values)),
            }
        result[method] = {
            "sequences": [row["sequence"] for row in selected],
            "num_sequences": len(selected), "metrics": metrics,
        }
    return result


def savefig(figure: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def grouped_metrics(rows: list[dict[str, Any]], output: Path, names: tuple[str, ...], stem: str) -> None:
    methods = [method for method in DISPLAY if any(row["method"] == method for row in rows)]
    x = np.arange(len(names))
    width = 0.82 / max(1, len(methods))
    figure, axis = plt.subplots(figsize=(12, 5.2))
    for method_index, method in enumerate(methods):
        values = []
        for name in names:
            samples = [row["metrics"][name] for row in rows if row["method"] == method and name in row["metrics"]]
            values.append(float(np.mean(samples)) if samples else np.nan)
        axis.bar(x + (method_index - (len(methods) - 1) / 2) * width, values, width, label=DISPLAY[method])
    axis.set_xticks(x, [name.replace("official_", "").replace("findanything_", "FA-") for name in names], rotation=20, ha="right")
    axis.set_ylim(0.0, 0.75)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8)
    savefig(figure, output / "figures" / f"{stem}.png")


def scene_plot(rows: list[dict[str, Any]], output: Path) -> None:
    methods = [method for method in DISPLAY if any(row["method"] == method for row in rows)]
    figure, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
    for axis, metric in zip(axes, ("official_semantic_miou", "official_instance_f1_50")):
        for method in methods:
            mapping = {row["sequence"]: row["metrics"].get(metric, np.nan) for row in rows if row["method"] == method}
            axis.plot(SEQUENCES, [mapping.get(sequence, np.nan) for sequence in SEQUENCES], marker="o", label=DISPLAY[method])
        axis.set_ylabel(metric.replace("official_", ""))
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8, ncol=2)
    axes[-1].set_xlabel("SemanticKITTI public labeled sequence")
    savefig(figure, output / "figures/03_sequence_wise.png")


def class_heatmap(rows: list[dict[str, Any]], output: Path) -> None:
    usable = [row for row in rows if row.get("class_iou") is not None]
    if not usable:
        return
    labels = [f"{DISPLAY[row['method']]} · {row['sequence']}" for row in usable]
    values = np.asarray([row["class_iou"] for row in usable])
    figure, axis = plt.subplots(figsize=(15, max(5, 0.28 * len(usable))))
    image = axis.imshow(values, vmin=0.0, vmax=1.0, cmap="viridis", aspect="auto")
    axis.set_xticks(np.arange(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(labels)), labels, fontsize=7)
    figure.colorbar(image, ax=axis, label="IoU")
    savefig(figure, output / "figures/04_class_iou.png")


def paired_gaps(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return sequence-paired metric and class-IoU gaps to RayFronts.

    Pairing is intentionally performed only on sequences completed by both
    methods.  This prevents a one-sequence development candidate from being
    compared with an eleven-sequence RayFronts aggregate.
    """
    by_method = {
        method: {row["sequence"]: row for row in rows if row["method"] == method}
        for method in {row["method"] for row in rows}
    }
    reference = by_method.get("rayfronts", {})
    result: dict[str, Any] = {}
    for method, method_rows in sorted(by_method.items()):
        if method == "rayfronts":
            continue
        common = sorted(set(method_rows) & set(reference))
        sequences = [sequence for sequence in common if
            method_rows[sequence].get("evaluation_frames", {}).get("frame_ids_sha256")
            and method_rows[sequence].get("evaluation_frames") == reference[sequence].get("evaluation_frames")]
        excluded = [sequence for sequence in common if sequence not in sequences]
        metric_gaps: dict[str, Any] = {}
        names = sorted({
            name for sequence in sequences
            for name in set(method_rows[sequence]["metrics"]) & set(reference[sequence]["metrics"])
        })
        for index, name in enumerate(names):
            values = np.asarray([
                method_rows[sequence]["metrics"][name]
                - reference[sequence]["metrics"][name]
                for sequence in sequences
            ], np.float64)
            metric_gaps[name] = {
                "macro_mean_delta": float(values.mean()),
                "scene_wise_delta": dict(zip(sequences, values.tolist())),
                "sequence_bootstrap_95_ci": bootstrap(values, 20260910 + index),
            }
        class_sequences = [
            sequence for sequence in sequences
            if method_rows[sequence].get("class_iou") is not None
            and reference[sequence].get("class_iou") is not None
        ]
        class_delta = None
        if class_sequences:
            values = np.asarray([
                np.asarray(method_rows[sequence]["class_iou"], np.float64)
                - np.asarray(reference[sequence]["class_iou"], np.float64)
                for sequence in class_sequences
            ])
            class_delta = {
                "class_names": list(CLASS_NAMES),
                "macro_mean_delta": values.mean(0).tolist(),
                "scene_wise_delta": dict(zip(class_sequences, values.tolist())),
            }
        result[method] = {
            "reference": "rayfronts",
            "paired_sequences": sequences,
            "excluded_frame_mismatch_or_missing": excluded,
            "metrics": metric_gaps,
            "class_iou": class_delta,
        }
    return result


def class_gap_plot(gaps: Mapping[str, Any], output: Path) -> None:
    usable = [
        method for method in DISPLAY
        if method in gaps and gaps[method].get("class_iou") is not None
    ]
    if not usable:
        return
    x = np.arange(len(CLASS_NAMES))
    width = 0.82 / len(usable)
    figure, axis = plt.subplots(figsize=(15, 5.5))
    for method_index, method in enumerate(usable):
        values = gaps[method]["class_iou"]["macro_mean_delta"]
        axis.bar(
            x + (method_index - (len(usable) - 1) / 2) * width,
            values, width, label=f"{DISPLAY[method]} − RayFronts",
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(x, CLASS_NAMES, rotation=45, ha="right")
    axis.set_ylabel("paired class IoU delta")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(fontsize=8)
    savefig(figure, output / "figures/05_class_iou_gap_to_rayfronts.png")


def covariance_from_upper(values: np.ndarray) -> np.ndarray:
    return np.asarray(((values[0], values[1], values[2]), (values[1], values[3], values[4]), (values[2], values[4], values[5])), np.float64)


def ellipse_patch(mean: np.ndarray, covariance: np.ndarray) -> Ellipse:
    values, vectors = np.linalg.eigh(np.asarray(covariance)[:2, :2])
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0)
    vector = vectors[:, order[0]]
    return Ellipse(
        mean[:2], 4.0 * np.sqrt(values[0]), 4.0 * np.sqrt(values[1]),
        angle=np.degrees(np.arctan2(vector[1], vector[0])),
    )


def add_ellipse_collection(
    axis: plt.Axes, means: np.ndarray, covariances: list[np.ndarray],
    colors: Any, alpha: float,
) -> None:
    patches = [
        ellipse_patch(mean, covariance)
        for mean, covariance in zip(means, covariances)
    ]
    if not patches:
        return
    collection = PatchCollection(
        patches, facecolor=colors, edgecolor=colors, linewidth=0.2, alpha=alpha,
    )
    axis.add_collection(collection)
    axis.update_datalim(np.asarray(means)[:, :2])
    axis.autoscale_view()


def densest_xy_center(points: np.ndarray, cell_size: float = 40.0) -> np.ndarray:
    xy = np.asarray(points, np.float64)[:, :2]
    cells = np.floor(xy / cell_size).astype(np.int64)
    unique, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    selected = int(np.argmax(counts))
    return xy[inverse == selected].mean(0)


def ellipsoid_rows(
    rows: list[dict[str, Any]], output: Path, gmmap_method: str,
) -> dict[str, Any]:
    result = {}
    for row in rows:
        if row["method"] != gmmap_method:
            continue
        run = Path(row["run"])
        ellipsoid_path = run / "raw_predictions/gmmap_ellipsoids.npz"
        mode_path = run / "maps/gmmap/semantic_local_modes.npz"
        if not ellipsoid_path.is_file() or not mode_path.is_file():
            continue
        with np.load(ellipsoid_path, allow_pickle=False) as ell, np.load(mode_path, allow_pickle=False) as modes:
            is_free = ell["is_free"].astype(bool)
            means, covariances = ell["means"], ell["covariances"]
            occupied, free = np.flatnonzero(~is_free), np.flatnonzero(is_free)
            states = modes["states"]
            active = np.flatnonzero(states == 1) if np.issubdtype(states.dtype, np.number) else np.flatnonzero(states.astype(str) == "active")
            mode_means = modes["spatial_mode_means"]
            mode_covariance_upper = modes["spatial_mode_covariance_upper"]
            mode_class_ids = modes["class_ids"]
            figure, axes = plt.subplots(2, 2, figsize=(16, 10))
            free_sample = free[::max(1, len(free) // 1800)]
            occupied_sample = occupied[::max(1, len(occupied) // 2600)]
            active_sample = active[::max(1, len(active) // 2600)]
            add_ellipse_collection(
                axes[0, 0], means[free_sample], list(covariances[free_sample]), "0.55", 0.22,
            )
            add_ellipse_collection(
                axes[0, 0], means[occupied_sample], list(covariances[occupied_sample]),
                "tab:blue", 0.32,
            )
            add_ellipse_collection(
                axes[1, 0], mode_means[active_sample],
                [covariance_from_upper(value) for value in mode_covariance_upper[active_sample]],
                [plt.cm.tab20(int(value) % 20) for value in mode_class_ids[active_sample]],
                0.38,
            )
            center = densest_xy_center(means[occupied])
            half_width = 30.0
            local_occupied = occupied[np.all(np.abs(means[occupied, :2] - center) <= half_width, axis=1)]
            local_free = free[np.all(np.abs(means[free, :2] - center) <= half_width, axis=1)]
            local_active = active[np.all(np.abs(mode_means[active, :2] - center) <= half_width, axis=1)]
            local_free = local_free[::max(1, len(local_free) // 1800)]
            local_occupied = local_occupied[::max(1, len(local_occupied) // 2600)]
            local_active = local_active[::max(1, len(local_active) // 2600)]
            add_ellipse_collection(
                axes[0, 1], means[local_free], list(covariances[local_free]), "0.55", 0.28,
            )
            add_ellipse_collection(
                axes[0, 1], means[local_occupied], list(covariances[local_occupied]),
                "tab:blue", 0.42,
            )
            add_ellipse_collection(
                axes[1, 1], mode_means[local_active],
                [covariance_from_upper(value) for value in mode_covariance_upper[local_active]],
                [plt.cm.tab20(int(value) % 20) for value in mode_class_ids[local_active]],
                0.48,
            )
            axes[0, 0].set_title(f"Sequence {row['sequence']} · occupied blue / free gray native Gaussians · global")
            axes[1, 0].set_title(f"Sequence {row['sequence']} · active reversible semantic modes · global")
            axes[0, 1].set_title("Densest 60 m crop · occupied/free · 2σ")
            axes[1, 1].set_title("Densest 60 m crop · active semantic modes · 2σ")
            for axis in axes[:, 0]:
                axis.set_aspect("auto")
            for axis in axes[:, 1]:
                axis.set_xlim(center[0] - half_width, center[0] + half_width)
                axis.set_ylim(center[1] - half_width, center[1] + half_width)
                axis.set_aspect("equal", adjustable="box")
            for axis in axes.ravel():
                axis.set_xlabel("world x (m)")
                axis.set_ylabel("world y (m), z is up")
                axis.grid(alpha=0.15)
            savefig(figure, output / f"ellipsoids/seq{row['sequence']}/occupied_free_and_modes.png")
            result[row["sequence"]] = {"occupied": int(len(occupied)), "free": int(len(free)), "active_modes": int(len(active))}
    return result


def write_readme(
    output: Path, rows: list[dict[str, Any]], aggregates: Mapping[str, Any],
    failures: list[dict[str, Any]], gaps: Mapping[str, Any], gmmap_method: str,
) -> None:
    methods = [method for method in DISPLAY if method in aggregates]
    lines = [
        "# SemanticKITTI public-label outdoor matrix",
        "",
        "This is a local reproducible evaluation over public labels only. Sequence 08 is the sole development/validation sequence; 00–07/09/10 are frozen held-out sequences for this project. Hidden test sequences 11–21 are not downloaded and are not reported.",
        "",
        "The official 19-class full-LiDAR protocol and the reconstructed FindAnything front-camera/10 m class policy are separate columns. Published FindAnything numbers are references, not mixed into the local aggregate, because its exact sequence manifest and SemanticKITTI adapter were not released.",
        "",
        "## Public 19-class sequence-macro reconstruction result",
        "",
        "The final map is projected back to all selected scans. These are retrospective reconstruction scores, NOT causal per-frame perception scores. An official evaluator alone does not make this the official online task.",
        "",
        "F1@25/50/75 are one-to-one instance F1 at fixed IoU thresholds, NOT ranked AP. Instance mIoU is the local GT-best-overlap diagnostic. mAcc is mean class recall over GT-present classes; OA counts unlabeled predictions as errors. API conditional accuracy is shown separately because it excludes ignored predictions from its denominator.",
        "",
        "| method | sequences | semantic mIoU (19) | mAcc | OA | API conditional acc | f-mIoU | instance mIoU | F1@25 | F1@50 | F1@75 | PQ | LSTQ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    keys = ("official_semantic_miou", "official_semantic_macc", "official_semantic_accuracy", "official_api_conditional_accuracy", "official_semantic_fmiou", "official_instance_miou", "official_instance_f1_25", "official_instance_f1_50", "official_instance_f1_75", "official_pq", "official_lstq")
    for method in methods:
        item = aggregates[method]
        values = [item["metrics"].get(key, {}).get("macro_mean") for key in keys]
        rendered = ["—" if value is None else f"{value:.4f}" for value in values]
        lines.append(f"| {DISPLAY[method]} | {item['num_sequences']}/11 | " + " | ".join(rendered) + " |")
    v22_dev = next((row for row in rows if row["method"] == "gmmap_v22" and row["sequence"] == "08"), None)
    v25_dev = next((row for row in rows if row["method"] == "gmmap_v25" and row["sequence"] == "08"), None)
    if v22_dev and v25_dev:
        gate_names = ("official_instance_miou", "official_instance_f1_25", "official_instance_f1_50", "official_instance_f1_75", "official_lstq")
        gate_delta = {
            name: v25_dev["metrics"].get(name, np.nan) - v22_dev["metrics"].get(name, np.nan)
            for name in gate_names
        }
        lines += [
            "", "## Sequence-08 identity-candidate gate", "",
            "| candidate − v22 | instance mIoU | F1@25 | F1@50 | F1@75 | LSTQ |",
            "|---|---:|---:|---:|---:|---:|",
            "| v25 graph identity | " + " | ".join(f"{gate_delta[name]:+.4f}" for name in gate_names) + " |",
            "",
            "v25 is a development-only negative/neutral result and is not promoted to held-out drives: its tiny F1@25/F1@50 changes do not offset lower instance mIoU/F1@75/LSTQ and additional online identity latency.",
        ]
    lines += [
        "", "## Map resource accounting", "",
        "| method | sequences | serialized map (MB) | map update (s/frame) | map P95 (s/frame) | peak RSS (GB) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in methods:
        item = aggregates[method]; metric = item["metrics"]
        values = (
            metric.get("serialized_bytes", {}).get("macro_mean"),
            metric.get("map_integration_mean_s", {}).get("macro_mean"),
            metric.get("map_integration_p95_s", {}).get("macro_mean"),
            metric.get("peak_rss_bytes", {}).get("macro_mean"),
        )
        rendered = (
            "—" if values[0] is None else f"{values[0] / 1e6:.1f}",
            "—" if values[1] is None else f"{values[1]:.3f}",
            "—" if values[2] is None else f"{values[2]:.3f}",
            "—" if values[3] is None else f"{values[3] / 1e9:.2f}",
        )
        lines.append(f"| {DISPLAY[method]} | {item['num_sequences']} | " + " | ".join(rendered) + " |")
    paired = gaps.get(gmmap_method, {})
    class_gap = paired.get("class_iou")
    if class_gap is not None:
        ordered = sorted(zip(class_gap["macro_mean_delta"], class_gap["class_names"]))
        worst = ", ".join(f"{name} {value:+.3f}" for value, name in ordered[:5])
        best = ", ".join(f"{name} {value:+.3f}" for value, name in ordered[-5:][::-1])
        lines += [
            "", "## Paired class diagnosis against RayFronts", "",
            f"Using only the `{len(paired.get('paired_sequences', []))}` sequences completed by both methods:", "",
            f"- Largest {DISPLAY[gmmap_method]} deficits: {worst}.",
            f"- Largest {DISPLAY[gmmap_method]} gains: {best}.",
            "- This pattern localizes the remaining semantic problem to thin poles and road/sidewalk or vegetation boundaries, while continuous support helps several sparse thing/trunk/fence classes. It is diagnostic evidence, not a held-out tuning target.",
        ]
    lines += [
        "", "## Published references (not local reruns)", "",
        "| method | paper condition | mAcc | f-mIoU |",
        "|---|---|---:|---:|",
        "| RayFronts | FindAnything table, 0.5 m, batch=1 | .4585 | .3560 |",
        "| FindAnything | 0.5 m | .3689 | .5148 |",
        "| FindAnything | 0.1 m | .5124 | .5390 |",
        "", "## Audit notes", "",
        f"- The evaluated GMMap row is `{gmmap_method}` ({DISPLAY[gmmap_method]}); its exact resolved configs and manifests are linked by `scene_wise.json`.",
        "- Camera-depth legacy controls share camera-projected depth. Organized-LiDAR GMMap variants additionally integrate 360-degree geometry: comparisons with legacy camera-only maps are system adaptations, NOT representation-only ablations. The semantic observations remain front-camera-only.",
        "- Current outdoor scalar class/mode maps do not retain object language embeddings: they cannot support arbitrary new text queries after construction. SegFormer variants use a closed-set Cityscapes prior. Neither should be described as the complete open-vocabulary deployment system.",
        "- RayFronts is run from its official open-source mapper with the explicit local adapter. Semantic connected components are a disclosed pseudo-instance diagnostic, not an official RayFronts tracker.",
        "- Free Gaussians never carry semantic or instance evidence. High-dimensional language features are not stored per Gaussian.",
        "- Figures use world x-y with z up; negative y is a valid trajectory coordinate, not an inverted image axis.",
        f"- Missing/failed cells: {len(failures)}. See `failures.json`; none are silently removed.",
        "", "## Artifacts", "",
        "- `scene_wise.json`, `aggregate.json`, `failures.json`: regenerated scalar evidence and complete coverage accounting.",
        "- `figures/`: official/reconstructed metric, sequence and class diagnostics.",
        "- `ellipsoids/seqXX/`: native occupied/free and active local-mode rows, each with a global view and a shape-preserving dense 60 m crop.",
    ]
    output.mkdir(parents=True, exist_ok=True)
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    DISPLAY[args.gmmap_method_key] = args.gmmap_display_name
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    collected, missing = collect_gmmap(
        args.gmmap_root, args.gmmap_validation_root, args.gmmap_method_key,
        include_voxel=args.voxel_root is None,
    )
    rows += collected; failures += missing
    if args.voxel_root is not None:
        collected, missing = collect_gmmap(
            args.voxel_root,
            args.voxel_validation_root or args.voxel_root,
            "gmmap_v22", include_gmmap=False, include_voxel=True,
        )
        rows += collected; failures += missing
    if args.v25_root:
        collected, missing = collect_gmmap(
            args.v25_root, args.v25_root, "gmmap_v25",
            include_voxel=False, sequences=("08",),
        )
        rows += collected; failures += missing
    collected, missing = collect_rayfronts(args.rayfronts_root, args.rayfronts_validation_root)
    rows += collected; failures += missing
    aggregates = aggregate(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output / "aggregate.json").write_text(json.dumps({
        "schema_version": 2,
        "evaluation_time_policy": "final_map_retrospective_reconstruction",
        "instance_threshold_metric": "one_to_one_f1_not_ranked_AP",
        "sequence_macro": aggregates,
        "heldout_sequence_macro": aggregate([row for row in rows if row["sequence"] != "08"]),
        "development_sequence": aggregate([row for row in rows if row["sequence"] == "08"]),
        "bootstrap": {"samples": 20000, "seed_base": 20260909},
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (args.output / "failures.json").write_text(json.dumps(failures, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    gaps = paired_gaps(rows)
    (args.output / "paired_gaps_to_rayfronts.json").write_text(
        json.dumps(gaps, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    grouped_metrics(rows, args.output, ("official_semantic_miou", "official_semantic_macc", "official_semantic_fmiou"), "01_official_semantic")
    grouped_metrics(rows, args.output, ("official_instance_miou", "official_instance_f1_25", "official_instance_f1_50", "official_instance_f1_75", "official_pq", "official_lstq"), "02_official_instance")
    scene_plot(rows, args.output)
    class_heatmap(rows, args.output)
    class_gap_plot(gaps, args.output)
    counts = ellipsoid_rows(rows, args.output, args.gmmap_method_key)
    (args.output / "ellipsoid_counts.json").write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_readme(
        args.output, rows, aggregates, failures, gaps, args.gmmap_method_key,
    )
    print(json.dumps({"rows": len(rows), "failures": len(failures), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
