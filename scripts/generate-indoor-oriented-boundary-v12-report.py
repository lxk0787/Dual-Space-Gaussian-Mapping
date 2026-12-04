#!/usr/bin/env python3
"""Generate the measured office0 v8-v12 boundary development report."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from plyfile import PlyData

from gmmapro.backends.gmmap_instance import AssociationConfig, GMMapInstanceBackend
from gmmapro.evaluation.gmm_compression import load_model


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/latest/indoor_oriented_boundary_v12"
V8_REPORT = ROOT / "reports/latest/indoor_boundary_topology_v8/scene_wise.json"
RUNS = {
    "v7 current control": Path("/runs/indoor-v7-current-control200/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v8 hard radial boundary": Path("/runs/indoor-boundary-topology-v8-optimized200/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v11 oriented split": Path("/runs/indoor-oriented-boundary-v11-full200/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v12 hard seed / soft budget": Path("/runs/indoor-oriented-boundary-v12-full200/gmmap_ovi_instance_gmm/office0/seed-0"),
}
GATES = {
    "v8": Path("/runs/indoor-oriented-boundary-v9-gate50/v8/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v9": Path("/runs/indoor-oriented-boundary-v9-gate50/v9/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v10": Path("/runs/indoor-oriented-boundary-v10-gate50-rerun/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v11": Path("/runs/indoor-oriented-boundary-v11-gate50/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v12": Path("/runs/indoor-oriented-boundary-v12-gate50/gmmap_ovi_instance_gmm/office0/seed-0"),
}
DECODERS = {
    "object-normalized occupancy": Path("/runs/indoor-oriented-boundary-v12-decoder-ablation/office0/scene_metrics.json"),
    "best component only": Path("/runs/indoor-oriented-boundary-v12-decoder-ablation/office0/scene_metrics_max.json"),
}
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap25",
    "semantic_instance_ap50", "semantic_instance_ap_all",
)
REQUIRED = (
    "scene_metrics.json", "performance.json", "config.resolved.yaml",
    "launcher.resolved.json", "timing_per_frame.csv", "serialized_map/map.gmmap",
    "serialized_map/object_table.npz", "serialized_map/lineage_instance_gmm.bin",
    "serialized_map/lineage_gmm_observation_state.npz",
)


def read(path: Path):
    return json.loads(path.read_text())


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(fig, name: str, pdf: bool = True) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=220, bbox_inches="tight")
    if pdf:
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def row(name: str, run: Path) -> dict:
    metrics = read(run / "scene_metrics.json")
    performance = read(run / "performance.json")
    diagnostic = metrics["instance_partition_diagnostics"]["fragmentation_merge"]
    timing_rows = list(csv.DictReader((run / "timing_per_frame.csv").open()))
    timing = {}
    for key in ("latency_s", "integration_s", "raycast_s", "vlm_s"):
        values = np.asarray([float(item[key]) for item in timing_rows])
        timing[key] = {"mean_s": float(values.mean()),
                       "p50_s": float(np.median(values)),
                       "p95_s": float(np.percentile(values, 95))}
    return {
        "condition": name, "scene": "office0", "seed": 0,
        "status": metrics["status"], "run_dir": str(run),
        "metrics": {key: float(metrics["metrics"][key]) for key in METRICS},
        "diagnostics": {
            "unlabeled": float(diagnostic["foreground_unlabeled_fraction"]),
            "fragmentation": float(diagnostic["fragmentation_error"]),
            "merge": float(diagnostic["merge_error"]),
        },
        "semantic_per_class": metrics.get("semantic_per_class", {}),
        "timing": timing,
        "performance": performance,
    }


def validate(name: str, run: Path) -> dict:
    missing = [item for item in REQUIRED if not (run / item).is_file()]
    if missing:
        raise FileNotFoundError(f"{name}: {missing}")
    metrics = read(run / "scene_metrics.json")
    performance = read(run / "performance.json")
    stats = performance["map_statistics"]
    checks = {
        "success": metrics["status"] == "success",
        "frames_200": performance["attempted_frames"] == performance["completed_frames"] == 200,
        "no_batch_refit": stats["lineage_gmm_fits"] == 0,
        "causal_publication_200": stats["lineage_gmm_incremental_publishes"] == 200,
        "free_has_no_instance_evidence": stats["occupied_evidence_entries"] == 0,
        "common_surface": performance["evaluation_surface"]["condition"] == "common_surface",
    }
    if not all(checks.values()):
        raise RuntimeError(f"{name} failed {checks}")
    return {"checks": checks, "files": {
        item: {"bytes": (run / item).stat().st_size, "sha256": digest(run / item)}
        for item in REQUIRED
    }}


def metrics_plot(rows: list[dict]) -> None:
    names = [item["condition"] for item in rows]
    fig, axes = plt.subplots(3, 3, figsize=(16, 11))
    colors = plt.cm.tab10(np.linspace(0, .8, len(rows)))
    for axis, metric in zip(axes.flat, METRICS):
        values = [item["metrics"][metric] for item in rows]
        bars = axis.bar(range(len(rows)), values, color=colors)
        axis.bar_label(bars, fmt="%.3f", fontsize=7, rotation=90, padding=2)
        axis.set_title(metric); axis.set_xticks([]); axis.grid(axis="y", alpha=.2)
        axis.set_ylim(0, max(.45, 1.18 * max(values)))
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=color) for color in colors],
               names, loc="lower center", ncol=3)
    fig.suptitle("office0 / 200 selected frames / seed 0 / common surface")
    fig.subplots_adjust(bottom=.13)
    save(fig, "01_complete_metrics")


def delta_plot(rows: list[dict]) -> None:
    lookup = {item["condition"]: item for item in rows}
    base = lookup["OVI"]
    selected = [lookup[name] for name in ("v7 current control", "v8 hard radial boundary",
                                          "v11 oriented split", "v12 hard seed / soft budget")]
    matrix = np.asarray([[item["metrics"][key] - base["metrics"][key]
                          for key in METRICS] for item in selected])
    limit = max(.01, float(np.max(np.abs(matrix))))
    fig, ax = plt.subplots(figsize=(14, 5))
    image = ax.imshow(matrix, cmap="RdBu", vmin=-limit, vmax=limit, aspect="auto")
    for i in range(len(selected)):
        for j in range(len(METRICS)):
            ax.text(j, i, f"{matrix[i,j]:+.3f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(METRICS)), METRICS, rotation=35, ha="right")
    ax.set_yticks(range(len(selected)), [item["condition"] + " − OVI" for item in selected])
    fig.colorbar(image, ax=ax, label="paired scene delta")
    save(fig, "02_paired_deltas_vs_ovi")


def diagnostics_plot(rows: list[dict]) -> None:
    selected = [item for item in rows if item["condition"].startswith("v")]
    names = [item["condition"] for item in selected]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    x = np.arange(len(selected)); width = .25
    for offset, key in enumerate(("unlabeled", "fragmentation", "merge")):
        axes[0].bar(x + (offset - 1) * width,
                    [item["diagnostics"][key] for item in selected], width, label=key)
    axes[0].set_xticks(x, names, rotation=20, ha="right"); axes[0].legend()
    axes[0].set_ylabel("fraction"); axes[0].grid(axis="y", alpha=.2)
    axes[0].set_title("Instance partition errors")
    for offset, key in enumerate(("latency_s", "integration_s", "raycast_s")):
        axes[1].bar(x + (offset - 1) * width,
                    [item["timing"][key]["mean_s"] for item in selected], width, label=key)
    axes[1].set_xticks(x, names, rotation=20, ha="right"); axes[1].legend()
    axes[1].set_ylabel("seconds / selected frame"); axes[1].grid(axis="y", alpha=.2)
    axes[1].set_title("Measured online timing")
    save(fig, "03_diagnostics_and_timing")


def gate_plot() -> None:
    rows = [row(name, run) for name, run in GATES.items()]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    names = [item["condition"] for item in rows]; x = np.arange(len(rows)); width = .25
    for offset, key in enumerate(("instance_miou", "instance_ap25", "instance_ap50")):
        axes[0].bar(x + (offset - 1) * width,
                    [item["metrics"][key] for item in rows], width, label=key)
    axes[0].set_xticks(x, names); axes[0].legend(); axes[0].grid(axis="y", alpha=.2)
    axes[0].set_title("50-frame development gate")
    components = [item["performance"]["map_statistics"]["lineage_gmm_components"] for item in rows]
    p95 = [item["performance"]["latency_p95_s"] for item in rows]
    axes[1].bar(x, components, color="#4C78A8", label="components")
    other = axes[1].twinx(); other.plot(x, p95, "o-", color="#E45756", label="P95 latency")
    axes[1].set_xticks(x, names); axes[1].set_ylabel("published components")
    other.set_ylabel("P95 seconds"); axes[1].grid(axis="y", alpha=.2)
    axes[1].set_title("Budget convergence / latency")
    save(fig, "04_50frame_mechanism_gate")


def semantic_plot(rows: list[dict]) -> None:
    selected_names = ("OVI", "v7 current control", "v8 hard radial boundary",
                      "v12 hard seed / soft budget")
    selected = [{item["condition"]: item for item in rows}[name] for name in selected_names]
    classes = sorted(set().union(*(item["semantic_per_class"] for item in selected)))
    matrix = np.asarray([[item["semantic_per_class"].get(name, {}).get("iou", 0.0)
                          for item in selected] for name in classes])
    fig, ax = plt.subplots(figsize=(10, max(7, .34 * len(classes))))
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=max(.01, float(matrix.max())), aspect="auto")
    ax.set_xticks(range(len(selected)), selected_names, rotation=20, ha="right")
    ax.set_yticks(range(len(classes)), classes, fontsize=8)
    for i in range(len(classes)):
        for j in range(len(selected)):
            ax.text(j, i, f"{matrix[i,j]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if matrix[i,j] < .3 else "black")
    fig.colorbar(image, ax=ax, label="semantic IoU")
    save(fig, "05_semantic_per_class")


def colorize(labels: np.ndarray) -> np.ndarray:
    values = np.asarray(labels, np.uint64); hashed = values * np.uint64(2654435761)
    rgb = np.stack(((hashed >> 16) & 255, (hashed >> 8) & 255, hashed & 255), axis=-1)
    rgb[values == 0] = 210
    return rgb.astype(np.uint8)


def top_views() -> None:
    sources = (
        ("GT semantic", Path("/data/ovi_cache/gt/replica/office0/gt_semantic_mesh.ply")),
        ("OVI", Path("/runs/replica-formal-accuracy/office0/ovi_tsdf/office0/seed-0/postprocessed/semantic_map_gt.ply")),
        ("v8", RUNS["v8 hard radial boundary"] / "postprocessed/semantic_map_gt.ply"),
        ("v12", RUNS["v12 hard seed / soft budget"] / "postprocessed/semantic_map_gt.ply"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), sharex=True, sharey=True)
    for axis, (title, path) in zip(axes.flat, sources):
        vertex = PlyData.read(str(path), mmap=True)["vertex"].data
        step = max(1, len(vertex) // 100000)
        axis.scatter(np.asarray(vertex["x"])[::step], np.asarray(vertex["z"])[::step],
                     c=colorize(np.asarray(vertex["label"])[::step]) / 255.,
                     s=.18, rasterized=True)
        axis.set_title(title); axis.set_aspect("equal"); axis.grid(alpha=.12)
        axis.set_xlabel("world x [m]"); axis.set_ylabel("world z [m]")
    # A dense raster qualitative panel has no useful vector representation;
    # avoiding a multi-million-point PDF also keeps report generation bounded.
    save(fig, "06_semantic_top_view", pdf=False)


def covariance(upper) -> np.ndarray:
    u = np.asarray(upper, np.float64)
    return np.asarray(((u[0], u[1], u[2]), (u[1], u[3], u[4]), (u[2], u[4], u[5])))


def ellipse(axis, mean, cov, color, alpha=.45, linewidth=.45) -> None:
    planar = np.asarray(cov)[np.ix_((0, 2), (0, 2))]
    values, vectors = np.linalg.eigh(planar); order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.); vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    axis.add_patch(Ellipse(np.asarray(mean)[[0, 2]], 4*np.sqrt(values[0]), 4*np.sqrt(values[1]),
                           angle=angle, fill=False, edgecolor=color, alpha=alpha, linewidth=linewidth))


def ellipsoid_rows() -> dict:
    run = RUNS["v12 hard seed / soft budget"]
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(run / "serialized_map/map.gmmap"), config=AssociationConfig())
    lo = np.full(3, -1e6, np.float32); hi = np.full(3, 1e6, np.float32)
    occupied = [backend._component_from_native(item) for item in backend._map.query_components(lo, hi, True)]
    free = [backend._component_from_native(item) for item in backend._map.query_components(lo, hi, False)]
    model = load_model(run / "serialized_map/lineage_instance_gmm.bin")
    with np.load(run / "serialized_map/lineage_gmm_observation_state.npz") as state:
        keys = np.asarray(state["lineage_gmm_boundary_keys"], np.float64).reshape(-1, 3)
        offsets = np.asarray(state["lineage_gmm_boundary_view_offsets"], np.int64)
        views = np.asarray(state["lineage_gmm_boundary_views"], np.int64)
        projectors = np.asarray(state["lineage_gmm_boundary_view_projectors"], np.float64).reshape(-1, 6)
    active_indices = np.flatnonzero(np.diff(offsets) >= 2)
    centers = keys[active_indices] * .04 + .02
    normals = []
    for index in active_indices:
        begin, end = int(offsets[index]), int(offsets[index + 1])
        matrices = []
        for upper in projectors[begin:end]:
            matrices.append(covariance(upper))
        values, vectors = np.linalg.eigh(np.sum(matrices, axis=0))
        normal = vectors[:, int(np.argmax(values))]
        if normal[int(np.argmax(np.abs(normal)))] < 0: normal = -normal
        normals.append(normal)
    normals = np.asarray(normals)
    fig, axes = plt.subplots(3, 1, figsize=(14, 13), sharex=True, sharey=True)
    for item in occupied[::max(1, len(occupied)//1800)]:
        ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#2878B5", .3)
    for item in free[::max(1, len(free)//700)]:
        ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#777777", .25)
    for item in model.records:
        label = int(item["label"]); color = f"#{(label * 2654435761) & 0xFFFFFF:06x}"
        ellipse(axes[1], item["mean"], covariance(item["covariance_upper"]), color, .6, .55)
    axes[2].scatter(centers[:,0], centers[:,2], s=2, c="#D62728", alpha=.55, rasterized=True)
    if len(centers):
        keep = slice(None, None, max(1, len(centers)//700))
        tangent = np.column_stack((-normals[:,2], normals[:,0]))
        axes[2].quiver(centers[keep,0], centers[keep,2], tangent[keep,0], tangent[keep,1],
                       angles="xy", scale_units="xy", scale=12, width=.0015, color="#8B0000", alpha=.65)
    axes[0].set_title("Row 1 — native occupied (blue) / free (gray) GMMap ellipsoids, 2 sigma")
    axes[1].set_title("Row 2 — causal OVI-identity instance GMM ellipsoids, 2 sigma")
    axes[2].set_title("Row 3 — active reversible oriented CropFormer cut-plane coreset")
    for axis in axes:
        axis.relim(); axis.autoscale_view(); axis.set_aspect("equal"); axis.grid(alpha=.15)
        axis.set_ylabel("world z [m]")
    axes[-1].set_xlabel("world x [m]")
    save(fig, "07_ellipsoid_and_oriented_boundary_rows")
    return {"occupied": len(occupied), "free": len(free),
            "instance_components": model.component_count,
            "active_oriented_boundaries": len(centers),
            "serialized_boundary_views": len(views)}


def main() -> None:
    historical = {item["condition"]: item for item in read(V8_REPORT)}
    rows = [historical["OVI"], historical["OVI-label GMM oracle"]]
    rows.extend(row(name, run) for name, run in RUNS.items())
    validations = {name: validate(name, run) for name, run in RUNS.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "scene_wise.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    lookup = {item["condition"]: item for item in rows}
    base = lookup["OVI"]
    decoder_rows = {}
    for name, path in DECODERS.items():
        item = read(path)
        decoder_rows[name] = {key: float(item["metrics"][key]) for key in METRICS}
    aggregate = {
        "protocol": {"dataset": "Replica", "scene": "office0", "seed": 0,
                     "selected_frames": "0:2000:10", "surface": "common_surface",
                     "status": "single development scene; not final aggregate"},
        "metrics": {item["condition"]: item["metrics"] for item in rows},
        "v12_delta_vs_ovi": {key: lookup["v12 hard seed / soft budget"]["metrics"][key]
                                   - base["metrics"][key] for key in METRICS},
        "v12_delta_vs_v8": {key: lookup["v12 hard seed / soft budget"]["metrics"][key]
                                  - lookup["v8 hard radial boundary"]["metrics"][key]
                              for key in METRICS},
        "decoder_ablation": decoder_rows,
        "failures": [
            {"condition": "v10 first launch", "stage": "before frame 0",
             "reason": "BackendRuntime missing new budget_fill_updates argument; fixed and rerun"},
            {"condition": "v9 GPU 4 launch", "stage": "CUDA probe",
             "reason": "frozen PyTorch lacks Blackwell sm_120; rerun on compatible RTX 4090"},
        ],
    }
    (OUT / "aggregate.json").write_text(json.dumps(aggregate, indent=2, sort_keys=True) + "\n")
    metrics_plot(rows); delta_plot(rows); diagnostics_plot(rows); gate_plot(); semantic_plot(rows); top_views()
    ellipsoids = ellipsoid_rows()
    manifest = {"schema_version": 1, "source_report": str(V8_REPORT),
                "source_report_sha256": digest(V8_REPORT), "runs": {k: str(v) for k,v in RUNS.items()},
                "gates": {k: str(v) for k,v in GATES.items()}, "validations": validations,
                "ellipsoids": ellipsoids}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
