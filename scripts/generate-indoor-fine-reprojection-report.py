#!/usr/bin/env python3
"""Generate the bounded v19/v20/v21 office0 development report."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from plyfile import PlyData

from gmmapro.backends import AssociationConfig, GMMapInstanceBackend
from gmmapro.evaluation.gmm_compression import load_model


RUNS = {
    "v19 selected": Path("/runs/indoor-split-reconnect-v19-gate50-rerun2/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v20 fine": Path("/runs/indoor-fine-reprojection-v20-gate50-optimized/gmmap_ovi_instance_gmm/office0/seed-0"),
    "v21 multi-prior": Path("/runs/indoor-multi-prior-v21-gate50/gmmap_ovi_instance_gmm/office0/seed-0"),
}
OUTPUT = Path("reports/latest/indoor_fine_reprojection_v21")
METRICS = (
    "instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
    "semantic_miou", "semantic_macc", "semantic_instance_ap50",
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUTPUT / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUTPUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def collect():
    rows = []
    for name, root in RUNS.items():
        scene = read(root / "scene_metrics.json")
        perf = read(root / "performance.json")
        diag = scene["instance_partition_diagnostics"]["fragmentation_merge"]
        timing = np.genfromtxt(
            root / "timing_per_frame.csv", delimiter=",", names=True,
            dtype=None, encoding="utf-8",
        )
        means = {}
        for key in ("latency_s", "integration_s", "fine_reprojection_s", "raycast_s", "vlm_s"):
            means[key] = (
                float(np.mean(timing[key])) if key in timing.dtype.names else 0.0
            )
        refinement = {}
        memory_path = root / "memory_per_frame.csv"
        if memory_path.exists():
            memory = np.genfromtxt(
                memory_path, delimiter=",", names=True, dtype=None,
                encoding="utf-8",
            )
            for key in memory.dtype.names:
                if key.startswith("fusion_fine_"):
                    refinement[key[len("fusion_fine_"):]] = float(
                        np.sum(memory[key])
                    )
        rows.append({
            "condition": name,
            "scene": "office0", "seed": 0, "frames": 50,
            "metrics": {key: float(scene["metrics"][key]) for key in METRICS},
            "diagnostics": {key: diag[key] for key in (
                "foreground_unlabeled_fraction", "fragmentation_error",
                "merge_error", "fragment_excess_parts",
                "merge_excess_targets", "num_pred_instances_geometric",
            )},
            "timing_mean_s": means,
            "refinement_totals": refinement,
            "map_statistics": {key: perf["map_statistics"].get(key) for key in (
                "objects", "ovi_association_segments", "lineage_gmm_objects",
                "lineage_gmm_components", "lineage_gmm_decodes",
            )},
            "run": str(root),
        })
    return rows


def bars(rows, keys, labels, name, ylabel, ylim=None):
    x = np.arange(len(keys)); width = .25
    fig, ax = plt.subplots(figsize=(11, 4.7))
    for index, row in enumerate(rows):
        source = row["metrics"] if keys[0] in row["metrics"] else row["diagnostics"]
        ax.bar(x + (index - 1) * width, [source[key] for key in keys], width,
               label=row["condition"])
    ax.set_xticks(x, labels); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.2)
    if ylim: ax.set_ylim(*ylim)
    ax.legend(); ax.set_title("office0 · 50 selected frames · identical protocol")
    save(fig, name)


def timing_plot(rows):
    keys = ("integration_s", "fine_reprojection_s", "raycast_s", "vlm_s")
    bottom = np.zeros(len(rows)); fig, ax = plt.subplots(figsize=(9, 4.7))
    for key in keys:
        values = np.asarray([row["timing_mean_s"][key] for row in rows])
        ax.bar([row["condition"] for row in rows], values, bottom=bottom,
               label=key[:-2]); bottom += values
    residual = np.asarray([row["timing_mean_s"]["latency_s"] for row in rows]) - bottom
    ax.bar([row["condition"] for row in rows], residual, bottom=bottom, label="other")
    ax.set_ylabel("seconds / selected frame"); ax.grid(axis="y", alpha=.2)
    ax.legend(ncol=3); ax.set_title("Measured online latency")
    save(fig, "03_timing_breakdown")


def ply(path):
    vertex = PlyData.read(str(path), mmap=True)["vertex"].data
    xyz = np.column_stack((vertex["x"], vertex["y"], vertex["z"]))
    return xyz, np.asarray(vertex["label"], np.uint64)


def colors(labels):
    packed = (labels * np.uint64(2654435761)) & np.uint64(0xffffff)
    return np.column_stack((packed >> 16, packed >> 8, packed))[:, :3] & 255


def qualitative():
    paths = [Path("/data/ovi_cache/gt/replica/office0/gt_instance_mesh.ply")]
    paths += [root / "postprocessed/instance_map_gt.ply" for root in RUNS.values()]
    titles = ("GT", *RUNS.keys())
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8), sharex=True, sharey=True)
    for ax, path, title in zip(axes, paths, titles):
        xyz, labels = ply(path); stride = max(1, len(xyz) // 120000)
        ax.scatter(xyz[::stride, 0], xyz[::stride, 2],
                   c=colors(labels[::stride]) / 255., s=.14, rasterized=True)
        ax.set_title(title); ax.set_aspect("equal"); ax.grid(alpha=.12)
        ax.set_xlabel("world x [m]")
    axes[0].set_ylabel("world z [m]")
    save(fig, "04_instance_topdown")


def covariance(upper):
    u = np.asarray(upper, float)
    return np.asarray(((u[0], u[1], u[2]), (u[1], u[3], u[4]), (u[2], u[4], u[5])))


def ellipse(ax, mean, cov, color, alpha=.35):
    plane = np.asarray(cov)[np.ix_((0, 2), (0, 2))]
    values, vectors = np.linalg.eigh(plane); order = np.argsort(values)[::-1]
    values, vectors = np.maximum(values[order], 0), vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    ax.add_patch(Ellipse(np.asarray(mean)[[0, 2]], 4*np.sqrt(values[0]),
                         4*np.sqrt(values[1]), angle=angle, fill=False,
                         edgecolor=color, alpha=alpha, linewidth=.35))


def ellipsoids():
    fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True, sharey=True)
    root = RUNS["v19 selected"]
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(root / "serialized_map/map.gmmap"), config=AssociationConfig()
    )
    lo = np.full(3, -1e6, np.float32); hi = -lo
    occupied = [backend._component_from_native(x) for x in backend._map.query_components(lo, hi, True)]
    free = [backend._component_from_native(x) for x in backend._map.query_components(lo, hi, False)]
    for item in occupied: ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#2878b5", .26)
    for item in free: ellipse(axes[0], item.mean_xyz, item.covariance_xyz, "#777777", .18)
    model = load_model(root / "serialized_map/lineage_instance_gmm.bin")
    for item in model.records:
        label = int(item["label"]); color = f"#{(label * 2654435761) & 0xffffff:06x}"
        ellipse(axes[1], item["mean"], covariance(item["covariance_upper"]), color, .5)
    axes[0].set_title("Native occupied (blue) / free (gray) GMMap ellipsoids · 2σ")
    axes[1].set_title("Selected v19 online instance-GMM ellipsoids · 2σ")
    for ax in axes:
        ax.relim(); ax.autoscale_view()
        ax.set_aspect("equal"); ax.grid(alpha=.12); ax.set_ylabel("world z [m]")
    axes[-1].set_xlabel("world x [m]")
    save(fig, "05_ellipsoid_representation")
    return {"occupied": len(occupied), "free": len(free), "instance_components": int(model.component_count)}


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True); rows = collect()
    (OUTPUT / "scene_wise.json").write_text(json.dumps(rows, indent=2) + "\n")
    base = rows[0]
    aggregate = {
        "protocol": "Replica office0, seed 0, frames 0:500:10; development only",
        "selected": "v19 selected",
        "decisions": {"v20 fine": "rejected", "v21 multi-prior": "rejected"},
        "delta_vs_v19": {
            row["condition"]: {key: row["metrics"][key] - base["metrics"][key] for key in METRICS}
            for row in rows[1:]
        },
        "failures": [{"run": "/runs/indoor-fine-reprojection-v20-gate50", "reason": "interrupted after 37 frames when full-frame prior decode was superseded by equivalent entity-mask decode"}],
    }
    (OUTPUT / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    bars(rows, ("instance_miou", "instance_ap25", "instance_ap50", "semantic_miou"),
         ("instance mIoU", "AP25", "AP50", "semantic mIoU"), "01_primary_metrics", "score", (0, .75))
    bars(rows, ("foreground_unlabeled_fraction", "fragmentation_error", "merge_error"),
         ("unlabeled", "fragment", "merge"), "02_partition_errors", "error (lower is better)")
    timing_plot(rows); qualitative(); ellipsoid_counts = ellipsoids()
    manifest = {"schema_version": 1, "runs": {key: str(value) for key, value in RUNS.items()},
                "scene_metrics_sha256": {key: sha(value / "scene_metrics.json") for key, value in RUNS.items()},
                "ellipsoids": ellipsoid_counts}
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (OUTPUT / "README.md").write_text(
        "# Fine-preserving reprojection development gate\n\n"
        "This is an **office0-only, 50-frame, seed-0 development experiment**, not a final Replica table. "
        "RGB-D, poses, CropFormer cache, depth segmentation, SigLIP and evaluator are frozen.\n\n"
        "v20 applies the published FindAnything small-to-large rendered-mask rule using only the prior causal GMMap instance-GMM projection. It raises semantic mIoU, but creates 88 geometric predictions and severe fragmentation, reducing AP50 from `.394` to `.102`. v21 requires two distinct published priors before splitting; it reduces the damage but still reaches only AP50 `.275`. Both are rejected and v19 remains selected.\n\n"
        "The result establishes that a semantic-mapping oversegmentation rule cannot be transplanted directly into a strict instance-AP system. Projected IDs were never copied, free Gaussians never received identity/semantics, and SigLIP remained object-level. See `04_instance_topdown` and `05_ellipsoid_representation` for qualitative and ellipsoid views.\n"
    )


if __name__ == "__main__":
    main()
