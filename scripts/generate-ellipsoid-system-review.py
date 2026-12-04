#!/usr/bin/env python3
"""Small, reproducible group-meeting index; no model execution or GT tuning."""
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/latest/ellipsoid_system_review"


def read(relative):
    return json.loads((ROOT / relative).read_text())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    source = "reports/latest/indoor_ovi_protocol_v25/aggregate.json"
    indoor = read(source)
    fields = ["instance_miou", "instance_ap50", "semantic_miou", "semantic_fmiou", "semantic_instance_ap50"]
    # Current report uses frequency_weighted semantic metric's explicit key.
    sample = indoor["replica_ovi8"]["indoor_online_v25"]["aggregate"]
    if "semantic_fmiou" not in sample:
        fields[3] = "semantic_frequency_weighted_iou"
    labels = ["instance mIoU", "OVI mP@.50", "semantic mIoU", "f-mIoU", "SI-AP50"]
    data = {}
    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    for axis, key, title in zip(axes, ["replica_ovi8", "scannet_ovi18_nyu40"], ["Replica 8 × 3", "ScanNet 18 × 3 / local NYU40"]):
        table = indoor[key]
        delta = np.asarray([table["indoor_online_v25"]["aggregate"][name]["macro_mean"] - table["ovi_tsdf"]["aggregate"][name]["macro_mean"] for name in fields])
        data[key] = dict(zip(labels, delta.tolist()))
        bars = axis.bar(np.arange(len(fields)), delta, color=["#25836e" if value >= 0 else "#c95a54" for value in delta])
        axis.axhline(0, color="black", lw=0.7)
        axis.bar_label(bars, fmt="%+.4f", padding=3)
        axis.set_xticks(np.arange(len(fields)), labels, rotation=28, ha="right")
        axis.set_ylim(-0.045, 0.055)
        axis.set_title(title)
        axis.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("v25 minus OVI / scene-macro difference")
    figure.suptitle("Measured indoor gains and remaining losses (not blanket superiority)")
    figure.tight_layout()
    figure.savefig(OUT / "01_indoor_measured_deltas.png", dpi=180)
    plt.close(figure)

    figure, axes = plt.subplots(2, 1, figsize=(14, 7))
    layouts = [
        ("INDOOR v25 (measured)", [
            (1, 1, "RGB-D / pose\nCropFormer + depth"),
            (3.5, 1, "OVI identity\nTSDF shadow retained"),
            (6.2, 1.55, "retractable moments\ninstance-local GMM"),
            (6.2, .45, "OVI view coverage\nobject SigLIP"),
            (9, 1, "common-surface\nresponsibility decode"),
        ], [(0, 1), (1, 2), (1, 3), (2, 4), (3, 4)]),
        ("OUTDOOR v30 (measured)", [
            (1, 1.5, "LiDAR / pose\n4 perspective sectors"),
            (3.7, 1.5, "native occupied/free\ncontinuous geometry"),
            (1, .4, "front RGB\nvisible camera depth"),
            (3.7, .4, "NARADIO or light hybrid\n+ eSAM proposals"),
            (6.4, 1, "track distribution\nlocal class modes"),
            (9, 1, "final-map scan decode\nclass-only stored map"),
        ], [(0, 1), (2, 3), (1, 4), (3, 4), (4, 5)]),
    ]
    for axis, (title, nodes, edges) in zip(axes, layouts):
        axis.set(xlim=(-.2, 10.3), ylim=(-.15, 2)); axis.axis("off")
        for index, (x, y, label) in enumerate(nodes):
            axis.text(x, y, label, ha="center", va="center", fontsize=9, bbox={"boxstyle": "round,pad=.5", "fc": "#dcebe6" if index != 1 else "#f8e6bd", "ec": "#65867d"})
        for first, second in edges:
            x0, y0, _ = nodes[first]; x1, y1, _ = nodes[second]
            axis.annotate("", xy=(x1 - .95, y1), xytext=(x0 + .95, y0), arrowprops={"arrowstyle": "->"})
        axis.set_title(title, loc="left")
    axes[0].text(4.7, -.08, "Parallel native occupied/free geometry audit is retained; no language on Gaussians.", ha="center", fontsize=9)
    figure.suptitle("Geometry, identity and language are distinct responsibilities")
    figure.tight_layout()
    figure.savefig(OUT / "02_actual_architecture.png", dpi=180)
    plt.close(figure)

    copies = {
        "outdoor_native_gmmap_v30/01_dev_semantic_instance_metrics.png": "03_outdoor_dev_corrected_metrics.png",
        "outdoor_native_gmmap_v30/02_accuracy_resource_pareto.png": "04_outdoor_pareto.png",
        "outdoor_native_gmmap_v30/03_range_curves.png": "05_outdoor_range.png",
        "outdoor_native_gmmap_v30/04_per_class_semantic_iou.png": "06_outdoor_class_failures.png",
        "outdoor_native_gmmap_v30/06_ellipsoid_rows_xy.png": "07_occupied_free_and_local_ellipsoids.png",
        "outdoor_native_gmmap_v30/07_kitti360_range_adaptive_transfer.png": "08_kitti360_transfer.png",
        "outdoor_semantickitti_protocol_audit/figures/03_sequence_wise.png": "09_existing_public11_per_sequence.png",
        "outdoor_semantickitti_protocol_audit/figures/04_class_iou.png": "10_existing_public11_per_class.png",
    }
    manifest = {"indoor_delta": data, "sources": {source: hashlib.sha256((ROOT / source).read_bytes()).hexdigest()}, "figures": {}}
    for src, dst in copies.items():
        path = ROOT / "reports/latest" / src
        shutil.copy2(path, OUT / dst)
        manifest["figures"][dst] = {"source": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(OUT)


if __name__ == "__main__":
    main()
