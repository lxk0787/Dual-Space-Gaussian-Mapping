#!/usr/bin/env python3
"""Create compact, auditable v2 partition timing and ellipsoid figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gmmapro.backends import AssociationConfig, GMMapInstanceBackend


def save(fig, output: Path, stem: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(output / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def ellipse(axis, mean, covariance, color, alpha=.35, linewidth=.35) -> None:
    values, vectors = np.linalg.eigh(np.asarray(covariance)[:2, :2])
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    axis.add_patch(Ellipse(mean[:2], 4 * np.sqrt(max(values[0], 0)),
                           4 * np.sqrt(max(values[1], 0)), angle=angle,
                           fill=False, ec=color, alpha=alpha, lw=linewidth))


def runs(root: Path):
    return sorted(root.glob("*/*/seed-0"))


def ellipsoid_rows(run: Path, output: Path) -> dict:
    backend = GMMapInstanceBackend.from_saved_native_map(
        str(run / "serialized_map" / "map.gmmap"),
        config=AssociationConfig(reversible_partitions_enabled=True),
    )
    raw_occupied = backend._map.query_components(
        np.full(3, -1e6, np.float32), np.full(3, 1e6, np.float32), True)
    raw_free = backend._map.query_components(
        np.full(3, -1e6, np.float32), np.full(3, 1e6, np.float32), False)
    occupied = [backend._component_from_native(item) for item in raw_occupied]
    free = [backend._component_from_native(item) for item in raw_free]
    children = tuple(backend._active_partition_children())
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True, sharey=True)
    for component in occupied[::max(1, len(occupied)//800)]:
        ellipse(axes[0], component.mean_xyz, component.covariance_xyz, "#2878B5")
        ellipse(axes[1], component.mean_xyz, component.covariance_xyz, "#2878B5", .20)
    for component in free[::max(1, len(free)//400)]:
        ellipse(axes[0], component.mean_xyz, component.covariance_xyz, "#999999", .22)
    axes[0].set_title("Row 1 — adaptive occupied (blue) and free (gray) GMMap ellipsoids, 2σ")
    for child in children:
        color = f"#{(child.instance_id * 2654435761) & 0xFFFFFF:06x}"
        ellipse(axes[1], child.mean_xyz, child.covariance_xyz, color, .80, .7)
    axes[1].set_title("Row 2 — same occupied geometry + active reversible instance-only child ellipsoids")
    for axis in axes:
        axis.set_aspect("equal"); axis.grid(alpha=.15); axis.set_ylabel("world y [m]")
    axes[1].set_xlabel("world x [m]")
    scene = run.parent.name
    method = run.parent.parent.name
    fig.suptitle(f"{scene} / {method}: geometry body is retained; children are local evidence only", weight="bold")
    save(fig, output, f"{method}_{scene}_ellipsoid_rows")
    return {"scene": scene, "method": method, "occupied": len(occupied), "free": len(free), "active_children": len(children)}


def timing_plot(run_dirs, output: Path) -> None:
    fig, axis = plt.subplots(figsize=(10, 4.5))
    for run in run_dirs:
        path = run / "timing_per_frame.csv"
        if not path.is_file():
            continue
        with path.open() as source:
            rows = list(csv.DictReader(source))
        x = np.arange(len(rows))
        for key, color in (("latency_s", "#222222"), ("integration_s", "#E45756"),
                           ("raycast_s", "#4C78A8")):
            if key in rows[0]:
                axis.plot(x, [float(row[key]) for row in rows], color=color,
                          alpha=.72, label=f"{run.parent.name} {key}")
    axis.set(xlabel="processed frame", ylabel="seconds", title="V2 timing breakdown (same frozen input/cache)")
    axis.grid(alpha=.2); axis.legend(fontsize=8, ncol=2)
    save(fig, output, "timing_breakdown")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    selected = runs(args.runs_root)
    summary = [ellipsoid_rows(run, args.output_dir) for run in selected
               if (run / "serialized_map" / "map.gmmap").is_file()]
    timing_plot(selected, args.output_dir)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
