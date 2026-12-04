#!/usr/bin/env python3
"""Validate the frozen v25 versus index-refresh online development runs."""
from __future__ import annotations

import argparse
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reports/latest/indoor_v26_redecode/scene_wise.json"
OUT = ROOT / "reports/latest/indoor_v27_index_refresh"
SCENES = ("office0", "room0")
NEW = {
    "office0": Path("/runs/indoor-v27-index-refresh-full200-dev-r2/gmmap_ovi_instance_gmm/office0/seed-0"),
    "room0": Path("/runs/indoor-v27-index-refresh-room0-full200-dev-r2/gmmap_ovi_instance_gmm/room0/seed-0"),
}
FAILED = {
    s: Path(str(p).replace("-dev-r2/", "-dev/")) for s, p in NEW.items()
}
METHODS = ("ovi_tsdf", "ovo_slam", "old_causal_gmmap", "indoor_online_v7",
           "indoor_online_v25", "ovi_label_gmm_oracle", "indoor_v26_frozen_redecode",
           "indoor_v27_index_refresh")
DISPLAY = ("OVI", "OVO-SLAM", "old causal", "v7", "v25", "OVI-label oracle", "v26 max", "v27 index refresh")
METRICS = ("instance_miou", "instance_ap25", "instance_ap50", "instance_ap75",
           "semantic_miou", "semantic_fmiou", "semantic_macc",
           "semantic_instance_ap25", "semantic_instance_ap50", "semantic_instance_ap_all")
DIAGS = ("foreground_unlabeled_fraction", "fragmentation_error", "merge_error")


def read(path):
    return json.loads(Path(path).read_text())


def artifact(path):
    path = Path(path).resolve()
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def config_pair(before, after):
    """Only output location and physical GPU may differ in resolved settings."""
    differences = {}
    for section, allowed in (("arguments", {"result_folder"}),
                             ("derived", {"cuda_visible_devices"})):
        left, right = before[section], after[section]
        diff = {k: [left.get(k), right.get(k)] for k in left.keys() | right.keys()
                if left.get(k) != right.get(k)}
        if set(diff) - allowed:
            raise ValueError(f"unexpected resolved {section} differences: {diff}")
        differences[section] = diff
    if after["derived"]["frame_ids"] != list(range(0, 2000, 10)):
        raise ValueError("not the frozen 200 selected frames")
    return differences


def descriptive(values):
    values = np.asarray(values, np.float64)
    if len(values) != 2 or not np.all(np.isfinite(values)):
        raise ValueError("exactly two finite scene values required")
    # Enumerate all four ordered two-scene bootstrap draws exactly.
    boot = ((values[:, None] + values[None, :]) / 2).ravel()
    return {"scene_mean": float(values.mean()), "scene_std_ddof1": float(values.std(ddof=1)),
            "scene_bootstrap_95_ci": np.quantile(boot, [.025, .975]).tolist(),
            "seed_std": None, "seeds": [0], "n_scenes": 2}


def numeric_rows(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["frame_id"]) for row in rows] != list(range(0, 2000, 10)):
        raise ValueError(f"missing or reordered timing frames: {path}")
    return {k: np.asarray([float(row[k]) for row in rows]) for k in rows[0]}


def brief_timing(run):
    rows = numeric_rows(run / "timing_per_frame.csv")
    return {k: {"mean": float(v.mean()), "p50": float(np.median(v)),
                "p95": float(np.quantile(v, .95))}
            for k, v in rows.items() if k != "frame_id"}


def color_ids(labels):
    labels = np.asarray(labels, np.uint64)
    rgb = np.stack([((labels * 2654435761) >> shift) & 255 for shift in (0, 8, 16)], axis=1)
    rgb = rgb.astype(float) / 255
    rgb[labels == 0] = .85
    return rgb


def ply_points(path):
    v = PlyData.read(str(path))["vertex"].data
    xyz = np.column_stack([v[k] for k in ("x", "y", "z")])
    for key in ("label", "instance", "instance_id"):
        if key in v.dtype.names:
            return xyz, v[key]
    raise ValueError(f"no identity label: {path}")


def ellipse(axis, mean, covariance, color, alpha):
    cov = np.asarray(covariance)[np.ix_([0, 2], [0, 2])]
    values, vectors = np.linalg.eigh(cov)
    order = np.argsort(values)[::-1]
    vector = vectors[:, order[0]]
    axis.add_patch(Ellipse(np.asarray(mean)[[0, 2]],
                          4 * np.sqrt(max(values[order[0]], 0)),
                          4 * np.sqrt(max(values[order[1]], 0)),
                          angle=np.degrees(np.arctan2(vector[1], vector[0])),
                          fill=False, edgecolor=color, linewidth=.35, alpha=alpha))


def qualitative(rows, output):
    from gmmapro.backends.gmmap_instance import AssociationConfig, GMMapInstanceBackend
    from gmmapro.evaluation.gmm_compression import load_model
    records = []
    for scene in SCENES:
        current = next(r for r in rows if r["scene"] == scene and r["condition"] == METHODS[-1])
        old = next(r for r in rows if r["scene"] == scene and r["condition"] == "indoor_online_v25")
        fig, axes = plt.subplots(4, 2, figsize=(12, 16))
        gt, _ = ply_points(current["inputs"]["gt_instance"])
        limits = [(float(gt[:, i].min()) - .15, float(gt[:, i].max()) + .15) for i in (0, 2)]
        for col, row in enumerate((old, current)):
            run = Path(row["source"]).parent
            for axis, key in ((axes[0, col], "pred_instance"), (axes[1, col], "pred_semantic")):
                xyz, labels = ply_points(row["inputs"][key])
                select = np.linspace(0, len(xyz) - 1, min(len(xyz), 100000), dtype=int)
                axis.scatter(xyz[select, 0], xyz[select, 2], c=color_ids(labels[select]),
                             s=.12, linewidths=0, rasterized=True)
                axis.set_title(f"{row['condition']} / {key}")
            native_path, model_path = run / "serialized_map/map.gmmap", run / "serialized_map/lineage_instance_gmm.bin"
            backend = GMMapInstanceBackend.from_saved_native_map(str(native_path), config=AssociationConfig())
            counts = {}
            for occupied, color, limit in ((True, "#2878B5", 1500), (False, "#999999", 600)):
                components = backend._map.query_components(np.full(3, -1e6, np.float32), np.full(3, 1e6, np.float32), occupied)
                counts["occupied" if occupied else "free"] = len(components)
                for component in components[::max(1, int(np.ceil(len(components) / limit)))]:
                    ellipse(axes[2, col], component["mean"], component["covariance"], color, .3)
            model = load_model(model_path)
            for rec in model.records:
                upper = rec["covariance_upper"]
                covariance = np.array([[upper[0], upper[1], upper[2]],
                                       [upper[1], upper[3], upper[4]], [upper[2], upper[4], upper[5]]])
                ellipse(axes[3, col], rec["mean"], covariance, color_ids([rec["label"]])[0], .5)
            axes[2, col].set_title(f"occupied blue / free gray; 2σ ({counts})")
            axes[3, col].set_title(f"independent instance GMM; 2σ ({len(model.records)} components)")
            records.append({"scene": scene, "condition": row["condition"], "native": artifact(native_path),
                            "model": artifact(model_path), "component_counts": counts})
        for axis in axes.flat:
            axis.set_xlim(*limits[0]); axis.set_ylim(*limits[1]); axis.set_aspect("equal")
            axis.set_xlabel("world x [m]"); axis.set_ylabel("world z [m]"); axis.grid(alpha=.1)
        fig.suptitle(f"{scene}, seed 0, fixed XZ view; identity colors are not GT-matched; no axis inversion")
        fig.tight_layout(); fig.savefig(output / f"qualitative_{scene}.png", dpi=160); plt.close(fig)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)
    reference = read(REFERENCE)
    rows = []
    for row in reference["rows"]:
        if row["condition"] in METHODS[:-1] and row["seed"] == 0 and row["scene"] in SCENES:
            if row["status"] != "success":
                raise ValueError(f"failed reference row: {row['condition']} {row['scene']}")
            if artifact(row["source"])["sha256"] != row["source_sha256"]:
                raise ValueError(f"changed reference: {row['source']}")
            rows.append(row.copy())
    if len(rows) != 14:
        raise ValueError("expected seven historical methods and two seed-0 scenes")
    audits, failures, timings = {}, [], {}
    for scene in SCENES:
        run = NEW[scene]
        metrics = read(run / "scene_metrics.json")
        performance = read(run / "performance.json")
        if metrics["status"] != "success" or performance["completed_frames"] != 200:
            raise ValueError(f"incomplete current run: {run}")
        if (metrics["scene"], metrics["seed"]) != (scene, 0):
            raise ValueError("scene/seed mismatch")
        if sorted(p.stem for p in (run / "predictions").glob("*.npy")) != [f"{i:06d}" for i in range(0, 2000, 10)]:
            raise ValueError("missing or extra per-frame predictions")
        old = next(r for r in rows if r["condition"] == "indoor_online_v25" and r["scene"] == scene)
        oldrun = Path(old["source"]).parent
        config_before = yaml.safe_load((oldrun / "config.resolved.yaml").read_text())
        config_after = yaml.safe_load((run / "config.resolved.yaml").read_text())
        differences = config_pair(config_before, config_after)
        newrow = {"scene": scene, "seed": 0, "condition": METHODS[-1], "status": "success",
                  "source": str(run / "scene_metrics.json"), "source_sha256": artifact(run / "scene_metrics.json")["sha256"],
                  "metrics": metrics["metrics"], "inputs": metrics["inputs"],
                  "diagnostics": metrics["instance_partition_diagnostics"]["fragmentation_merge"],
                  "performance": performance,
                  "semantic_per_class": metrics["semantic_per_class"],
                  "semantic_instance_per_class": metrics["semantic_instance_per_class"]}
        for path in newrow["inputs"].values():
            if not Path(path).is_file():
                raise ValueError(f"missing raw prediction/GT: {path}")
        if any(newrow["inputs"][k] != old["inputs"][k] for k in ("gt_instance", "gt_semantic")):
            raise ValueError("different evaluation GT")
        rows.append(newrow)
        timings[scene] = {"v25": brief_timing(oldrun), "v27": brief_timing(run)}
        audits[scene] = {"resolved_differences": differences,
                         "settings_identical_except_output_and_gpu": True,
                         "historical_environment_not_identical": True,
                         "artifacts": {str(p.relative_to(run)): artifact(p) for p in (
                             run / "launcher.resolved.json", run / "config.resolved.yaml",
                             run / "performance.json", run / "scene_metrics.json",
                             run / "manifest/root-source.sha256", run / "manifest/git-OVI-MAP.txt",
                             run / "manifest/git-GMMap.txt", run / "timing_per_frame.csv")}}
        log = FAILED[scene] / "logs/mapping.log"
        if not log.is_file():
            raise ValueError("missing preserved failed attempt")
        failures.append({"scene": scene, "run": str(FAILED[scene]), "phase": "before_frame_0",
                         "cause": "native_config_from_camera positional-argument drift; fixed with keyword arguments",
                         "log": artifact(log), "retry": str(run)})
    summary = {}
    for method, display in zip(METHODS, DISPLAY):
        select = [r for r in rows if r["condition"] == method]
        if len(select) != 2:
            raise ValueError(f"missing paired scenes: {method}")
        summary[method] = {"name": display, **{k: descriptive([r["metrics"][k] for r in select]) for k in METRICS}}
    deltas = {}
    for scene in SCENES:
        before = next(r for r in rows if r["condition"] == "indoor_online_v25" and r["scene"] == scene)
        after = next(r for r in rows if r["condition"] == METHODS[-1] and r["scene"] == scene)
        deltas[scene] = {k: after["metrics"][k] - before["metrics"][k] for k in METRICS}
        deltas[scene].update({k: after["diagnostics"][k] - before["diagnostics"][k] for k in DIAGS})
    write(out / "scene_wise.json", {"scope": "two development scenes, 200 selected frames, seed 0 only",
                                   "rows": rows, "paired_v27_minus_v25": deltas, "audits": audits, "failures": failures})
    write(out / "aggregate.json", {"methods": summary, "paired_v27_minus_v25": {
        k: descriptive([deltas[s][k] for s in SCENES]) for k in METRICS + DIAGS},
        "uncertainty": "Two-scene descriptive bootstrap only; seed variance unavailable; not held-out or robust superiority evidence."})
    write(out / "timing.json", timings)
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for ax, key in zip(axes.flat, METRICS):
        ax.bar(np.arange(len(METHODS)), [summary[m][key]["scene_mean"] for m in METHODS])
        ax.set_xticks(np.arange(len(METHODS)), DISPLAY, rotation=50, ha="right"); ax.set_title(key.replace("instance_ap", "instance_mP")); ax.grid(axis="y", alpha=.2)
    fig.suptitle("Paired office0 / room0, seed 0 only; historical references not rerun")
    fig.tight_layout(); fig.savefig(out / "01_metrics.png", dpi=170); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    keys = ("latency_s", "integration_s", "raycast_s", "vlm_s")
    for ax, scene in zip(axes, SCENES):
        for offset, method in ((-.18, "v25"), (.18, "v27")):
            ax.bar(np.arange(len(keys)) + offset, [timings[scene][method][k]["mean"] for k in keys], .36, label=method)
        ax.set_xticks(np.arange(len(keys)), keys, rotation=25); ax.set_title(scene); ax.set_ylabel("seconds / selected frame"); ax.legend()
    fig.suptitle("Stage means; historical host load differs, not a controlled speedup")
    fig.tight_layout(); fig.savefig(out / "02_timing.png", dpi=170); plt.close(fig)
    geometry = qualitative(rows, out)
    lines = ["# Indoor v27 — incremental index lifecycle validation", "",
             "Two development scenes, 200 selected frames each, seed 0. Frozen v25 parameters and input paths; only output path and room0 physical GPU differ in resolved settings. Historical source/environment changes are recorded, so small metric changes cannot be attributed exclusively to the index fix.", "",
             "| method | inst mIoU | mP25 | mP50 | mP75 | sem mIoU | f-mIoU | mAcc | SI-AP25 | SI-AP50 | SI-APall |",
             "|---|" + "---:|" * len(METRICS)]
    for method in METHODS:
        lines.append("| " + summary[method]["name"] + " | " + " | ".join(f"{summary[method][k]['scene_mean']:.4f}" for k in METRICS) + " |")
    lines += ["", "Instance mP columns preserve OVI's released threshold-precision/AP aliases, not area-under-PR AP. SI-AP is the official semantic-instance evaluator. f-mIoU uses GT-frequency weighting, including background where present.", "",
              "![metrics](01_metrics.png)", "", "## Paired changes against v25", "",
              "| scene | inst mIoU | mP50 | mP75 | sem mIoU | unlabeled | fragment | merge |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for scene in SCENES:
        lines.append("| " + scene + " | " + " | ".join(f"{deltas[scene][k]:+.5f}" for k in ("instance_miou", "instance_ap50", "instance_ap75", "semantic_miou") + DIAGS) + " |")
    lines += ["", "No accuracy-superiority claim or new threshold selection follows from this correctness fix. Cross-scene mean/std and exact two-scene bootstrap are in aggregate.json; seed uncertainty requires additional seeds and is not fabricated.", "",
              "## Runtime and storage limits", "", "![timing](02_timing.png)", "",
              "The compact GMM export is not the whole online system: performance.json retains OVI TSDF/LabelVoxel shadow bytes, observation state, object table, peak RSS/VRAM and surface cost. The current method remains an OVI-online identity + incremental GMM common-surface condition, not a complete removal of TSDF. Native depth time excludes the much larger lineage-cell/model update. Cached front-end timing is not full sensor-to-map latency.", "",
              "## Fixed qualitative views", "", "Rows are instance labels, semantic labels, native occupied/free ellipsoids and instance-conditioned GMM ellipsoids; columns are v25/current. Colors are deterministic, not identity-aligned to GT; read JSON matching diagnostics for errors.", "",
              "![office0](qualitative_office0.png)", "", "![room0](qualitative_room0.png)", "",
              "## Failures and reproducibility", "", "Both initial launches failed before frame 0 due to native camera API positional argument drift. They remain recorded in scene_wise.json; corrected runs use separate -r2 paths. No failed scene is discarded.", "",
              "Raw predictions, launcher/config, source manifests and timing stay at the absolute /runs paths in scene_wise.json. This report is regenerated without rerunning mapping:", "", "```bash", "OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/generate-indoor-v27-index-report.py", "```", ""]
    (out / "README.md").write_text("\n".join(lines))
    write(out / "manifest.json", {"status": "complete", "reference": artifact(REFERENCE),
                                   "generator": artifact(__file__), "inputs": audits, "geometry": geometry,
                                   "outputs": {p.name: artifact(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"}, "failures": failures})
    print(out)


if __name__ == "__main__":
    main()
