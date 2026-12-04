#!/usr/bin/env python3
"""Assemble validated historical reproduction, sensitivity and identity ablation."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/data/external/kitti360Scripts"]
from gmmapro.evaluation.kitti360 import discover_windows, read_window_points


def import_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


audit = import_script("historical_audit", "audit-kitti360-historical-reproduction.py")
baseline = import_script("historical_baseline", "generate-kitti360-seq0000-baseline-report.py")
REPORT = ROOT / "reports/latest/outdoor_historical_reproduction"


def main():
    load = audit.load
    names = {"GMMap v22 frozen": "", "GMMap raw surface": "raw_surface", "RayFronts adapted": "rayfronts",
             "OVI sparse adapted": "ovi", "NACLIP-3D adapted": "naclip"}
    audits = {name: load(REPORT / folder / "audit.json") for name, folder in names.items()}
    native = load("/runs/kitti360-historical-instance-sensitivity-20260911/summary.json")
    candidate = load("/runs/kitti360-v45-identity-transfer-dev/summary.json")
    if any(d["status"] != "complete" or d["failures"] for d in [*audits.values(), native, candidate]):
        raise ValueError("all evaluations must finish successfully before publication")
    method_keys = {"GMMap raw surface": "gmmap_raw", "RayFronts adapted": "rayfronts",
                   "OVI sparse adapted": "ovi_sparse_adapter_eval", "NACLIP-3D adapted": "naclip_3d"}
    rows = {}
    for name, data in audits.items():
        row = {"semantic": data["projection_sensitivity"], "source": audit.record(REPORT / names[name] / "audit.json")}
        if name in method_keys:
            row["instance"] = native["methods"][method_keys[name]]["radii"]
        else:
            row["instance"] = {"2.0": {k: data["new_scores"][k] for k in ("AP25", "AP50", "AP50_to_95")}}
        rows[name] = row
    rows["GMMap v45 identity transfer"] = {"semantic": audits["GMMap v22 frozen"]["projection_sensitivity"],
        "instance": candidate["methods"]["gmmap_identity_transfer"]["radii"],
        "semantic_scores_reused_only_because_xyz_and_class_arrays_identical": candidate["geometry_and_semantics_exact"]}
    old_run = Path("/runs/kitti360-v22-instance-dev/appearance-selected-clean/seq0000/seed-0")
    new_run = Path("/runs/kitti360-v45-identity-transfer-online-repro/seq0000/seed-0")
    for filename in ("raw_predictions/gmmap.npz", "raw_predictions/gmmap_official_surface.npz",
                     "raw_predictions/gmmap_ellipsoids.npz", "maps/gmmap/semantic_table.npz"):
        if not all(audit.compare_arrays(old_run / filename, new_run / filename).values()):
            raise ValueError(f"full runner changed frozen geometry, raw identity or semantics: {filename}")
    scored = audit.official_scores(new_run)
    predicted_score = rows["GMMap v45 identity transfer"]["instance"]["2.0"]
    if scored["semantic_miou"] != rows["GMMap v22 frozen"]["semantic"]["2.0"]["semantic_miou"] or any(
        scored[k] != predicted_score[k] for k in ("AP25", "AP50", "AP50_to_95")
    ):
        raise ValueError("full 87-frame candidate does not match frozen-surface replay")
    windows = [w for w in discover_windows(Path("/data/datasets/kitti360"))
               if w.kind == "static" and w.relative_path in load(old_run / "manifest.json")["official_eval_windows"]]
    directories = {
        "GMMap v22 frozen": old_run / "official_predictions/gmmap/instance/static",
        "GMMap v45 identity transfer": Path("/runs/kitti360-v45-identity-transfer-dev/gmmap_identity_transfer/radius-2"),
        "GMMap raw surface": Path("/runs/kitti360-historical-instance-sensitivity-20260911/gmmap_raw/radius-2"),
    }
    per_window = {}
    for window in windows:
        gt = read_window_points(window.path)
        per_window[window.prediction_stem] = {}
        for name, directory in directories.items():
            labels = baseline.retained_prediction_ids(directory, window.prediction_stem)
            per_window[window.prediction_stem][name] = baseline.instance_diagnostics(gt, labels)
    for name in directories:
        values = [v[name] for v in per_window.values()]
        rows[name]["window_macro_diagnostics"] = {
            key: float(np.mean([v[key] for v in values])) for key in (
                "instance_miou_supplemental", "foreground_unlabeled_fraction", "fragmentation_error", "merge_error")}
    old_baselines = load(ROOT / "reports/latest/outdoor_kitti360_seq0000_baselines/aggregate.json")["methods"]
    for name, key in method_keys.items():
        key = {"ovi_sparse_adapter_eval": "ovi_sparse"}.get(key, key)
        if key in old_baselines:
            expected = old_baselines[key]
            measured = rows[name]
            if measured["semantic"]["2.0"]["semantic_miou"] != expected["semantic_miou_official"] or any(
                abs(measured["instance"]["2.0"][k] - expected[f"instance_{k.lower()}_official"]) > 1.e-12
                for k in ("AP25", "AP50")
            ):
                raise ValueError(f"baseline 2m mismatch: {name}")
    result = {"schema": "outdoor-historical-audit-aggregate-v1", "status": "validated", "methods": rows,
        "scope": "sequence0000 development, 87 frames, seed0, all four static windows; NOT held-out/full KITTI360",
        "per_window_diagnostics": per_window, "candidate_promoted": False,
        "candidate_decision": "AP50 improves but AP25 drops by over .07; keep frozen v22",
        "reproduction": {"exact_old_v22": True, "exact_v45_replay_vs_full_run": True},
        "seed_std": None, "scene_bootstrap_ci": None, "uncertainty": "one development drive/seed; overlapping windows are not independent scenes",
        "failures": [{"stage": "first archived-config launch", "reason": "legacy relative extends path; explicit archive loader fixed and tested"},
                     {"stage": "first sensitivity report JSON", "reason": "official absent-class NaN; preserved as null after strict JSON fix"}],
        "validated_code_sources": [audit.record(ROOT / p) for p in (
            "src/gmmapro/outdoor/surface_identity.py", "src/gmmapro/outdoor/config.py",
            "scripts/run-kitti360-semantic-benchmark.py", "scripts/evaluate-kitti360-frozen-instance-sensitivity.py",
            "configs/benchmark/kitti360_outdoor_v45_identity_transfer_dev.json")],
        "validation_logs": [audit.record(p) for p in (
            "/runs/kitti360-historical-final-tests-20260911.log",
            "/runs/kitti360-v45-identity-transfer-online-repro.log")],
        "source_code": audit.record(__file__)}
    (REPORT / "aggregate.json").write_text(json.dumps(audit.finite_json(result), indent=2, allow_nan=False) + "\n")
    for src, dst in (("/runs/kitti360-historical-instance-sensitivity-20260911/summary.json", "instance_sensitivity.json"),
                     ("/runs/kitti360-v45-identity-transfer-dev/summary.json", "v45_identity_transfer.json")):
        shutil.copy2(src, REPORT / dst)
    for filename in ("manifest.json", "resolved_config.json", "scene_metrics.json"):
        shutil.copy2(new_run / filename, REPORT / f"v45_{filename}")
    draw(rows, per_window)
    print(json.dumps({name: data.get("window_macro_diagnostics") for name, data in rows.items()}, indent=2))


def draw(rows, per_window):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(rows)
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    y = np.arange(len(names))
    for index, radius in enumerate(("0.5", "2.0")):
        for axis, key in zip(axes, ("semantic_miou", "AP25", "AP50")):
            values = []
            for name in names:
                source = rows[name]["semantic" if key == "semantic_miou" else "instance"]
                values.append(source.get(radius, {}).get(key, np.nan))
            axis.barh(y + (index - .5) * .35, values, height=.35, label=f"{radius} m")
            for location, value in enumerate(values):
                if not np.isfinite(value):
                    axis.text(.003, location + (index - .5) * .35, "not evaluated", va="center", fontsize=8)
            axis.set_title(key); axis.set_yticks(y, names if axis is axes[0] else []); axis.grid(axis="x", alpha=.15)
    axes[0].legend(); fig.suptitle("KITTI-360 seq0000, frozen surfaces; 2m main vs 0.5m sensitivity (NOT a selected new protocol)")
    fig.tight_layout(); fig.savefig(REPORT / "comparison_by_protocol.png", dpi=160); plt.close(fig)
    classes = [c for c, value in rows[names[0]]["semantic"]["2.0"]["per_class_iou"].items() if value is not None]
    values = np.array([[rows[name]["semantic"]["2.0"]["per_class_iou"].get(c) for name in names[:5]] for c in classes], dtype=float)
    fig, ax = plt.subplots(figsize=(11, 8)); im = ax.imshow(values, vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(np.arange(5), names[:5], rotation=22, ha="right"); ax.set_yticks(np.arange(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(5):
            ax.text(j, i, f"{values[i,j]:.2f}" if np.isfinite(values[i,j]) else "n/a", ha="center", va="center", color="white" if values[i,j] < .5 else "black")
    fig.colorbar(im, ax=ax); ax.set_title("SAME 2m protocol, per-class semantic IoU; ignored/absent classes excluded")
    fig.tight_layout(); fig.savefig(REPORT / "class_comparison_2m.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(17, 5))
    windows = list(per_window)
    for axis, key in zip(axes, ("instance_miou_supplemental", "foreground_unlabeled_fraction", "fragmentation_error", "merge_error")):
        delta = [per_window[w]["GMMap v45 identity transfer"][key] - per_window[w]["GMMap v22 frozen"][key] for w in windows]
        axis.bar(np.arange(len(windows)), delta)
        axis.axhline(0, color="black", lw=.6)
        axis.set_xticks(np.arange(len(windows)), [f"window {i+1}" for i in range(len(windows))], rotation=25)
        axis.set_title(key.replace("_supplemental", ""))
    fig.suptitle("v45 minus frozen v22; ALL four overlapping windows (not independent scenes)")
    fig.tight_layout(); fig.savefig(REPORT / "v45_window_deltas.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
