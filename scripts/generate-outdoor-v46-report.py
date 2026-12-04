#!/usr/bin/env python3
"""Validate frozen two-dataset local-support ablations, without selecting protocols."""
from pathlib import Path
import importlib.util
import json
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/data/external/kitti360Scripts"]
from gmmapro.outdoor import gaussian_semantic_config_from_mapping
from gmmapro.evaluation.kitti360 import discover_windows, read_window_points
from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES
from dataclasses import asdict


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


audit = module("audit_v46", "audit-kitti360-historical-reproduction.py")
diagnostic = module("diagnostic_v46", "generate-kitti360-seq0000-baseline-report.py")
sk = module("sk_v46", "generate-outdoor-v39-graph-report.py")
OUT = ROOT / "reports/latest/outdoor_v46_committed_support"
RUNS = {
    "KITTI360": {
        "control": Path("/runs/kitti360-v22-current-code-repro-20260911/seq0000/seed-0"),
        "v46": Path("/runs/kitti360-v46-committed-support-dev/seq0000/seed-0"),
    },
    "SemanticKITTI": {
        "control": Path("/runs/semantickitti-v46-control-dev100/seq08/seed-0"),
        "v46": Path("/runs/semantickitti-v46-committed-support-dev100/seq08/seed-0"),
    },
}
load = audit.load


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(audit.finite_json(value), indent=2, allow_nan=False) + "\n")


def validate_pair(runs):
    a, b = runs["control"], runs["v46"]
    manifests = [load(p / "manifest.json") for p in (a, b)]
    if any(m.get("failures") for m in manifests):
        raise ValueError("failed run; do not silently exclude")
    for key in ("sequence", "selected_frames", "geometry_source", "semantic_source"):
        if manifests[0].get(key) != manifests[1].get(key):
            raise ValueError(f"paired manifest mismatch: {key}")
    ca, cb = [load(p / "resolved_config.json") for p in (a, b)]
    for key in ("dataset", "input", "segmentation", "evaluation"):
        if ca.get(key) != cb.get(key):
            raise ValueError(f"paired config mismatch: {key}")
    ga, gb = [asdict(gaussian_semantic_config_from_mapping(c["gmmap"])) for c in (ca, cb)]
    differences = {k: [ga[k], gb[k]] for k in ga if ga[k] != gb[k]}
    if differences != {"region_surface_local_override": [False, True],
                       "region_surface_override_sources": ["seeds", "committed_support"]}:
        raise ValueError(f"unexpected algorithm differences: {differences}")
    exact = {}
    for filename in ("raw_predictions/gmmap_ellipsoids.npz", "maps/gmmap/semantic_table.npz",
                     "maps/gmmap/semantic_local_modes.npz", "maps/gmmap/semantic_region_seeds.npz",
                     "maps/gmmap/semantic_regions.npz"):
        same = audit.compare_arrays(a / filename, b / filename)
        if not all(same.values()):
            raise ValueError(f"persistent evidence or geometry changed: {filename}")
        exact[filename] = {"all_arrays_exact": True, "control": audit.record(a / filename),
                           "candidate": audit.record(b / filename)}
    ma, mb = [audit.record(p / "maps/gmmap/map.gmmap") for p in (a, b)]
    if ma["sha256"] != mb["sha256"]:
        raise ValueError("native map changed")
    exact["native_map"] = {"control": ma, "candidate": mb, "bytes_exact": True}
    return {"config_difference": differences, "persistent_state": exact,
            "frames": manifests[0]["selected_frames"], "sequence": manifests[0]["sequence"]}


def summarize(dataset, name, run):
    metrics = load(run / "scene_metrics.json")["gmmap"]
    record = {"source_run": str(run), "all_mapping_metrics": metrics, "sources": {
        f: audit.record(run / f) for f in ("manifest.json", "resolved_config.json", "scene_metrics.json")}}
    if dataset == "KITTI360":
        record["scores"] = audit.official_scores(run)
        manifest = load(run / "manifest.json")
        windows = [w for w in discover_windows(Path("/data/datasets/kitti360"))
                   if w.kind == "static" and w.relative_path in manifest["official_eval_windows"]]
        if len(windows) != 4:
            raise ValueError("expected all four original static development windows")
        rows = {}
        for window in windows:
            gt = read_window_points(window.path)
            predicted = diagnostic.retained_prediction_ids(
                run / "official_predictions/gmmap/instance/static", window.prediction_stem)
            rows[window.prediction_stem] = diagnostic.instance_diagnostics(gt, predicted)
        record["per_window_instance"] = rows
        record["instance_window_macro"] = {
            k: float(np.mean([r[k] for r in rows.values()])) for k in
            ("instance_miou_supplemental", "foreground_unlabeled_fraction", "fragmentation_error", "merge_error")}
    else:
        api_root = Path("/runs/semantickitti-v46-official-subsets") / ("control" if name == "control" else "committed-support")
        manifest = load(api_root / "manifest.json")
        api = load(api_root / "official_api/summary.json")
        if manifest["status"] != "complete" or any(r["returncode"] for r in api["commands"]):
            raise ValueError("official API incomplete")
        if manifest["source_run_manifest"] != audit.record(run / "manifest.json"):
            raise ValueError("official API run source changed")
        brief = sk.semantic_brief(metrics["semantic_official"])
        if abs(brief["fixed19_miou"] - api["scores"]["semantic"]["iou_mean"]) > 1e-12:
            raise ValueError("official mIoU disagrees with local confusion")
        record.update(semantic=brief, official_subset=api["scores"])
        record["sources"]["official_api"] = audit.record(api_root / "official_api/summary.json")
    return record


def figures(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    for axis, dataset in zip(axes, RUNS):
        pair = rows[dataset]
        if dataset == "KITTI360":
            classes = [k for k, v in pair["control"]["scores"]["per_class_semantic_iou"].items() if np.isfinite(v)]
            values = [[r["scores"]["per_class_semantic_iou"][k] for k in classes] for r in pair.values()]
        else:
            classes = OFFICIAL_CLASS_NAMES[1:]
            values = [r["semantic"]["class_iou"] for r in pair.values()]
        y = np.arange(len(classes))
        for offset, name, vals in zip((-.17, .17), pair, values):
            axis.barh(y + offset, vals, height=.33, label=name)
        axis.set_yticks(y, classes); axis.invert_yaxis(); axis.set_xlim(0, 1)
        axis.set_title(dataset + " (separate frozen protocol)"); axis.legend()
    fig.tight_layout(); fig.savefig(OUT / "per_class_iou.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, dataset in zip(axes, RUNS):
        for index, (name, row) in enumerate(rows[dataset].items()):
            metrics = row["all_mapping_metrics"]
            timing = metrics["timing_s" if dataset == "KITTI360" else "integration_s"]
            axis.bar(np.arange(3)+(index-.5)*.3, [timing[k] for k in ("mean", "p50", "p95")], width=.3, label=name)
        axis.set_xticks(range(3), ("mean", "P50", "P95")); axis.set_ylabel("seconds / frame")
        axis.set_title(dataset + " cached mapping (NOT end-to-end)"); axis.legend()
    fig.tight_layout(); fig.savefig(OUT / "mapping_timing.png", dpi=160); plt.close(fig)
    # Deterministic spatial sample, preserve XY metric aspect and 2-sigma scale.
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    for col, (dataset, runs) in enumerate(RUNS.items()):
        run = runs["v46"]
        g = sk.archive(run / "raw_predictions/gmmap_ellipsoids.npz")
        rotation, translation = np.eye(3), np.zeros(3)
        coordinates = "world"
        if dataset == "SemanticKITTI":
            dataset_api = sk.SemanticKittiDataset(sk.SemanticKittiDatasetConfig(
                root=Path("/data/datasets/semantic_kitti"), sequence=8, start=0, end=100,
                require_images=False))
            transform = np.linalg.inv(dataset_api._world_from_cam0[0] @ dataset_api._velo_to_cam0)
            rotation, translation = transform[:3,:3], transform[:3,3]
            coordinates = "initial LiDAR"
        # SemanticKITTI poses use an initial CAMERA world frame (y down).
        # A literal world-XY plot is a side view, not a bird's-eye view.
        g["means"] = g["means"] @ rotation.T + translation
        g["covariances"] = rotation[None] @ g["covariances"] @ rotation.T[None]
        for free, color in ((False, "#2878B5"), (True, "#999999")):
            ids = np.flatnonzero(g["is_free"] == free)
            ids = ids[::max(1, int(np.ceil(len(ids)/900)))]
            for i in ids:
                sk.ellipse(axes[0, col], g["means"][i], g["covariances"][i], color)
        m = sk.archive(run / "maps/gmmap/semantic_local_modes.npz")
        ids = np.flatnonzero(m["states"] == 1)
        ids = ids[::max(1, int(np.ceil(len(ids)/1500)))]
        for i in ids:
            u = m["spatial_mode_covariance_upper"][i]
            cov = np.array([[u[0],u[1],u[2]],[u[1],u[3],u[4]],[u[2],u[4],u[5]]])
            sk.ellipse(axes[1, col], rotation @ m["spatial_mode_means"][i] + translation,
                       rotation @ cov @ rotation.T, sk.colors([m["class_ids"][i]])[0])
        lo, hi = np.min(g["means"],axis=0), np.max(g["means"],axis=0)
        for axis in axes[:,col]:
            axis.set_xlim(lo[0]-2, hi[0]+2); axis.set_ylim(lo[1]-2, hi[1]+2)
            axis.set_aspect("equal"); axis.set_xlabel(coordinates + " x [m]"); axis.set_ylabel(coordinates + " y [m]")
        axes[0,col].set_title(dataset + ": occupied blue / free gray, 2σ")
        axes[1,col].set_title("active local modes, 2σ; deterministic subsampling")
    fig.tight_layout(); fig.savefig(OUT / "occupied_free_and_local_modes.png", dpi=160); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, checks = {}, {}
    for dataset, runs in RUNS.items():
        checks[dataset] = validate_pair(runs)
        rows[dataset] = {name: summarize(dataset, name, run) for name, run in runs.items()}
        for name, run in runs.items():
            folder = OUT / "provenance" / dataset / name
            folder.mkdir(parents=True, exist_ok=True)
            for file in ("manifest.json", "resolved_config.json", "scene_metrics.json"):
                shutil.copy2(run / file, folder / file)
    baselines = {
        "KITTI360": load(ROOT / "reports/latest/outdoor_historical_reproduction/aggregate.json")["methods"],
        "SemanticKITTI_RayFronts80m": load(ROOT / "reports/latest/outdoor_v35_taxonomy_performance/scene_wise.json")["rayfronts_semantic_adapter"],
    }
    write(OUT / "scene_wise.json", {"status": "validated", "runs": rows, "paired_audit": checks,
        "baselines": baselines, "missing_baselines": ["FindAnything valid native mapping", "SemanticKITTI OVI/NACLIP matched 100-frame runs"],
        "failures": [{"method": "FindAnything", "reason": "official FoundationStereo config and separately attempted model both failed download quota; no valid full baseline"},
                     {"stage": "first report assembly", "reason": "legacy baseline key mismatch; corrected key and reran validation, no inference rerun"}]})
    changes = {}
    for dataset, pair in rows.items():
        a, b = pair["control"], pair["v46"]
        if dataset == "KITTI360":
            changes[dataset] = {k: b["scores"][k]-a["scores"][k] for k in ("semantic_miou", "AP25", "AP50", "AP50_to_95")}
            changes[dataset].update({k: b["instance_window_macro"][k]-a["instance_window_macro"][k] for k in a["instance_window_macro"]})
        else:
            changes[dataset] = {k: b["semantic"][k]-a["semantic"][k] for k in ("fixed19_miou", "fmiou", "accuracy_all_valid_gt", "unlabeled")}
            for k in ("matched_instance_miou", "one_to_one_f1_25", "one_to_one_f1_50", "one_to_one_f1_75"):
                changes[dataset][k] = b["all_mapping_metrics"]["instance_official_scan_macro"][k]-a["all_mapping_metrics"]["instance_official_scan_macro"][k]
    write(OUT / "aggregate.json", {"scope": "two DIFFERENT development datasets/protocols, one sequence/seed each; never pool scores",
        "paired_deltas": changes, "scene_std": None, "seed_std": None, "scene_bootstrap_ci95": None,
        "decision": "retain frozen defaults: KITTI360 no measured gain; SemanticKITTI tiny local gain is not significant superiority",
        "candidate_promoted": False, "both_datasets_significantly_improved": False,
        "test_log": audit.record("/runs/outdoor-v46-final-tests-20260912.log"), "report_script": audit.record(__file__)})
    for name in ("official-small-download-20260912", "official-small-model-download-20260912"):
        source = Path("/runs/findanything-stereo-preflight") / name / "manifest.json"
        write(OUT / "baseline_failures" / f"{name}.json", load(source))
    figures(rows)
    print(json.dumps(changes, indent=2))


if __name__ == "__main__":
    main()
