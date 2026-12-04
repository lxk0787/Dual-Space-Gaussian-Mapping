#!/usr/bin/env python3
"""Report frozen seq08 engineering/development results; never run or tune models."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("public_report", ROOT / "scripts/generate-semantickitti-public-report.py")
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize(run):
    run = Path(run)
    manifest = read(run / "manifest.json")
    payload = read(run / "scene_metrics.json")["gmmap"]
    frames = read(run / "frame_timing.json")
    semantic = payload["semantic_official"]
    confusion = np.asarray(semantic["confusion"], np.float64)
    target = np.asarray(semantic["target_points"], np.float64)
    unlabeled = confusion[-1, :19]
    diag = np.diag(confusion)[:19]
    metrics = helper.extract_metrics(payload)
    for old, new in (
        ("official_semantic_macc", "official_semantic_macc_present_classes"),
        ("findanything_semantic_miou", "findanything_semantic_miou_present_classes"),
        ("findanything_semantic_macc", "findanything_semantic_macc_present_classes"),
    ):
        if old in metrics:
            metrics[new] = metrics.pop(old)
    metrics["official_semantic_macc_fixed19"] = float(np.mean(semantic["class_recall"]))
    metrics["unlabeled_fraction"] = float(unlabeled.sum() / max(target.sum(), 1))
    stages = ["gmmap_integration_s", "online_instance_s", "segmentation_s", "object_language_bank_s"]
    partial_latency = np.asarray([sum(frame.get(key, 0) for key in stages) for frame in frames])
    stage_timing = {key: {"mean": float(np.mean([frame.get(key, 0) for frame in frames])),
                         "p95": float(np.percentile([frame.get(key, 0) for frame in frames], 95))} for key in stages}
    stage_timing["measured_stage_sum_not_end_to_end"] = {
        "mean": float(partial_latency.mean()), "p50": float(np.percentile(partial_latency, 50)),
        "p95": float(np.percentile(partial_latency, 95)),
        "excludes": "dataset IO, cached eSAM generation, initialization, final export/projection/evaluation"}
    serialized = dict(payload["serialized"])
    query_files = sorted((run / "maps/gmmap").glob("*")) + [run / "raw_predictions/gmmap.npz"]
    bundle = {str(p.relative_to(run)): p.stat().st_size for p in query_files if p.is_file()}
    return {
        "run": str(run), "frames": manifest["selected_frames"], "seed": manifest["seed"],
        "metrics": metrics, "class_iou": semantic["class_iou"],
        "class_gt_points": target.tolist(),
        "class_unlabeled_fraction": np.divide(unlabeled, target, out=np.zeros(19), where=target > 0).tolist(),
        "class_wrong_fraction": np.divide(target - unlabeled - diag, target, out=np.zeros(19), where=target > 0).tolist(),
        "stage_timing": stage_timing, "frame_timing": frames,
        "range": payload.get("multiscale_range"), "statistics": payload["statistics"],
        "decoder": payload.get("decoder"), "serialized": serialized,
        "query_bundle_files_bytes": bundle, "query_bundle_total_bytes": sum(bundle.values()),
        "peak_rss_bytes": manifest.get("peak_rss_bytes"), "peak_vram_bytes": manifest.get("peak_vram_bytes"),
        "object_support_index": payload.get("object_support_index"),
        "object_language_bank": payload.get("object_language_bank"),
        "frontend_routing": manifest.get("semantic_routing"),
        "failures": manifest["failures"],
        "source_files": {name: {"path": str(run/name), "sha256": sha(run/name)} for name in
                         ("scene_metrics.json", "manifest.json", "resolved_config.json", "frame_timing.json")},
        "native_geometry_sha256": sha(run / "maps/gmmap/map.gmmap"),
    }


def plot(rows, ray, out):
    names = list(rows)
    fields = ["official_semantic_miou", "official_semantic_fmiou", "official_instance_miou", "official_instance_f1_25", "official_instance_f1_50"]
    labels = ["semantic mIoU / fixed 19", "f-mIoU", "instance mIoU", "instance F1@25", "instance F1@50"]
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.5))
    for ax, field, title in zip(axes, fields, labels):
        values = [rows[n]["metrics"][field] for n in names]
        bars = ax.bar(np.arange(len(names)), values)
        ax.bar_label(bars, fmt="%.4f", fontsize=8)
        if field in ("official_semantic_miou", "official_semantic_fmiou"):
            key = "semantic_miou" if field.endswith("_miou") else "semantic_fmiou"
            ax.axhline(ray[key], color="black", linestyle="--", label="RayFronts adapter")
            ax.legend(fontsize=7)
        ax.set_xticks(np.arange(len(names)), names, rotation=25, ha="right")
        ax.set_title(title, fontsize=10); ax.set_ylim(0, max(values + [.1]) * 1.25); ax.grid(axis="y", alpha=.2)
    fig.suptitle("SemanticKITTI-08 · first 100 selected frames · seed 0 · development only")
    helper.savefig(fig, out / "01_metrics.png")
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    for name, row in rows.items():
        times = row["frame_timing"]
        axes[0].plot([v["frame_id"] for v in times], [v["gmmap_integration_s"] for v in times], label=name)
        axes[1].plot(np.arange(19), row["class_iou"], marker=".", label=name)
    axes[0].axhline(.1, linestyle="--", color="black", label="100 ms entire-frame target (not stage budget)")
    axes[0].set(xlabel="selected frame", ylabel="integration seconds", title="Mapping only — not full system FPS")
    axes[1].plot(np.arange(19), ray["class_iou"], marker="x", label="RayFronts 80m adapter")
    axes[1].set_xticks(np.arange(19), helper.CLASS_NAMES, rotation=35, ha="right")
    axes[1].set(ylabel="class IoU", title="Absent GT classes remain in the fixed-19 headline")
    for ax in axes: ax.grid(alpha=.2); ax.legend(fontsize=8)
    helper.savefig(fig, out / "02_timing_and_classes.png")
    fig, axes = plt.subplots(1, len(names), figsize=(6 * len(names), 6))
    for ax, name in zip(np.atleast_1d(axes), names):
        row = rows[name]; x = np.arange(19)
        missing = np.asarray(row["class_unlabeled_fraction"])
        wrong = np.asarray(row["class_wrong_fraction"])
        correct = np.where(np.asarray(row["class_gt_points"]) > 0, 1 - missing - wrong, 0)
        ax.barh(x, correct, label="correct"); ax.barh(x, wrong, left=correct, label="wrong class")
        ax.barh(x, missing, left=correct+wrong, label="unlabeled")
        ax.set_yticks(x, helper.CLASS_NAMES); ax.set(xlim=(0,1), title=name, xlabel="fraction of GT points")
        ax.legend(fontsize=8)
    helper.savefig(fig, out / "03_missing_vs_wrong.png")
    # The shared public-report plot assumes world z-up. SemanticKITTI poses use
    # the reference camera frame, so use the companion qualitative script's
    # explicit world-to-current-LiDAR transform instead of plotting world XY.


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, help="NAME=/runs/.../seq08/seed-0")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/latest/outdoor_v35_taxonomy_performance")
    args = parser.parse_args()
    out = args.output; out.mkdir(parents=True, exist_ok=True)
    rows = {name: summarize(path) for name, path in (v.split("=", 1) for v in args.run)}
    signatures = {(tuple(row["frames"]), row["seed"]) for row in rows.values()}
    if signatures != {(tuple(range(100)), 0)}:
        raise ValueError("this report requires exactly seq08 0:100:1 seed0 for every row")
    for row in rows.values():
        if read(Path(row["run"]) / "manifest.json")["sequence"] != 8:
            raise ValueError("development sequence mismatch")
    old = read(ROOT / "reports/latest/ellipsoid_system_review/outdoor_upgrade/scene_wise.json")
    ray = old["matched_range_baselines"]["RayFronts / 80m / voxel 0.5"]
    baseline = next(iter(rows.values()))
    paired = {name: {key: value - baseline["metrics"][key] for key, value in row["metrics"].items() if key in baseline["metrics"]}
              for name, row in rows.items()}
    payload = {"schema_version": 2, "rows": rows, "paired_vs_first_row": paired, "rayfronts_semantic_adapter": ray,
               "uncertainty": "One development sequence and seed: scene mean/std/bootstrap CI and 3-seed robustness are not estimable.",
               "scope": "final-map retrospective LiDAR projection, not causal per-prefix prediction; F1@IoU is not PR-area AP",
               "metric_scope": {
                   "headline_semantic_miou": "all 19 fixed SemanticKITTI classes, including absent-class zeros",
                   "official_semantic_macc_present_classes": "macro recall restricted to classes with GT support; not fixed-19 mAcc",
                   "findanything_prefix": "locally reconstructed front-camera/10m subset; not the complete released system or verified original prompts",
                   "range_semantic_miou": "raw per-range miou field uses present classes; recompute mean(class_iou) for fixed-19 comparison",
                   "legacy_instance_ap_fields": "historical aliases are threshold precision/F1 as recorded, not area under a PR curve",
               },
               "failures": {name: row["failures"] for name, row in rows.items()}}
    for filename, path in {
        "performance_validation.json": Path("/runs/outdoor-v35-engineering/validation.json"),
        "object_language_spatial_queries.json": Path("/runs/outdoor-v35-engineering/object_language_spatial_queries_canonical.json"),
        "findanything_text_query_provenance.json": Path("/runs/findanything-text/semantickitti19-official-weight-local-prompt-v1.json"),
    }.items():
        if path.is_file():
            (out / filename).write_text(json.dumps(read(path), indent=2, sort_keys=True) + "\n")
            payload.setdefault("auxiliary_artifacts", {})[filename] = {"source": str(path), "source_sha256": sha(path)}
    (out / "scene_wise.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    plot(rows, ray, out)
    lines = ["# Outdoor v35 — taxonomy routing and exact performance engineering", "",
             payload["scope"] + ".", "", payload["uncertainty"], "",
             "| condition | semantic mIoU | f-mIoU | inst mIoU | F1@25 | F1@50 | integration s | query files MiB |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        m = row["metrics"]
        values = [m[k] for k in ("official_semantic_miou", "official_semantic_fmiou", "official_instance_miou", "official_instance_f1_25", "official_instance_f1_50")]
        lines.append("| " + name + " | " + " | ".join(f"{v:.4f}" for v in values) + f" | {m['map_integration_mean_s']:.4f} | {row['query_bundle_total_bytes']/2**20:.3f} |")
    lines += ["", f"RayFronts official semantic backend adapter, matched 80m: semantic mIoU={ray['semantic_miou']:.4f}, f-mIoU={ray['semantic_fmiou']:.4f}. Its semantic connected-component instances are not native method instance predictions, and are not ranked in the table.",
              "", "No condition here proves real time: timing excludes eSAM cache generation and IO, and integration alone must fit within the entire-frame deadline. Query-file bytes include native map, scalar evidence, object language and its support index, plus final evaluation surface; they are not a resumable tracker checkpoint.",
              "", "`scene_wise.json` stores source paths/hashes, frame/stage timing, class/range metrics, native/component statistics and resource bytes. It links the separately preserved failed attempts by source/hash. Ellipsoid figures retain native occupied/free and active local semantic modes in separate rows."]
    lines += ["", "## Promotion decision and failure accounting", "",
              "The arithmetic-preserving performance path is accepted: the 100 packed prediction files, native map, and all tested raw/evidence array fields match v34 exactly. The performance-only row deliberately omits the language bank; its smaller byte count is not an additional compression improvement.",
              "", "v35 routing is a negative result and is not promoted. v36 rejects regions without a 2:1 same-space gap against the strongest alternative. It recovers semantic accuracy but does not give a compelling instance gain or exceed the matched RayFronts semantic baseline. Both remain opt-in development conditions; the frozen accuracy reference is preserved.",
              "", "`performance_validation.json` records failed launch attempts, the missing-range-argument run that was interrupted, cached input exhaustion at frame100, and correction of an initial NPZ-byte comparison false alarm. None is included as a successful 100-frame result.",
              "", "`qualitative/` and `qualitative_v36/` show fixed frames0/99: GT/semantic predictions, native instance predictions, occupied/free Gaussians, and active local-mode ellipsoids in distinct rows. All panels use the same current-LiDAR transform (x forward, y left, z up), not an assumed z-up world XY plane.",
              "", "`object_language_spatial_queries.json` demonstrates reloaded text→track→occupied component support with model hashes. It is not a GT retrieval metric, a navigation success rate, or full tracker resume."]
    lines += ["", "## Reproducibility limits", "",
              "Historical wall-clock runs had different host loads; the performance-only replay also skips live feature extraction. Stage-time changes are engineering diagnostics, not a controlled end-to-end speedup claim. Exact labels, native bytes and tested array fields are independently validated.",
              "", "These outdoor manifests record actual selected frames and source hashes but omit full launch argv/GPU/thread metadata. The inherited resolved config still has an open-ended frame range: the effective 100-frame selection is proved by manifest.selected_frames and prediction files. Old manifests are not retroactively edited. Future runners must record an explicit execution block.",
              "", "FindAnything's released vision/text weight SHA is verified. `findanything_text_query_provenance.json` records the actually generated local 19-class query artifact and all prompts. Its original_paper_prompt_reproduced=false is deliberate: this is a prepared adapter, not an executed official-method result.",
              "", "See `BASELINE_COVERAGE.md` for full-system reproduction gaps and `REPRODUCE.md` for commands."]
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
