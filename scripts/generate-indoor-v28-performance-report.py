#!/usr/bin/env python3
"""Validate/report the two real online birth-only-boundary-binding runs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("index_report", ROOT / "scripts/generate-indoor-v27-index-report.py")
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
OUT = ROOT / "reports/latest/indoor_v28_boundary_refresh"
RUNS = {s: Path("/runs/indoor-v28-boundary-refresh-" + ("room0-" if s == "room0" else "") +
                 "full200-dev/gmmap_ovi_instance_gmm") / s / "seed-0" for s in h.SCENES}
MICRO = Path("/runs/indoor-v28-boundary-refresh-microbenchmark/result-r2.json")


def prediction_comparison(before, after):
    expected = [f"{i:06d}.npy" for i in range(0, 2000, 10)]
    rows = []
    for directory in (before, after):
        if sorted(p.name for p in (directory / "predictions").glob("*.npy")) != expected:
            raise ValueError(f"missing or extra prediction frames: {directory}")
    for name in expected:
        a, b = [np.load(p / "predictions" / name, allow_pickle=False) for p in (before, after)]
        if a.shape != b.shape:
            raise ValueError(f"prediction shapes differ: {name}")
        rows.append({"frame_id": int(name[:-4]), "pixels": int(a.size),
                     "different": int(np.count_nonzero(a != b))})
    return {"frames": rows, "changed_frames": sum(r["different"] > 0 for r in rows),
            "changed_pixels": sum(r["different"] for r in rows),
            "total_pixels": sum(r["pixels"] for r in rows)}


def qualitative(scene, pair, output):
    from gmmapro.backends.gmmap_instance import AssociationConfig, GMMapInstanceBackend
    from gmmapro.evaluation.gmm_compression import load_model
    fig, axes = plt.subplots(4, 2, figsize=(12, 16))
    records = []
    gt, _ = h.ply_points(pair[0]["inputs"]["gt_instance"])
    limits = [(float(gt[:, i].min()) - .15, float(gt[:, i].max()) + .15) for i in (0, 2)]
    for col, row in enumerate(pair):
        run = Path(row["source"]).parent
        for index, key in enumerate(("pred_instance", "pred_semantic")):
            xyz, labels = h.ply_points(row["inputs"][key])
            selected = np.linspace(0, len(xyz) - 1, min(len(xyz), 100000), dtype=int)
            axes[index, col].scatter(xyz[selected, 0], xyz[selected, 2], c=h.color_ids(labels[selected]),
                                     s=.12, linewidths=0, rasterized=True)
            axes[index, col].set_title(f"{row['condition']} / {key}")
        native = run / "serialized_map/map.gmmap"
        model_path = run / "serialized_map/lineage_instance_gmm.bin"
        backend = GMMapInstanceBackend.from_saved_native_map(str(native), config=AssociationConfig())
        counts = {}
        for occupied, color, limit in ((True, "#2878B5", 1500), (False, "#999999", 600)):
            parts = backend._map.query_components(np.full(3, -1e6, np.float32), np.full(3, 1e6, np.float32), occupied)
            counts["occupied" if occupied else "free"] = len(parts)
            for p in parts[::max(1, int(np.ceil(len(parts) / limit)))]:
                h.ellipse(axes[2, col], p["mean"], p["covariance"], color, .3)
        model = load_model(model_path)
        for p in model.records:
            u = p["covariance_upper"]
            cov = np.array([[u[0], u[1], u[2]], [u[1], u[3], u[4]], [u[2], u[4], u[5]]])
            h.ellipse(axes[3, col], p["mean"], cov, h.color_ids([p["label"]])[0], .5)
        axes[2, col].set_title(f"occupied blue / free gray; 2σ ({counts})")
        axes[3, col].set_title(f"independent instance GMM; 2σ ({len(model.records)})")
        records.append({"scene": scene, "condition": row["condition"], "native": h.artifact(native),
                        "model": h.artifact(model_path), "counts": counts})
    for axis in axes.flat:
        axis.set_xlim(*limits[0]); axis.set_ylim(*limits[1]); axis.set_aspect("equal")
        axis.set_xlabel("world x [m]"); axis.set_ylabel("world z [m]")
    fig.suptitle(f"{scene}, fixed XZ view, seed0; colors are NOT GT-matched; no axis inversion")
    fig.tight_layout(); fig.savefig(output / f"qualitative_{scene}.png", dpi=160); plt.close(fig)
    return records


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference_path = ROOT / "reports/latest/indoor_v27_index_refresh/scene_wise.json"
    reference = h.read(reference_path)
    rows = reference["rows"].copy()
    for row in rows:
        if h.artifact(row["source"])["sha256"] != row["source_sha256"]:
            raise ValueError(f"changed historical metrics: {row['source']}")
    pairs, audits, timings, deltas = {}, {}, {}, {}
    for scene, run in RUNS.items():
        before = next(r for r in rows if r["scene"] == scene and r["condition"] == "indoor_v27_index_refresh")
        oldrun = Path(before["source"]).parent
        data, perf = h.read(run / "scene_metrics.json"), h.read(run / "performance.json")
        if data["status"] != "success" or perf["completed_frames"] != 200 or perf["attempted_frames"] != 200:
            raise ValueError(f"incomplete run: {run}")
        if (data["scene"], data["seed"]) != (scene, 0):
            raise ValueError("scene/seed mismatch")
        resolved_diff = h.config_pair(yaml.safe_load((oldrun / "config.resolved.yaml").read_text()),
                                     yaml.safe_load((run / "config.resolved.yaml").read_text()))
        native_identical = h.artifact(oldrun / "serialized_map/map.gmmap")["sha256"] == h.artifact(run / "serialized_map/map.gmmap")["sha256"]
        if not native_identical:
            raise ValueError("native geometry changed: investigate before a performance claim")
        after = {"scene": scene, "seed": 0, "condition": "indoor_v28_boundary_refresh", "status": "success",
                 "source": str(run / "scene_metrics.json"), "source_sha256": h.artifact(run / "scene_metrics.json")["sha256"],
                 "metrics": data["metrics"], "inputs": data["inputs"], "performance": perf,
                 "semantic_per_class": data["semantic_per_class"], "semantic_instance_per_class": data["semantic_instance_per_class"],
                 "diagnostics": data["instance_partition_diagnostics"]["fragmentation_merge"]}
        if any(before["inputs"][k] != after["inputs"][k] for k in ("gt_instance", "gt_semantic")):
            raise ValueError("GT surface changed")
        for path in after["inputs"].values():
            if not Path(path).is_file():
                raise ValueError(f"missing artifact: {path}")
        rows.append(after); pairs[scene] = (before, after)
        deltas[scene] = {k: after["metrics"][k] - before["metrics"][k] for k in h.METRICS}
        deltas[scene].update({k: after["diagnostics"][k] - before["diagnostics"][k] for k in h.DIAGS})
        timings[scene] = {"v27": h.brief_timing(oldrun), "v28": h.brief_timing(run)}
        audits[scene] = {"native_geometry_bitwise_identical": True, "resolved_differences": resolved_diff,
            "per_frame_predictions": prediction_comparison(oldrun, run),
            "artifacts": {str(p.relative_to(run)): h.artifact(p) for p in (
                run / "config.resolved.yaml", run / "launcher.resolved.json", run / "scene_metrics.json",
                run / "performance.json", run / "timing_per_frame.csv", run / "manifest/root-source.sha256",
                run / "manifest/git-GMMap.txt", run / "manifest/git-OVI-MAP.txt")}}
    h.write(OUT / "scene_wise.json", {"scope": "two development scenes 200 frames seed0; v28 actual online execution",
        "rows": rows, "v28_minus_v27": deltas, "audits": audits, "failures": [],
        "preserved_prior_failures": reference["failures"]})
    methods = h.METHODS + ("indoor_v28_boundary_refresh",)
    names = h.DISPLAY + ("v28 performance",)
    summary = {m: {"name": name, **{k: h.descriptive([r["metrics"][k] for r in rows if r["condition"] == m]) for k in h.METRICS}}
               for m, name in zip(methods, names)}
    h.write(OUT / "aggregate.json", {"methods": summary, "paired_deltas": {k: h.descriptive([deltas[s][k] for s in h.SCENES]) for k in h.METRICS + h.DIAGS},
        "uncertainty": "two-scene descriptive exact bootstrap; seed variance unavailable; not held-out significance"})
    h.write(OUT / "timing.json", timings)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for index, scene in enumerate(h.SCENES):
        for label, row in zip(("v27", "v28"), pairs[scene]):
            per_frame = h.numeric_rows(Path(row["source"]).parent / "timing_per_frame.csv")
            for column, key in enumerate(("latency_s", "integration_s", "raycast_s")):
                axes[index, column].plot(per_frame["frame_id"], per_frame[key], label=label, alpha=.8)
                axes[index, column].set_title(f"{scene}: {key}"); axes[index, column].set_ylabel("seconds")
                axes[index, column].set_xlabel("original frame ID"); axes[index, column].legend()
    fig.tight_layout(); fig.savefig(OUT / "timing_curves.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, scene in zip(axes, h.SCENES):
        values = [deltas[scene][k] for k in h.METRICS]
        ax.bar(np.arange(len(values)), values); ax.axhline(0, color="black", lw=.6)
        ax.set_xticks(np.arange(len(values)), [k.replace("semantic_instance_", "SI_") for k in h.METRICS], rotation=70)
        ax.set_title(scene + ": v28 minus v27, NOT an accuracy-improvement claim")
    fig.tight_layout(); fig.savefig(OUT / "metric_deltas.png", dpi=160); plt.close(fig)
    lines = ["# v28：持续在线 GMM 边界绑定性能验证", "", "office0/room0 各 200 个选定帧、seed 0。开发验证，不是完整主表。",
             "冻结 v25 preset、语义策略、输入帧、CropFormer/SigLIP 与评测器；对照为已修复索引生命周期的 v27。未重跑 OVI。", "",
             "## 实际运行结果", "", "|场景|v27 映射秒数|v28 映射秒数|减少|v27 / v28 latency mean|v27 / v28 latency P95|", "|---|---:|---:|---:|---:|---:|"]
    for scene, (a, b) in pairs.items():
        old, new = a["performance"]["elapsed_s"], b["performance"]["elapsed_s"]
        t = timings[scene]
        lines.append(f"|{scene}|{old:.2f}|{new:.2f}|{1-new/old:.1%}|{t['v27']['latency_s']['mean']:.3f} / {t['v28']['latency_s']['mean']:.3f}|{t['v27']['latency_s']['p95']:.3f} / {t['v28']['latency_s']['p95']:.3f}|")
    lines += ["", "`elapsed_s`/mapper FPS 不包含缓存掩膜的离线成本和全部后处理，不能称完整实时 FPS。共享宿主负载未固定；CPU 微基准是另外的精确配对实验。", "",
              "修复 `setdefault` 的逐 cell 无用构造与重复整表法向校验：只有对象 birth 才绑定边界，既有对象仍由 refresh/expiry 更新。",
              "10k cells、2k boundaries、三次交错配对微基准 `.70035→.25202s`（2.78×），逐次模型和标签完全一致。", "",
              "两场景最终原生 GMMap 二进制相同，但整个 OVI/GMM 在线流水线没有达到逐像素确定性。", ""]
    for scene in h.SCENES:
        audit = audits[scene]["per_frame_predictions"]
        lines.append(f"- {scene}：{audit['changed_frames']}/200 帧有差异，累计 {audit['changed_pixels']}/{audit['total_pixels']} 像素标签不同。")
    lines += ["", "room0 第一帧就有差异，不能把后续 AP 波动归因于性能优化改善了模型；记录变化、不挑最好值。",
              "确定性 bank 单元测试/微基准验证的是同一数值输入，不能替代含 TSDF/并行上游的全流水线确定性证明。", "",
              "## 全部已有同 seed 开发对照（两场景 macro）", "",
              "|方法|instance mIoU|mP25|mP50|mP75|semantic mIoU|f-mIoU|mAcc|SI AP25|SI AP50|SI APall|",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method in methods:
        row = summary[method]
        lines.append("|" + row["name"] + "|" + "|".join(f"{row[k]['scene_mean']:.4f}" for k in h.METRICS) + "|")
    lines += ["", "实例 `instance_ap25/50/75` 沿用历史字段，实际是官方 OVI threshold mP，不是 PR 曲线面积 AP；SI AP 使用原评测定义。",
              "逐场景全指标、fragment/merge/unlabeled、对象数、VLM queries、RSS/VRAM、所有序列化字节在 scene_wise.json；分阶段 mean/P50/P95 在 timing.json。",
              "仍包含 OVI TSDF identity shadow/common surface，其字节不能从系统总量中删除。不能宣称 full-GMMap。", "",
              "![Timing](timing_curves.png)", "![Differences](metric_deltas.png)", "",
              "## 固定视角：实例、语义、occupied/free 与独立实例 GMM", "",
              "![office0](qualitative_office0.png)", "![room0](qualitative_room0.png)", "",
              "## 复现与失败", "",
              "运行命令与物理 GPU（office0=2、room0=6）见每个 run 的 launcher.resolved.json，源文件 SHA 随 run 固定。",
              "`OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python scripts/generate-indoor-v28-performance-report.py` 重建本报告。",
              "本次两场景无运行失败。v27 首帧前构造失败与 v28 首次微基准浮点边界失败均保留，不静默删除。",
              "单 seed 的方差未知；two-scene bootstrap 仅描述开发数据，不构成显著优越性的证据。"]
    (OUT / "README.md").write_text("\n".join(lines) + "\n")
    figures = []
    for scene in h.SCENES:
        figures.extend(qualitative(scene, pairs[scene], OUT))
    h.write(OUT / "manifest.json", {"code": h.artifact(Path(__file__)), "helpers": h.artifact(Path(h.__file__)),
        "historical_source": h.artifact(reference_path), "microbenchmark": h.artifact(MICRO),
        "microbenchmark_initial_failure": h.artifact(MICRO.parent / "failed_first_attempt.json"),
        "figures_sources": figures, "outputs": [h.artifact(p) for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "manifest.json"],
        "failures": []})
    print(json.dumps({"report": str(OUT), "paired_deltas": deltas}, indent=2))


if __name__ == "__main__":
    main()
