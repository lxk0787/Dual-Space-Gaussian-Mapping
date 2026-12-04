#!/usr/bin/env python3
"""Aggregate all currently available navigation scene evaluations.

This is an inventory-and-reporting script, not a benchmark runner.  It reuses
validated runs under ``/runs`` and marks missing/partial protocols explicitly.
The OMPL adapters are deliberately reported separately: they use sparse
Collada-to-geometry adapters and a scale-aware grid tolerance, so they must not
be merged into the six-scene 64^3 development aggregate.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CORE_RUN = Path("/runs/navigation-validated-20261018")
CORE_REPORT = Path("reports/latest/navigation_validated_20261018")
OMPL_RUN = Path("/runs/navigation-all-scenes-20261020/ompl")
OMPL_ADAPTERS = Path("/runs/navigation-ompl-adapters-20261020")
OMPL_CATALOG = Path("reports/latest/navigation_technical_20261020/ompl_scene_catalog.json")


def _read(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def _safe_mean(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(values)) if values else None


def _failure_union(rows):
    out = Counter()
    for row in rows:
        out.update(row.get("failures", {}))
    return dict(sorted(out.items()))


def _stats(rows, key, only_success=False):
    values = []
    for row in rows:
        if only_success and not row.get("success"):
            continue
        value = row.get(key)
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    if not values:
        return {"n": 0, "mean": None, "std": None, "p50": None, "p95": None}
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
    }


def _storage(adapter: Path):
    out = {}
    for name in ("occupied_geometry.npz", "free_geometry.npz"):
        p = adapter / "geometry" / name
        out[name] = {"bytes": p.stat().st_size if p.exists() else None}
    ply = adapter / "scene.ply"
    out["scene.ply"] = {"bytes": ply.stat().st_size if ply.exists() else None}
    for name in ("occupied_geometry.npz", "free_geometry.npz"):
        p = adapter / "geometry" / name
        if p.exists():
            with np.load(p) as data:
                out[name]["raw_array_bytes"] = int(sum(np.asarray(data[k]).nbytes for k in data.files))
                out[name]["components"] = int(len(data["means"])) if "means" in data else 0
    out["adapter_npz_bytes_NOT_native_gmmap"] = sum(
        int(out[name]["bytes"] or 0) for name in ("occupied_geometry.npz", "free_geometry.npz")
    )
    out["pointcloud_serialized_bytes"] = int(out["scene.ply"]["bytes"] or 0)
    return out


def _copy_core_figures(out: Path):
    src = Path("reports/latest/navigation_validated_20261018")
    out.mkdir(parents=True, exist_ok=True)
    for p in src.glob("*.png"):
        shutil.copy2(p, out / p.name)


def _core_representation():
    summary = _read(CORE_REPORT / "representation_summary.json", [])
    scenes = defaultdict(list)
    for item in summary:
        item = dict(item)
        item["dataset_group"] = "validated_development_6_scene"
        item["protocol"] = "ellipsoid_support_voxel_astar_v1 + bounded_ellipsoid_contact_recheck_v1"
        item["source"] = str(CORE_RUN / "representation" / item["scene"])
        scenes[item["scene"]].append(item)
    return scenes


def _core_planners():
    summary = _read(CORE_REPORT / "planner_summary.json", [])
    out = []
    for item in summary:
        item = dict(item)
        run_name = item.get("run", "")
        if run_name.startswith("stonehenge"):
            item.setdefault("scene", "stonehenge")
        elif run_name.startswith("replica_office0"):
            item.setdefault("scene", "replica_office0")
        elif run_name.startswith("replica_office2"):
            item.setdefault("scene", "replica_office2")
        item["dataset_group"] = "validated_planner_runs"
        item["protocol"] = "bounded_ellipsoid_contact_recheck_v1"
        item["source"] = str(CORE_RUN / "planners" / (item.get("run", "") + ".json"))
        out.append(item)
    # Synthetic planner logs contain planner feasibility/timing but no saved
    # trajectories, hence independent collision validation is not available.
    for scene_dir in sorted(Path("/runs/navigation-synthetic-v1").glob("*/")):
        for log_name, method in (("splat.log", "splatplan"), ("splat-free.log", "splatplan_native_free")):
            path = scene_dir / log_name
            if not path.exists():
                continue
            rows = []
            for line in path.read_text(errors="replace").splitlines():
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "trial" in d and "feasible" in d:
                    rows.append(d)
            if not rows:
                continue
            out.append(
                {
                    "scene": scene_dir.name,
                    "method": method,
                    "run": f"{scene_dir.name}_{path.stem}",
                    "n": len(rows),
                    "planner_success": sum(bool(r["feasible"]) for r in rows),
                    "valid_success": None,
                    "valid_success_rate": None,
                    "failures": {"trajectory_not_saved": len(rows)},
                    "planning_seconds_mean": _safe_mean([r.get("seconds") for r in rows]),
                    "dataset_group": "synthetic_planner_log_only",
                    "protocol": "Splat-Nav runner log; independent contact recheck unavailable",
                    "source": str(path),
                }
            )
    return out


def _ompl_rows():
    scenes = defaultdict(list)
    measured = set()
    for result in sorted(OMPL_RUN.glob("*/results.json")):
        scene = result.parent.name
        validated = _read(result.parent / "validated_scaleaware.json", {})
        vmap = {(r["method"], int(r["seed"]), int(r["task"])): r for r in validated.get("rows", [])}
        data = _read(result, {})
        for row in data.get("rows", []):
            key = (row.get("method"), int(row.get("seed", 0)), int(row.get("task", -1)))
            vr = vmap.get(key, {})
            merged = dict(row)
            merged.update(
                {
                    "scene": scene,
                    "dataset_group": "ompl_sparse_adapter",
                    "protocol": data.get("protocol"),
                    "validation_protocol": validated.get("protocol"),
                    "scale_aware_goal_tolerance": validated.get("goal_tolerance"),
                    "independent_valid_success": vr.get("valid_success"),
                    "independent_failure_reason": vr.get("failure_reason"),
                    "source": str(result.parent),
                }
            )
            scenes[scene].append(merged)
        measured.add(scene)
    return scenes, measured


def _summarize_ompl(rows):
    by_method = defaultdict(list)
    for row in rows:
        by_method[row["method"]].append(row)
    out = []
    for method, q in sorted(by_method.items()):
        valid = [r for r in q if r.get("independent_valid_success") is not None]
        failures = Counter(r["independent_failure_reason"] for r in valid if not r["independent_valid_success"])
        out.append(
            {
                "method": method,
                "n": len(q),
                "planner_success": sum(bool(r.get("success")) for r in q),
                "planner_success_rate": sum(bool(r.get("success")) for r in q) / len(q),
                "independently_valid": sum(bool(r.get("independent_valid_success")) for r in valid),
                "independent_valid_rate": (
                    sum(bool(r.get("independent_valid_success")) for r in valid) / len(valid) if valid else None
                ),
                "independent_validation_n": len(valid),
                "failures": dict(sorted(failures.items())),
                "path_length": _stats(q, "path_length", only_success=True),
                "goal_error": _stats(q, "goal_error", only_success=True),
                "query_s": _stats(q, "query_s"),
            }
        )
    return out


def _make_figures(out: Path, core_scenes, ompl_scenes):
    # Main six-scene representation figure.
    methods = ["pointcloud_ellipsoid", "gmmap_occupied", "gmmap_occupied_free"]
    scenes = sorted(core_scenes)
    x = np.arange(len(scenes))
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(13, 5))
    for i, method in enumerate(methods):
        vals = []
        for scene in scenes:
            q = next((r for r in core_scenes[scene] if r["method"] == method), None)
            vals.append(q["valid_success_rate"] if q else 0.0)
        ax.bar(x + (i - 1) * width, vals, width, label=method)
    ax.set_xticks(x, scenes, rotation=25, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("independently valid success rate")
    ax.set_title("Six-scene 64³ representation axis (same contact recheck)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "all_core_scene_representation_rates.png", dpi=180)
    plt.close(fig)

    # OMPL adapter figure; scale-aware validation is labelled separately.
    if ompl_scenes:
        scenes = sorted(ompl_scenes)
        fig, ax = plt.subplots(figsize=(11, 4.5))
        vals = []
        for scene in scenes:
            q = _summarize_ompl(ompl_scenes[scene])
            gm = next((r for r in q if r["method"] == "gmmap_occupied"), None)
            vals.append(gm["independent_valid_rate"] if gm and gm["independent_valid_rate"] is not None else 0.0)
        ax.bar(np.arange(len(scenes)), vals, color="tab:green")
        ax.set_xticks(np.arange(len(scenes)), scenes, rotation=25, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("scale-aware independently valid rate")
        ax.set_title("OMPL sparse adapters (resolution 32; not merged with six-scene aggregate)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "ompl_adapter_scene_rates.png", dpi=180)
        plt.close(fig)

    # Per-scene geometry/path overview for OMPL adapters.
    for scene in sorted(ompl_scenes):
        adapter = OMPL_ADAPTERS / scene
        occ = np.load(adapter / "geometry" / "occupied_geometry.npz")
        free = np.load(adapter / "geometry" / "free_geometry.npz")
        data = _read(OMPL_RUN / scene / "results.json", {})
        val = _read(OMPL_RUN / scene / "validated_scaleaware.json", {})
        valid_map = {
            (r["method"], int(r["seed"]), int(r["task"])): bool(r.get("valid_success"))
            for r in val.get("rows", [])
        }
        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection="3d")
        m = occ["means"]
        if len(m):
            ax.scatter(m[:, 0], m[:, 1], m[:, 2], s=2, c="crimson", alpha=0.18, label="occupied adapter support")
        f = free["means"]
        if len(f):
            ax.scatter(f[:, 0], f[:, 1], f[:, 2], s=2, c="limegreen", alpha=0.15, label="free support")
        for row in data.get("rows", []):
            if row.get("seed") != 0 or not row.get("success"):
                continue
            if not valid_map.get((row["method"], int(row["seed"]), int(row["task"])), False):
                continue
            path = np.asarray(row.get("samples", []), float)
            if len(path):
                ax.plot(path[:, 0], path[:, 1], path[:, 2], lw=1.5, label=row["method"])
        tasks = _read(adapter / "tasks.json", {})
        first = tasks.get("seeds", {}).get("0", [{}])[0]
        if first:
            ax.scatter(*np.asarray(first["start"])[:3], c="royalblue", s=45, label="start")
            ax.scatter(*np.asarray(first["goal"])[:3], c="black", s=60, marker="*", label="goal")
        ax.set_title(f"{scene}: sparse adapter geometry and validated paths")
        ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
        handles, labels = ax.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        ax.legend(unique.values(), unique.keys(), fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"ompl_{scene}_overview.png", dpi=160)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    _copy_core_figures(out)

    core = _core_representation()
    planners = _core_planners()
    ompl, measured = _ompl_rows()
    catalog = _read(OMPL_CATALOG, {"scenes": []})
    catalog_status = []
    for item in catalog.get("scenes", []):
        scene_id = item["scene_id"]
        catalog_status.append(
            {
                "scene_id": scene_id,
                "catalog_world": item.get("world"),
                "run_status": "measured_sparse_adapter" if scene_id in measured else "catalog_only_not_run",
                "reason": (
                    "resolution-32 sparse Collada adapter evaluated; native GMMap capture is not available"
                    if scene_id in measured
                    else "adapter and native map not prepared; no metric is imputed"
                ),
            }
        )

    scene_metrics = {
        "validity_status": "withdrawn_invalid_geometry_and_validator; historical debug only",
        "core_representation": {k: v for k, v in sorted(core.items())},
        "ompl_sparse_adapter": {
            scene: {
                "summary": _summarize_ompl(rows),
                "rows": rows,
                "manifest": _read(OMPL_ADAPTERS / scene / "manifest.json", {}),
            }
            for scene, rows in sorted(ompl.items())
        },
        "planner_runs": planners,
        "ompl_catalog_status": catalog_status,
    }
    planner_only_scenes = sorted(
        {
            item.get("scene")
            for item in planners
            if item.get("scene") and item.get("scene") not in core and item.get("scene") not in ompl
        }
    )
    scene_inventory = []
    for scene in sorted(core):
        scene_inventory.append(
            {
                "scene": scene,
                "status": "complete_representation_and_available_planner_runs",
                "groups": ["validated_development_6_scene"],
            }
        )
    for scene in sorted(ompl):
        scene_inventory.append(
            {
                "scene": scene,
                "status": "complete_sparse_adapter_representation",
                "groups": ["ompl_sparse_adapter"],
            }
        )
    for scene in planner_only_scenes:
        scene_inventory.append(
            {
                "scene": scene,
                "status": "planner_only_or_partial",
                "groups": ["validated_planner_runs"],
            }
        )
    scene_metrics["scene_inventory"] = scene_inventory
    (out / "scene_metrics.json").write_text(json.dumps(scene_metrics, indent=2, allow_nan=True) + "\n")

    core_aggregate = []
    for method in ["pointcloud_ellipsoid", "gmmap_occupied", "gmmap_occupied_free"]:
        q = [core[s][i] for s in core for i in range(len(core[s])) if core[s][i]["method"] == method]
        core_aggregate.append(
            {
                "method": method,
                "scene_count": len(q),
                "trial_count": sum(r["n"] for r in q),
                "planner_success": sum(r["planner_success"] for r in q),
                "valid_success": sum(r["valid_success"] for r in q),
                "weighted_valid_rate": sum(r["valid_success"] for r in q) / sum(r["n"] for r in q),
                "macro_scene_rate": _safe_mean([r["valid_success_rate"] for r in q]),
                "failures": _failure_union(q),
            }
        )
    ompl_aggregate = []
    for method in ["pointcloud_ellipsoid", "gmmap_occupied", "gmmap_occupied_free"]:
        q = [_summarize_ompl(rows) for rows in ompl.values()]
        q = [item for group in q for item in group if item["method"] == method]
        ompl_aggregate.append(
            {
                "method": method,
                "scene_count": len(q),
                "trial_count": sum(r["n"] for r in q),
                "planner_success": sum(r["planner_success"] for r in q),
                "weighted_planner_rate": sum(r["planner_success"] for r in q) / sum(r["n"] for r in q),
                "independent_validation_n": sum(r["independent_validation_n"] for r in q),
                "independently_valid": sum(r["independently_valid"] for r in q),
                "weighted_independent_valid_rate": (
                    sum(r["independently_valid"] for r in q) / sum(r["independent_validation_n"] for r in q)
                    if sum(r["independent_validation_n"] for r in q)
                    else None
                ),
                "path_length_mean_over_successes": _safe_mean(
                    [
                        r["path_length"]["mean"]
                        for r in q
                        if r["path_length"]["mean"] is not None
                    ]
                ),
                "query_s_mean": _safe_mean(
                    [r["query_s"]["mean"] for r in q if r["query_s"]["mean"] is not None]
                ),
            }
        )
    storage_by_scene = {
        scene: _storage(OMPL_ADAPTERS / scene) for scene in sorted(ompl)
    }
    ompl_detailed_comparison = {
        scene: {
            "protocol": "same 32^3 anisotropic-support A*; representation axis",
            "methods": _summarize_ompl(ompl[scene]),
            "storage": storage_by_scene[scene],
        }
        for scene in sorted(ompl)
    }
    aggregate = {
        "validity_status": "withdrawn_invalid_geometry_and_validator; historical debug only",
        "core_six_scene_aggregate": core_aggregate,
        "ompl_sparse_adapter_aggregate": ompl_aggregate,
        "planner_runs_available": planners,
        "catalog_scene_count": len(catalog_status),
        "catalog_measured_sparse_adapter_count": sum(x["run_status"] == "measured_sparse_adapter" for x in catalog_status),
        "catalog_not_run_count": sum(x["run_status"] != "measured_sparse_adapter" for x in catalog_status),
        "scene_inventory": scene_inventory,
        "ompl_storage_by_scene": storage_by_scene,
        "ompl_detailed_comparison": ompl_detailed_comparison,
        "limitations": [
            "OMPL adapters are sparse Collada surfaces, not online GMMap captures.",
            "OMPL adapter results use resolution=32 and a scale-aware goal tolerance (0.75*max cell); do not pool with the six-scene 64^3 aggregate.",
            "Synthetic Splat-Nav logs do not retain trajectories, so independent contact validity is unavailable.",
            "This historical adapter run did not execute the full official planners. Clarabel IS available in the dedicated splatplan-env; absence in the main Python is not a blocker.",
        ],
    }
    (out / "aggregate.json").write_text(json.dumps(aggregate, indent=2, allow_nan=True) + "\n")

    _make_figures(out, core, ompl)
    lines = [
        "# Historical navigation debug inventory (2026-10-20; conclusions withdrawn 2026-10-21)",
        "",
        "**本目录的有效率/表征优势结论已撤回，不作为正式方案比较。见 [VALIDITY_NOTICE.md](VALIDITY_NOTICE.md)：完整 DAE 坐标变换、原生 GMMap/free、合法 covariance、独立 mesh 验碰均需修复。新实验见 ../navigation_ompl_native_20261021/。**",
        "",
        "本报告复用已有运行结果并补齐当前可用的 OMPL.app 场景适配器指标。它把不同协议分开，避免把稀疏 Collada 适配器的粗分辨率结果混入六场景 64³ 主开发汇总。",
        "",
        "## 已完成的六场景统一表征协议",
        "",
        "协议：`ellipsoid_support_voxel_astar_v1` + `bounded_ellipsoid_contact_recheck_v1`；每个场景 18 个任务（3 seeds × 6 tasks），使用完整各向异性 2σ 支持、相同机器人椭球和独立接触复核。",
        "",
        "| scene | method | n | planner success | independently valid | rate | failures |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for scene in sorted(core):
        for row in core[scene]:
            lines.append(
                f"| {scene} | {row['method']} | {row['n']} | {row['planner_success']} | "
                f"{row['valid_success']} | {row['valid_success_rate']:.3f} | {row['failures']} |"
            )
    measured_names = ", ".join(sorted(ompl))
    pending_names = ", ".join(
        x["scene_id"] for x in catalog_status if x["run_status"] != "measured_sparse_adapter"
    )
    ompl_sentence = (
        f"已测 {measured_names}。它们是由 Collada 表面生成的稀疏适配器，不是原生 GMMap 在线建图；"
        "分辨率 32，独立复核采用 `0.75*max(cell_size)` 的尺度一致目标容差。"
    )
    if pending_names:
        ompl_sentence += f"仍未运行：{pending_names}。"
    lines += [
        "",
        "## OMPL.app 场景（单独协议）",
        "",
        ompl_sentence,
        "",
        "| scene | method | n | planner rate | scale-aware valid rate | failures |",
        "|---|---|---:|---:|---:|---|",
    ]
    for scene in sorted(ompl):
        for row in _summarize_ompl(ompl[scene]):
            rate = "NA" if row["independent_valid_rate"] is None else f"{row['independent_valid_rate']:.3f}"
            lines.append(
                f"| {scene} | {row['method']} | {row['n']} | {row['planner_success_rate']:.3f} | "
                f"{rate} | {row['failures']} |"
            )
    lines += [
        "",
        "### OMPL 18 场景聚合比较",
        "",
        "| method | tasks | planner success | independently valid | mean path length | mean query (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in ompl_aggregate:
        lines.append(
            f"| {row['method']} | {row['trial_count']} | {row['weighted_planner_rate']:.3f} | "
            f"{row['weighted_independent_valid_rate']:.3f} | "
            f"{row['path_length_mean_over_successes']:.3f} | {row['query_s_mean']:.5f} |"
        )
    lines += [
        "",
        "地图存储仅是适配器文件：`aggregate.json -> ompl_storage_by_scene` 中的 NPZ 不是 native GMMap，free 为空。该组不能用于证明表征压缩或 free-space 增益。",
    ]
    lines += [
        "",
        "## 场景清单状态",
        "",
        "| scene | status | groups |",
        "|---|---|---|",
    ]
    for item in scene_inventory:
        lines.append(f"| {item['scene']} | {item['status']} | {', '.join(item['groups'])} |")
    lines += [
        "",
        "## 规划器缓存",
        "",
        "上述为历史缓存清单，不是有效的 OMPL 方案对比。正确隔离环境包含 clarabel；本轮新批次实际执行官方规划核心。旧缓存中的 method 名称只为追溯保留，不将 adapter NPZ 冒充原生 GMMap。",
        "",
        "## 文件",
        "",
        "- `scene_metrics.json`：逐场景、逐方法、逐 seed/task 原始可汇总字段。",
        "- `aggregate.json`：六场景主汇总、OMPL 适配器单独汇总和缺失项。",
        "- `all_core_scene_representation_rates.png`、`ompl_adapter_scene_rates.png`：指标图。",
        "- `ompl_*_overview.png`：OMPL 场景、占据/自由支持和通过复核的路径。",
    ]
    (out / "README.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
