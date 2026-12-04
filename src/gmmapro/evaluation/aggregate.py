"""Strict scene-macro aggregation for the frozen OVI/GMMap protocol."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np


def _finite_metrics(record: Mapping[str, Any]) -> Dict[str, float]:
    metrics = {}
    for name, value in record.get("metrics", {}).items():
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(numeric):
            metrics[str(name)] = numeric
    return metrics


def _bootstrap_ci(
    values: np.ndarray, samples: int, rng: np.random.RandomState
) -> Tuple[float, float]:
    if len(values) == 0:
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), float(values[0])
    indices = rng.randint(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def aggregate_scene_metrics(
    records: Sequence[Mapping[str, Any]],
    expected_scenes: Sequence[str],
    expected_seeds: Sequence[int] = (0, 1, 2),
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 20260727,
) -> Dict[str, Any]:
    """Aggregate seed repeats within scenes, then macro-average scenes.

    Missing and failed cells remain explicit. Metrics are never micro-averaged
    over vertices, and a scene contributes only when it has a finite value.
    """
    if bootstrap_samples < 10000:
        raise ValueError("strict protocol requires at least 10,000 bootstrap samples")
    expected_scenes = [str(scene) for scene in expected_scenes]
    expected_seeds = [int(seed) for seed in expected_seeds]
    if len(set(expected_scenes)) != len(expected_scenes):
        raise ValueError("expected scene list contains duplicates")
    if len(set(expected_seeds)) != len(expected_seeds):
        raise ValueError("expected seed list contains duplicates")

    by_key: Dict[Tuple[str, int], Mapping[str, Any]] = {}
    duplicate_cells = []
    unexpected_cells = []
    for record in records:
        scene = str(record["scene"])
        seed = int(record["seed"])
        key = (scene, seed)
        if key in by_key:
            duplicate_cells.append({"scene": scene, "seed": seed})
            continue
        by_key[key] = record
        if scene not in expected_scenes or seed not in expected_seeds:
            unexpected_cells.append({"scene": scene, "seed": seed})
    if duplicate_cells:
        raise ValueError("duplicate scene/seed records: {}".format(duplicate_cells))

    per_scene: Dict[str, Any] = {}
    metric_scene_values: Dict[str, List[Tuple[str, float]]] = defaultdict(list)
    failures = []
    successful_cells = 0
    expected_cells = len(expected_scenes) * len(expected_seeds)
    for scene in expected_scenes:
        values: Dict[str, List[float]] = defaultdict(list)
        seed_records = []
        for seed in expected_seeds:
            record = by_key.get((scene, seed))
            if record is None:
                status = {
                    "scene": scene,
                    "seed": seed,
                    "status": "missing",
                    "failure": {"stage": "unrecorded", "reason": "record absent"},
                }
                failures.append(status)
                seed_records.append(status)
                continue
            status_name = str(record.get("status", "success"))
            metrics = _finite_metrics(record)
            if status_name != "success":
                status = {
                    "scene": scene,
                    "seed": seed,
                    "status": status_name,
                    "failure": record.get("failure", {}),
                }
                failures.append(status)
                seed_records.append(status)
                continue
            successful_cells += 1
            for metric, value in metrics.items():
                values[metric].append(value)
            seed_records.append(
                {
                    "scene": scene,
                    "seed": seed,
                    "status": "success",
                    "metrics": metrics,
                }
            )

        scene_metrics = {}
        for metric, metric_values in sorted(values.items()):
            array = np.asarray(metric_values, dtype=np.float64)
            scene_mean = float(array.mean())
            scene_metrics[metric] = {
                "mean": scene_mean,
                "std_across_seeds": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
                "successful_seeds": len(array),
            }
            metric_scene_values[metric].append((scene, scene_mean))
        per_scene[scene] = {"seeds": seed_records, "metrics": scene_metrics}

    rng = np.random.RandomState(bootstrap_seed)
    aggregate = {}
    for metric, scene_values in sorted(metric_scene_values.items()):
        array = np.asarray([value for _, value in scene_values], dtype=np.float64)
        low, high = _bootstrap_ci(array, bootstrap_samples, rng)
        aggregate[metric] = {
            "macro_mean": float(array.mean()),
            "std_across_scenes": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
            "scene_bootstrap_95_ci": [low, high],
            "contributing_scenes": [scene for scene, _ in scene_values],
            "num_scenes": len(array),
        }

    return {
        "schema_version": 1,
        "aggregation": "seed-mean within scene, then unweighted scene macro",
        "bootstrap": {"samples": bootstrap_samples, "seed": bootstrap_seed},
        "expected_scenes": expected_scenes,
        "expected_seeds": expected_seeds,
        "expected_cells": expected_cells,
        "successful_cells": successful_cells,
        "success_rate": successful_cells / expected_cells if expected_cells else 0.0,
        "complete": successful_cells == expected_cells,
        "failures": failures,
        "unexpected_cells": unexpected_cells,
        "per_scene": per_scene,
        "aggregate": aggregate,
    }


def paired_scene_comparison(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
    metric: str,
    bootstrap_samples: int = 10000,
    bootstrap_seed: int = 20260727,
) -> Dict[str, Any]:
    """Compare candidate and baseline with paired scene-level differences."""
    if bootstrap_samples < 10000:
        raise ValueError("strict protocol requires at least 10,000 bootstrap samples")
    scenes = sorted(set(candidate["per_scene"]) & set(baseline["per_scene"]))
    pairs = []
    for scene in scenes:
        candidate_metric = candidate["per_scene"][scene]["metrics"].get(metric)
        baseline_metric = baseline["per_scene"][scene]["metrics"].get(metric)
        if candidate_metric is None or baseline_metric is None:
            continue
        difference = float(candidate_metric["mean"] - baseline_metric["mean"])
        pairs.append((scene, difference))
    differences = np.asarray([difference for _, difference in pairs], np.float64)
    if not len(differences):
        raise ValueError("no paired scenes have metric '{}'".format(metric))
    low, high = _bootstrap_ci(
        differences, bootstrap_samples, np.random.RandomState(bootstrap_seed)
    )
    standard_deviation = (
        float(differences.std(ddof=1)) if len(differences) > 1 else 0.0
    )
    effect = (
        float(differences.mean() / standard_deviation)
        if standard_deviation > 0.0
        else (0.0 if differences.mean() == 0.0 else None)
    )
    return {
        "metric": metric,
        "paired_scenes": [scene for scene, _ in pairs],
        "num_paired_scenes": len(pairs),
        "candidate_minus_baseline": {
            "mean": float(differences.mean()),
            "std": standard_deviation,
            "scene_bootstrap_95_ci": [low, high],
            "cohen_dz": effect,
            "per_scene": {scene: difference for scene, difference in pairs},
        },
    }
