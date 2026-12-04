#!/usr/bin/env python3
"""Generate the bounded two-scene v26 frozen-model re-decode report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from plyfile import PlyData


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "third_party" / "OVI-MAP"))

DEFAULT_RUNS = Path("/runs/indoor-v26-responsibility-max-redecode-r4-dev")
DEFAULT_PRIOR_ATTEMPT = Path("/runs/indoor-v26-responsibility-max-redecode-final-dev")
DEFAULT_REFERENCE = ROOT / "reports/latest/indoor_ovi_protocol_v25/scene_wise.json"
DEFAULT_OUTPUT = ROOT / "reports/latest/indoor_v26_redecode"
SCENES = ("office0", "room0")
SEEDS = (0, 1, 2)
BOOTSTRAP_SEED = 20260911
BOOTSTRAP_SAMPLES = 20000

METHODS = (
    "ovi_tsdf",
    "ovo_slam",
    "old_causal_gmmap",
    "indoor_online_v7",
    "indoor_online_v25",
    "ovi_label_gmm_oracle",
    "indoor_v26_frozen_redecode",
)
DISPLAY = {
    "ovi_tsdf": "OVI-MAP",
    "ovo_slam": "OVO-SLAM",
    "old_causal_gmmap": "old causal GMMap",
    "indoor_online_v7": "GMMap v7",
    "indoor_online_v25": "GMMap v25",
    "ovi_label_gmm_oracle": "GMM oracle",
    "indoor_v26_frozen_redecode": "v26 max re-decode",
}
REFERENCE_METHODS = METHODS[:-1]
METRICS = (
    "instance_miou",
    "instance_ap25",
    "instance_ap50",
    "instance_ap75",
    "semantic_miou",
    "semantic_fmiou",
    "semantic_macc",
    "semantic_instance_ap25",
    "semantic_instance_ap50",
    "semantic_instance_ap_all",
)
DIAGNOSTICS = (
    "foreground_unlabeled_fraction",
    "fragmentation_error",
    "merge_error",
)
METRIC_LABELS = {
    "instance_miou": "instance mIoU",
    "instance_ap25": "instance mP@0.25",
    "instance_ap50": "instance mP@0.50",
    "instance_ap75": "instance mP@0.75",
    "semantic_miou": "semantic mIoU",
    "semantic_fmiou": "semantic f-mIoU",
    "semantic_macc": "semantic mAcc",
    "semantic_instance_ap25": "semantic-instance AP@0.25",
    "semantic_instance_ap50": "semantic-instance AP@0.50",
    "semantic_instance_ap_all": "semantic-instance AP@0.50:0.05:0.95",
    "foreground_unlabeled_fraction": "foreground unlabeled",
    "fragmentation_error": "fragmentation error",
    "merge_error": "merge error",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def write_json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def required_numeric(payload: Mapping[str, object], names: Iterable[str]) -> dict:
    result = {}
    for name in names:
        if name not in payload:
            raise ValueError("missing metric {}".format(name))
        value = float(payload[name])
        if not np.isfinite(value):
            raise ValueError("non-finite metric {}".format(name))
        result[name] = value
    return result


def reference_rows(path: Path) -> List[dict]:
    payload = read_json(path)
    replica = payload.get("replica")
    if not isinstance(replica, dict):
        raise ValueError("reference report has no Replica section")
    rows = []
    for method in REFERENCE_METHODS:
        records = replica.get(method)
        if not isinstance(records, list):
            raise ValueError("reference report has no {} records".format(method))
        for record in records:
            if record.get("scene") not in SCENES:
                continue
            seed = int(record.get("seed", -1))
            if seed not in SEEDS:
                continue
            status = str(record.get("status", "missing"))
            row = {
                "condition": method,
                "condition_display": DISPLAY[method],
                "scene": str(record["scene"]),
                "seed": seed,
                "status": status,
                "source": record.get("source"),
                "source_sha256": record.get("source_sha256"),
                "inputs": record.get("inputs", {}),
                "origin": str(path.resolve()),
            }
            if status == "success":
                metrics = record.get("metrics", {})
                row["metrics"] = required_numeric(metrics, METRICS)
                row["diagnostics"] = required_numeric(metrics, DIAGNOSTICS)
                source = Path(str(record.get("source", "")))
                if not source.is_file() or sha256(source) != record.get(
                    "source_sha256"
                ):
                    raise ValueError(
                        "reference source changed or missing: {}".format(source)
                    )
                source_metrics = read_json(source).get("metrics", {})
                row["counts"] = {
                    "predicted_instances": int(source_metrics["num_pred_instances"])
                }
            rows.append(row)
    return rows


def latest_command_events(path: Path) -> Dict[str, dict]:
    if not path.is_file():
        return {}
    latest = {}
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                "invalid command log line {} in {}".format(line_number, path)
            ) from error
        stage = str(event.get("stage", ""))
        if not stage:
            raise ValueError("command log event has no stage in {}".format(path))
        latest[stage] = event
    return latest


def validate_recorded_files(records: Mapping[str, object]) -> dict:
    checks = {}
    for name, item in sorted(records.items()):
        path = Path(item["path"])
        expected_size = int(item["bytes"])
        expected_hash = str(item["sha256"])
        exists = path.is_file()
        actual_size = path.stat().st_size if exists else None
        actual_hash = sha256(path) if exists and actual_size == expected_size else None
        valid = exists and actual_size == expected_size and actual_hash == expected_hash
        checks[name] = {
            "path": str(path),
            "expected_bytes": expected_size,
            "expected_sha256": expected_hash,
            "actual_bytes": actual_size,
            "actual_sha256": actual_hash,
            "valid": bool(valid),
        }
        if not valid:
            raise RuntimeError("source artifact changed or missing: {}".format(path))
    return checks


def source_v25_row(rows: Sequence[dict], scene: str, seed: int) -> dict:
    matches = [
        row
        for row in rows
        if row["condition"] == "indoor_online_v25"
        and row["scene"] == scene
        and row["seed"] == seed
    ]
    if len(matches) != 1:
        raise ValueError(
            "expected one v25 source row for {} seed {}".format(scene, seed)
        )
    return matches[0]


def load_v26_row(
    root: Path, scene: str, seed: int, references: Sequence[dict]
) -> Tuple[dict, Optional[str]]:
    run = root / scene / "seed-{}".format(seed)
    row = {
        "condition": "indoor_v26_frozen_redecode",
        "condition_display": DISPLAY["indoor_v26_frozen_redecode"],
        "scene": scene,
        "seed": seed,
        "status": "pending",
        "run": str(run.resolve()),
        "source": str((run / "scene_metrics.json").resolve()),
        "inputs": {},
        "timing_s": {},
    }
    try:
        prepared = (run / "config.resolved.json").is_file()
        row["prepared"] = prepared
        events = latest_command_events(run / "command_log.jsonl")
        row["command_stages"] = events
        row["timing_s"] = {
            stage: float(event["elapsed_s"])
            for stage, event in events.items()
            if stage in {"decode_v26", "postprocess_frozen_semantics", "evaluate"}
            and "elapsed_s" in event
        }
        if prepared:
            resolved = read_json(run / "config.resolved.json")
            if resolved.get("scene") != scene or int(resolved.get("seed", -1)) != seed:
                raise ValueError("resolved scene/seed mismatch")
            if resolved.get("score_mode") != "max_occupancy_support":
                raise ValueError("unexpected v26 score mode")
            if not bool(resolved.get("source_read_only")):
                raise ValueError("source_read_only is not true")
            source_manifest = read_json(run / "manifest/source_files.json")
            source_checks = validate_recorded_files(source_manifest)
            row["source_artifact_audit"] = source_checks
            row["source_hashes"] = {
                name: item["expected_sha256"] for name, item in source_checks.items()
            }
            reference = source_v25_row(references, scene, seed)
            reference_hash = reference.get("source_sha256")
            if source_checks["scene_metrics"]["expected_sha256"] != reference_hash:
                raise ValueError("v25 scene metrics hash differs from frozen reference")

            source_report = Path(resolved["source_report"])
            if sha256(source_report) != str(resolved["source_report_sha256"]):
                raise ValueError("prepared source report hash changed")

        metrics_path = run / "scene_metrics.json"
        if metrics_path.is_file():
            payload = read_json(metrics_path)
            if payload.get("status") != "success":
                raise ValueError("scene_metrics status is not success")
            if payload.get("scene") != scene or int(payload.get("seed", -1)) != seed:
                raise ValueError("scene_metrics scene/seed mismatch")
            required_stages = (
                "decode_v26",
                "postprocess_frozen_semantics",
                "evaluate",
            )
            missing_stages = [stage for stage in required_stages if stage not in events]
            failed_stages = [
                stage
                for stage in required_stages
                if stage in events and int(events[stage].get("returncode", -1)) != 0
            ]
            if missing_stages or failed_stages:
                raise ValueError(
                    "successful metrics lack successful latest stages: missing={}, failed={}".format(
                        missing_stages, failed_stages
                    )
                )
            metric_values = payload.get("metrics", {})
            diagnostic_values = payload.get("instance_partition_diagnostics", {}).get(
                "fragmentation_merge", {}
            )
            row.update(
                {
                    "status": "success",
                    "metrics": required_numeric(metric_values, METRICS),
                    "diagnostics": required_numeric(diagnostic_values, DIAGNOSTICS),
                    "inputs": payload.get("inputs", {}),
                    "source_sha256": sha256(metrics_path),
                }
            )
            decode = read_json(run / "decoded/instance_mesh_v26_max_occupancy.json")
            postprocess = read_json(run / "postprocessed/postprocess.json")
            if decode.get("score_mode") != "max_occupancy_support":
                raise ValueError("decode manifest has wrong score mode")
            if bool(postprocess.get("mapping_uses_gt_semantic")):
                raise ValueError("semantic mapping unexpectedly uses GT")
            vision_queries = postprocess.get(
                "vision_encoder_forward_calls",
                postprocess.get(
                    "new_vision_queries", postprocess.get("new_vlm_queries", -1)
                ),
            )
            if int(vision_queries) != 0:
                raise ValueError("re-decode unexpectedly ran vision queries")
            if int(postprocess.get("image_feature_extraction_calls", 0)) != 0:
                raise ValueError("re-decode unexpectedly extracted image features")
            semantic_provenance = postprocess.get("semantic_provenance", {})
            visible_verified = semantic_provenance.get(
                "original_visible_instances_verified"
            )
            semantic_description = str(postprocess.get("semantic_decode", ""))
            if semantic_provenance and (
                visible_verified is None
                or int(visible_verified) <= 0
                or "equality" not in semantic_description
            ):
                raise ValueError("visible-label equality audit is absent")
            if semantic_provenance:
                if bool(semantic_provenance.get("mapping_uses_gt_semantic")):
                    raise ValueError("semantic provenance unexpectedly uses GT")
                if (
                    int(semantic_provenance.get("vision_encoder_forward_calls", -1))
                    != 0
                ):
                    raise ValueError("semantic provenance reports vision encoder calls")
                if (
                    int(semantic_provenance.get("image_feature_extraction_calls", -1))
                    != 0
                ):
                    raise ValueError(
                        "semantic provenance reports image feature extraction"
                    )
                if int(semantic_provenance.get("text_encoder_forward_calls", 0)) <= 0:
                    raise ValueError("semantic completion has no recorded text calls")
                if (
                    semantic_provenance.get("source_feature_sha256")
                    != row["source_hashes"]["instance_semantics"]
                ):
                    raise ValueError("semantic source-feature hash differs from source")
                if int(
                    semantic_provenance.get("complete_mapping_instances", -1)
                ) != int(postprocess.get("mapping_instances", -2)):
                    raise ValueError("complete semantic mapping count differs")
                checkpoints = semantic_provenance.get("text_checkpoint", {})
                expected_checkpoint_names = {
                    key.split("text_checkpoint_", 1)[1]
                    for key in row["source_hashes"]
                    if key.startswith("text_checkpoint_")
                }
                if set(checkpoints) != expected_checkpoint_names:
                    raise ValueError("text checkpoint provenance is incomplete")
                for filename, checkpoint in checkpoints.items():
                    source_key = "text_checkpoint_{}".format(filename)
                    if checkpoint.get("sha256") != row["source_hashes"].get(source_key):
                        raise ValueError(
                            "text checkpoint hash differs for {}".format(filename)
                        )
            for key in ("model", "surface"):
                source_key = "model" if key == "model" else "surface"
                if sha256(Path(decode[key])) != row["source_hashes"][source_key]:
                    raise ValueError(
                        "decoded {} differs from frozen source".format(key)
                    )
            if (
                postprocess["source_hashes"]["instance_semantics"]
                != row["source_hashes"]["instance_semantics"]
            ):
                raise ValueError(
                    "postprocess semantic-feature hash differs from source"
                )
            decoded_output = Path(decode["output"])
            if postprocess["source_hashes"]["surface"] != sha256(decoded_output):
                raise ValueError("postprocess surface hash differs from decoded output")
            row["frozen_source_validation"] = {
                "fitted_model_unchanged": True,
                "common_surface_unchanged": True,
                "source_object_features_unchanged": True,
                "old_visible_object_classes_unchanged": (
                    True if semantic_provenance else None
                ),
                "new_vision_queries": 0,
                "text_only_class_completion": bool(
                    semantic_provenance
                    and int(semantic_provenance.get("text_encoder_forward_calls", 0))
                    > 0
                ),
                "gt_used_for_prediction": False,
            }
            row["counts"] = {
                "predicted_instances": int(metric_values["num_pred_instances"]),
                "recovered_hidden_instance_ids": [
                    int(value)
                    for value in postprocess.get("recovered_mapping_instances", [])
                ],
            }
            return row, None

        failed = [
            (stage, event)
            for stage, event in events.items()
            if int(event.get("returncode", 0)) != 0
        ]
        if failed:
            stage, event = failed[-1]
            row["status"] = "failed"
            row["failure_stage"] = stage
            reason = "{} seed {}: stage {} returned {}".format(
                scene, seed, stage, event.get("returncode")
            )
            row["reason"] = reason
            return row, reason
        row["reason"] = (
            "prepared/running; successful scene_metrics.json not present"
            if prepared
            else "expected run is not prepared"
        )
        return row, None
    except Exception as error:
        row["status"] = "failed"
        row["reason"] = "{}: {}".format(type(error).__name__, error)
        return row, "{} seed {}: {}".format(scene, seed, row["reason"])


def audit_prior_attempt(root: Path) -> dict:
    """Retain failed/pending predecessor attempts outside the selected six cases."""

    result = {"runs_root": str(root.resolve()), "cases": [], "status": "not_found"}
    if not root.is_dir():
        return result
    result["status"] = "present"
    for scene in SCENES:
        for seed in SEEDS:
            run = root / scene / "seed-{}".format(seed)
            if not run.exists():
                continue
            events = latest_command_events(run / "command_log.jsonl")
            case = {
                "scene": scene,
                "seed": seed,
                "run": str(run.resolve()),
                "selected_for_current_aggregate": False,
                "latest_stage_events": events,
            }
            failures = [
                (stage, event)
                for stage, event in events.items()
                if int(event.get("returncode", 0)) != 0
            ]
            if failures:
                stage, event = failures[-1]
                case["status"] = "failed"
                case["failure_stage"] = stage
                case["returncode"] = int(event.get("returncode", -1))
                log = Path(event.get("log", ""))
                if log.is_file():
                    case["failure_log"] = str(log.resolve())
                    case["failure_log_sha256"] = sha256(log)
            elif (run / "scene_metrics.json").is_file():
                case["status"] = "success_not_selected"
                case["scene_metrics_sha256"] = sha256(run / "scene_metrics.json")
            else:
                case["status"] = "pending_not_selected"
            result["cases"].append(case)
    return result


def expected_seeds(condition: str) -> Tuple[int, ...]:
    return (0,) if condition == "ovo_slam" else SEEDS


def sample_std(values: np.ndarray) -> float:
    return float(values.std(ddof=1)) if len(values) > 1 else 0.0


def summarize_scenes(rows: Sequence[dict]) -> dict:
    result = {}
    for condition in METHODS:
        result[condition] = {}
        for scene in SCENES:
            expected = expected_seeds(condition)
            selected = [
                row
                for row in rows
                if row["condition"] == condition and row["scene"] == scene
            ]
            by_seed = {int(row["seed"]): row for row in selected}
            missing = [seed for seed in expected if seed not in by_seed]
            unsuccessful = [
                seed
                for seed in expected
                if seed in by_seed and by_seed[seed]["status"] != "success"
            ]
            summary = {
                "status": (
                    "complete" if not missing and not unsuccessful else "incomplete"
                ),
                "expected_seeds": list(expected),
                "missing_seeds": missing,
                "unsuccessful_seeds": unsuccessful,
            }
            if summary["status"] == "complete":
                summary["metrics"] = {}
                summary["diagnostics"] = {}
                for group, keys in (("metrics", METRICS), ("diagnostics", DIAGNOSTICS)):
                    for key in keys:
                        values = np.asarray(
                            [by_seed[seed][group][key] for seed in expected], np.float64
                        )
                        summary[group][key] = {
                            "seed_mean": float(values.mean()),
                            "seed_std": sample_std(values),
                            "num_seeds": len(values),
                        }
            result[condition][scene] = summary
    return result


def statistic(values: Sequence[float], rng_seed: int) -> dict:
    array = np.asarray(values, np.float64)
    rng = np.random.default_rng(rng_seed)
    samples = array[
        rng.integers(0, len(array), size=(BOOTSTRAP_SAMPLES, len(array)))
    ].mean(axis=1)
    return {
        "macro_mean": float(array.mean()),
        "scene_std": sample_std(array),
        "scene_bootstrap_95_ci": [
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        ],
        "num_scenes": len(array),
    }


def summarize_methods(scene_summaries: Mapping[str, object]) -> dict:
    result = {}
    for condition_index, condition in enumerate(METHODS):
        scenes = scene_summaries[condition]
        complete = all(scenes[scene]["status"] == "complete" for scene in SCENES)
        summary = {"status": "complete" if complete else "incomplete"}
        if complete:
            summary["metrics"] = {}
            summary["diagnostics"] = {}
            key_index = 0
            for group, keys in (("metrics", METRICS), ("diagnostics", DIAGNOSTICS)):
                for key in keys:
                    values = [
                        scenes[scene][group][key]["seed_mean"] for scene in SCENES
                    ]
                    summary[group][key] = statistic(
                        values, BOOTSTRAP_SEED + condition_index * 100 + key_index
                    )
                    key_index += 1
        result[condition] = summary
    return result


def paired_v26_deltas(scene_summaries: Mapping[str, object]) -> dict:
    result = {}
    target = scene_summaries["indoor_v26_frozen_redecode"]
    for condition_index, condition in enumerate(REFERENCE_METHODS):
        ready = all(
            target[scene]["status"] == "complete"
            and scene_summaries[condition][scene]["status"] == "complete"
            for scene in SCENES
        )
        comparison = {"status": "complete" if ready else "incomplete"}
        if ready:
            comparison["metrics"] = {}
            comparison["diagnostics"] = {}
            key_index = 0
            for group, keys in (("metrics", METRICS), ("diagnostics", DIAGNOSTICS)):
                for key in keys:
                    deltas = [
                        target[scene][group][key]["seed_mean"]
                        - scene_summaries[condition][scene][group][key]["seed_mean"]
                        for scene in SCENES
                    ]
                    value = statistic(
                        deltas,
                        BOOTSTRAP_SEED + 1000 + condition_index * 100 + key_index,
                    )
                    value["scene_deltas"] = {
                        scene: float(delta) for scene, delta in zip(SCENES, deltas)
                    }
                    comparison[group][key] = value
                    key_index += 1
        result[condition] = comparison
    return result


def timing_summary(rows: Sequence[dict]) -> dict:
    result = {
        "status": "incomplete",
        "scope": "offline re-decode, text-only class completion/projection, and evaluation only",
    }
    selected = [
        row
        for row in rows
        if row["condition"] == "indoor_v26_frozen_redecode"
        and row["status"] == "success"
    ]
    if len(selected) != len(SCENES) * len(SEEDS):
        result["complete_cases"] = len(selected)
        result["expected_cases"] = len(SCENES) * len(SEEDS)
        return result
    result["status"] = "complete"
    result["stages"] = {}
    for stage in ("decode_v26", "postprocess_frozen_semantics", "evaluate"):
        values = np.asarray([row["timing_s"][stage] for row in selected], np.float64)
        result["stages"][stage] = {
            "mean_s": float(values.mean()),
            "p50_s": float(np.percentile(values, 50)),
            "p95_s": float(np.percentile(values, 95)),
            "cases": len(values),
        }
    totals = np.asarray(
        [sum(row["timing_s"][stage] for stage in result["stages"]) for row in selected],
        np.float64,
    )
    result["offline_total"] = {
        "mean_s": float(totals.mean()),
        "p50_s": float(np.percentile(totals, 50)),
        "p95_s": float(np.percentile(totals, 95)),
    }
    return result


def save_figure(figure, output: Path, name: str) -> None:
    figure.tight_layout()
    figure.savefig(output / "{}.png".format(name), dpi=220, bbox_inches="tight")
    figure.savefig(output / "{}.pdf".format(name), bbox_inches="tight")
    plt.close(figure)


def metric_comparison(methods: Mapping[str, object], output: Path) -> None:
    groups = (
        ("metrics", METRICS[:4], "instance partition"),
        ("metrics", METRICS[4:7], "semantic"),
        ("metrics", METRICS[7:], "semantic-instance AP"),
        ("diagnostics", DIAGNOSTICS, "failure modes (lower is better)"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(16, 10))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    x = np.arange(len(METHODS), dtype=np.float64)
    for axis, (group, keys, title) in zip(axes.flat, groups):
        width = 0.78 / len(keys)
        for index, key in enumerate(keys):
            values = []
            for condition in METHODS:
                summary = methods[condition]
                values.append(
                    np.nan
                    if summary["status"] != "complete"
                    else summary[group][key]["macro_mean"]
                )
            axis.bar(
                x + (index - (len(keys) - 1) / 2.0) * width,
                values,
                width,
                label=METRIC_LABELS[key],
                color=colors[index],
            )
        axis.set_xticks(x)
        axis.set_xticklabels(
            [DISPLAY[name] for name in METHODS], rotation=24, ha="right"
        )
        axis.set_ylim(0.0, 1.0)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.2)
        axis.legend(fontsize=7)
        if methods["indoor_v26_frozen_redecode"]["status"] != "complete":
            axis.text(
                x[-1],
                0.04,
                "pending",
                rotation=90,
                ha="center",
                va="bottom",
                color="crimson",
            )
    figure.suptitle("Two-scene development macro after seed-mean within scene")
    save_figure(figure, output, "01_metric_comparison")


def scene_delta_figure(scene_summaries: Mapping[str, object], output: Path) -> None:
    keys = METRICS + DIAGNOSTICS
    figure, axis = plt.subplots(figsize=(13, 5.4))
    target = scene_summaries["indoor_v26_frozen_redecode"]
    baseline = scene_summaries["indoor_online_v25"]
    if all(
        target[scene]["status"] == "complete"
        and baseline[scene]["status"] == "complete"
        for scene in SCENES
    ):
        values = np.asarray(
            [
                [
                    target[scene]["metrics" if key in METRICS else "diagnostics"][key][
                        "seed_mean"
                    ]
                    - baseline[scene]["metrics" if key in METRICS else "diagnostics"][
                        key
                    ]["seed_mean"]
                    for key in keys
                ]
                for scene in SCENES
            ],
            np.float64,
        )
        image = axis.imshow(values, cmap="RdBu", aspect="auto", vmin=-0.2, vmax=0.2)
        for row_index in range(len(SCENES)):
            for column_index in range(len(keys)):
                axis.text(
                    column_index,
                    row_index,
                    "{:+.3f}".format(values[row_index, column_index]),
                    ha="center",
                    va="center",
                    fontsize=7,
                )
        figure.colorbar(image, ax=axis, label="v26 − v25")
    else:
        axis.text(
            0.5,
            0.5,
            "v26 scene means pending until all 6 development cases succeed",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
        axis.set_xlim(-0.5, len(keys) - 0.5)
        axis.set_ylim(len(SCENES) - 0.5, -0.5)
    axis.set_xticks(range(len(keys)))
    axis.set_xticklabels([METRIC_LABELS[key] for key in keys], rotation=35, ha="right")
    axis.set_yticks(range(len(SCENES)))
    axis.set_yticklabels(SCENES)
    axis.set_title("Per-scene seed-mean delta: frozen v26 re-decode minus v25")
    save_figure(figure, output, "02_v26_minus_v25_scene_deltas")


def positions(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    vertices = PlyData.read(str(path), mmap=True)["vertex"].data
    names = set(vertices.dtype.names or ())
    if not {"x", "y", "z", "label"}.issubset(names):
        raise ValueError("qualitative PLY lacks x/y/z/label: {}".format(path))
    xyz = np.column_stack((vertices["x"], vertices["y"], vertices["z"]))
    labels = np.asarray(vertices["label"], np.uint64)
    return xyz, labels


def identity_colors(labels: np.ndarray) -> np.ndarray:
    values = np.asarray(labels, np.uint64)
    hashed = values * np.uint64(11400714819323198485)
    colors = (
        np.column_stack(
            (
                48 + ((hashed >> np.uint64(0)) & np.uint64(191)),
                48 + ((hashed >> np.uint64(16)) & np.uint64(191)),
                48 + ((hashed >> np.uint64(32)) & np.uint64(191)),
            )
        ).astype(np.float32)
        / 255.0
    )
    colors[values == 0] = np.asarray((0.78, 0.78, 0.78), np.float32)
    return colors


def qualitative_figure(rows: Sequence[dict], output: Path) -> List[str]:
    errors = []
    figure, axes = plt.subplots(len(SCENES), 3, figsize=(15, 8))
    for row_index, scene in enumerate(SCENES):
        v25 = next(
            row
            for row in rows
            if row["condition"] == "indoor_online_v25"
            and row["scene"] == scene
            and row["seed"] == 0
        )
        v26_matches = [
            row
            for row in rows
            if row["condition"] == "indoor_v26_frozen_redecode"
            and row["scene"] == scene
            and row["seed"] == 0
        ]
        panels = [
            (Path(v25["inputs"]["gt_instance"]), "GT instance"),
            (Path(v25["inputs"]["pred_instance"]), "v25 · seed 0"),
            (
                (
                    Path(v26_matches[0]["inputs"]["pred_instance"])
                    if v26_matches and v26_matches[0]["status"] == "success"
                    else None
                ),
                "v26 · seed 0",
            ),
        ]
        try:
            gt_xyz, _ = positions(panels[0][0])
            x_limits = (float(gt_xyz[:, 0].min()), float(gt_xyz[:, 0].max()))
            z_limits = (float(gt_xyz[:, 2].min()), float(gt_xyz[:, 2].max()))
            x_pad = max(0.1, 0.02 * (x_limits[1] - x_limits[0]))
            z_pad = max(0.1, 0.02 * (z_limits[1] - z_limits[0]))
        except Exception as error:
            errors.append("{} GT view: {}".format(scene, error))
            x_limits, z_limits, x_pad, z_pad = (0, 1), (0, 1), 0, 0
        for column_index, (path, title) in enumerate(panels):
            axis = axes[row_index, column_index]
            if path is None or not path.is_file():
                axis.text(
                    0.5,
                    0.5,
                    "pending",
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
            else:
                try:
                    xyz, labels = positions(path)
                    keep = np.linspace(
                        0, len(xyz) - 1, min(120000, len(xyz)), dtype=np.int64
                    )
                    axis.scatter(
                        xyz[keep, 0],
                        xyz[keep, 2],
                        c=identity_colors(labels[keep]),
                        s=0.12,
                        linewidths=0,
                        rasterized=True,
                    )
                except Exception as error:
                    errors.append("{} {}: {}".format(scene, title, error))
                    axis.text(
                        0.5,
                        0.5,
                        "load failed",
                        ha="center",
                        va="center",
                        transform=axis.transAxes,
                    )
            axis.set_xlim(x_limits[0] - x_pad, x_limits[1] + x_pad)
            axis.set_ylim(z_limits[0] - z_pad, z_limits[1] + z_pad)
            axis.set_aspect("equal")
            axis.set_axis_off()
            axis.set_title("{} · {}".format(scene, title))
    figure.suptitle(
        "Fixed full-scene top-down view; seed 0 fixed a priori, not selected by score"
    )
    save_figure(figure, output, "03_gt_v25_v26_topdown")
    return errors


def covariance(upper: np.ndarray) -> np.ndarray:
    values = np.asarray(upper, np.float64)
    return np.asarray(
        (
            (values[0], values[1], values[2]),
            (values[1], values[3], values[4]),
            (values[2], values[4], values[5]),
        )
    )


def ellipse(axis, mean, covariance_matrix, color, alpha=0.3) -> None:
    planar = np.asarray(covariance_matrix)[np.ix_((0, 2), (0, 2))]
    values, vectors = np.linalg.eigh(planar)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0)
    vectors = vectors[:, order]
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    axis.add_patch(
        Ellipse(
            np.asarray(mean)[[0, 2]],
            4.0 * np.sqrt(values[0]),
            4.0 * np.sqrt(values[1]),
            angle=angle,
            fill=False,
            edgecolor=color,
            alpha=alpha,
            linewidth=0.38,
        )
    )


def ellipsoid_figure(rows: Sequence[dict], output: Path) -> Tuple[dict, List[str]]:
    from gmmapro.backends.gmmap_instance import AssociationConfig, GMMapInstanceBackend
    from gmmapro.evaluation.gmm_compression import load_model

    figure, axes = plt.subplots(len(SCENES), 2, figsize=(14, 10))
    audit, errors = {}, []
    for row_index, scene in enumerate(SCENES):
        v25 = next(
            row
            for row in rows
            if row["condition"] == "indoor_online_v25"
            and row["scene"] == scene
            and row["seed"] == 0
        )
        source_root = Path(v25["source"]).parent
        native_path = source_root / "serialized_map/map.gmmap"
        model_path = source_root / "serialized_map/lineage_instance_gmm.bin"
        expected = v25.get("artifact_audit", {}).get("required_files", {})
        try:
            expected_native = expected["serialized_map/map.gmmap"]["sha256"]
            expected_model = expected["serialized_map/lineage_instance_gmm.bin"][
                "sha256"
            ]
            if sha256(native_path) != expected_native:
                raise ValueError("native map hash differs from frozen v25 report")
            if sha256(model_path) != expected_model:
                raise ValueError("model hash differs from frozen v25 report")
            backend = GMMapInstanceBackend.from_saved_native_map(
                str(native_path), config=AssociationConfig()
            )
            lower = np.full(3, -1e6, np.float32)
            upper = np.full(3, 1e6, np.float32)
            occupied = [
                backend._component_from_native(item)
                for item in backend._map.query_components(lower, upper, True)
            ]
            free = [
                backend._component_from_native(item)
                for item in backend._map.query_components(lower, upper, False)
            ]
            model = load_model(model_path)
            for component in occupied[:: max(1, len(occupied) // 1800)]:
                ellipse(
                    axes[row_index, 0],
                    component.mean_xyz,
                    component.covariance_xyz,
                    "#2878B5",
                    0.28,
                )
            for component in free[:: max(1, len(free) // 700)]:
                ellipse(
                    axes[row_index, 0],
                    component.mean_xyz,
                    component.covariance_xyz,
                    "#777777",
                    0.22,
                )
            for record in model.records:
                label = int(record["label"])
                ellipse(
                    axes[row_index, 1],
                    record["mean"],
                    covariance(record["covariance_upper"]),
                    "#{:06x}".format((label * 2654435761) & 0xFFFFFF),
                    0.55,
                )
            means = np.asarray(
                [component.mean_xyz for component in occupied + free]
                + [record["mean"] for record in model.records],
                np.float64,
            )
            if len(means):
                low = means[:, (0, 2)].min(axis=0)
                high = means[:, (0, 2)].max(axis=0)
                pad = np.maximum(0.2, 0.03 * (high - low))
                for axis in axes[row_index]:
                    axis.set_xlim(low[0] - pad[0], high[0] + pad[0])
                    axis.set_ylim(low[1] - pad[1], high[1] + pad[1])
            audit[scene] = {
                "visualized_seed": 0,
                "native_map": str(native_path),
                "native_map_sha256": sha256(native_path),
                "fitted_model": str(model_path),
                "fitted_model_sha256": sha256(model_path),
                "occupied_components": len(occupied),
                "free_components": len(free),
                "instance_components": int(model.component_count),
                "instance_objects": int(model.source_instance_count),
                "geometry_role": "frozen v25 source; v26 changes decoding only",
            }
        except Exception as error:
            message = "{} ellipsoids: {}".format(scene, error)
            errors.append(message)
            for axis in axes[row_index]:
                axis.text(
                    0.5,
                    0.5,
                    message,
                    ha="center",
                    va="center",
                    transform=axis.transAxes,
                )
        axes[row_index, 0].set_title("{} · native occupied/free 2σ".format(scene))
        axes[row_index, 1].set_title(
            "{} · frozen fitted instance ellipsoids 2σ".format(scene)
        )
        for axis in axes[row_index]:
            axis.set_aspect("equal")
            axis.grid(alpha=0.15)
            axis.set_xlabel("world x [m]")
            axis.set_ylabel("world z [m]")
    figure.suptitle(
        "Frozen v25 geometry reused by v26; no re-fit and no GT geometry input"
    )
    save_figure(figure, output, "04_frozen_source_ellipsoids")
    return audit, errors


def timing_figure(timing: Mapping[str, object], output: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 4.8))
    stages = ("decode_v26", "postprocess_frozen_semantics", "evaluate")
    if timing["status"] == "complete":
        means = [timing["stages"][stage]["mean_s"] for stage in stages]
        p95 = [timing["stages"][stage]["p95_s"] for stage in stages]
        axis.bar(range(len(stages)), means, color="#4C78A8", label="mean")
        axis.scatter(range(len(stages)), p95, color="#E45756", label="P95")
        axis.legend()
    else:
        axis.text(
            0.5,
            0.5,
            "timing pending: {}/{} successful cases".format(
                timing.get("complete_cases", 0), timing.get("expected_cases", 6)
            ),
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    axis.set_xticks(range(len(stages)))
    axis.set_xticklabels(
        ("surface re-decode", "text-only class completion + projection", "evaluation")
    )
    axis.set_ylabel("seconds per complete scene/seed case")
    axis.set_title("Offline re-decode/evaluation timing; not online mapping FPS")
    axis.grid(axis="y", alpha=0.2)
    save_figure(figure, output, "05_offline_redecode_evaluation_timing")


def format_value(value: Optional[float]) -> str:
    return "—" if value is None else "{:.4f}".format(value)


def write_seed_csv(path: Path, rows: Sequence[dict]) -> None:
    fields = (
        "condition",
        "scene",
        "seed",
        "status",
        *METRICS,
        *DIAGNOSTICS,
        "source",
        "source_sha256",
        "reason",
    )
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            output_row = {key: row.get(key, "") for key in fields}
            output_row.update(row.get("metrics", {}))
            output_row.update(row.get("diagnostics", {}))
            writer.writerow(output_row)


def write_readme(
    output: Path,
    rows: Sequence[dict],
    scene_summaries: Mapping[str, object],
    method_summaries: Mapping[str, object],
    paired: Mapping[str, object],
    timing: Mapping[str, object],
    prior_attempt: Mapping[str, object],
    failures: Sequence[str],
    visualization_errors: Sequence[str],
) -> None:
    v26_rows = [row for row in rows if row["condition"] == "indoor_v26_frozen_redecode"]
    success_count = sum(row["status"] == "success" for row in v26_rows)
    pending_count = sum(row["status"] == "pending" for row in v26_rows)
    failed_count = sum(row["status"] == "failed" for row in v26_rows)
    lines = [
        "# Indoor v26 frozen responsibility-max re-decode",
        "",
        "This is a bounded **two-scene development report** for Replica `office0` and `room0`, seeds 0/1/2. It is not an eight-scene Replica result and its two-scene bootstrap interval must not be generalized beyond these development scenes.",
        "",
        "v26 changes final common-surface decoding from v25 `occupancy_support` to `max_occupancy_support`. The fitted lineage GMM, common-surface mesh, frozen object features, RGB-D, poses, online association and mapping outputs are unchanged. A text-only pass completes classes for objects hidden by the old decoder; it performs zero vision/image-feature calls and must exactly reproduce every previously visible object's class. GT labels are used only by the unchanged evaluator and to color the GT qualitative panel; GT vertex positions define the fixed common evaluation surface, but neither GT identity nor semantic labels predict v26 outputs.",
        "",
        "Every successful case re-hashes the immutable source manifest, including the fitted model, common-surface mesh, object-feature/semantic artifact and local text-checkpoint files. Any drift makes that case fail instead of entering an aggregate.",
        "",
        "Current completion: **{}/6 success**, **{} pending**, **{} failed**. Missing and failed cases are listed rather than removed.".format(
            success_count, pending_count, failed_count
        ),
        "",
        "## Expected v26 cases",
        "",
        "| scene | seed | status | reason |",
        "|---|---:|---|---|",
    ]
    for row in v26_rows:
        lines.append(
            "| {} | {} | {} | {} |".format(
                row["scene"], row["seed"], row["status"], row.get("reason", "")
            )
        )
    lines += [
        "",
        "## Scene means",
        "",
        "Each stochastic method is averaged over seeds within each scene first. OVO-SLAM has one deterministic applicable seed. The legacy `instance_ap*` fields are released OVI mean precision at one IoU threshold, so this report labels them mP@τ; they are neither F1 nor ranked average precision. SI-AP retains the separate semantic-instance evaluator's AP definition.",
        "",
        "| scene | method | inst mIoU | mP25 | mP50 | mP75 | sem mIoU | f-mIoU | mAcc | SI-AP25 | SI-AP50 | SI-APall | unlabeled | fragment | merge |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scene in SCENES:
        for condition in METHODS:
            summary = scene_summaries[condition][scene]
            metric = (
                {key: summary["metrics"][key]["seed_mean"] for key in METRICS}
                if summary["status"] == "complete"
                else {}
            )
            diagnostic = (
                {key: summary["diagnostics"][key]["seed_mean"] for key in DIAGNOSTICS}
                if summary["status"] == "complete"
                else {}
            )
            values = [metric.get(key) for key in METRICS] + [
                diagnostic.get(key) for key in DIAGNOSTICS
            ]
            lines.append(
                "| {} | {}{} | {} |".format(
                    scene,
                    DISPLAY[condition],
                    " (incomplete)" if summary["status"] != "complete" else "",
                    " | ".join(format_value(value) for value in values),
                )
            )
    lines += [
        "",
        "## Two-scene macro",
        "",
        "Scene means are then averaged with equal scene weight. `scene std` and the 20,000-resample scene-bootstrap 95% CI are machine-readable in `aggregate.json`; with only two development scenes, the CI is descriptive and cannot support population-level claims.",
        "",
        "| method | inst mIoU | mP25 | mP50 | mP75 | sem mIoU | f-mIoU | mAcc | SI-AP25 | SI-AP50 | SI-APall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for condition in METHODS:
        summary = method_summaries[condition]
        values = (
            [summary["metrics"][key]["macro_mean"] for key in METRICS]
            if summary["status"] == "complete"
            else [None] * len(METRICS)
        )
        lines.append(
            "| {}{} | {} |".format(
                DISPLAY[condition],
                " (incomplete)" if summary["status"] != "complete" else "",
                " | ".join(format_value(value) for value in values),
            )
        )
    lines += ["", "## Paired development delta", ""]
    v25_delta = paired["indoor_online_v25"]
    if v25_delta["status"] == "complete":
        lines += [
            "The primary paired comparison is v26 minus v25 after seed-mean within each scene:",
            "",
            "| metric | macro delta | scene std | paired scene-bootstrap 95% CI |",
            "|---|---:|---:|---:|",
        ]
        for key in METRICS + DIAGNOSTICS:
            group = "metrics" if key in METRICS else "diagnostics"
            value = v25_delta[group][key]
            lines.append(
                "| {} | {:+.4f} | {:.4f} | [{:+.4f}, {:+.4f}] |".format(
                    METRIC_LABELS[key],
                    value["macro_mean"],
                    value["scene_std"],
                    value["scene_bootstrap_95_ci"][0],
                    value["scene_bootstrap_95_ci"][1],
                )
            )
    else:
        lines.append(
            "Paired v26−v25 statistics are pending until all six v26 cases succeed."
        )
    completed_v26 = [
        row for row in v26_rows if row["status"] == "success" and "counts" in row
    ]
    if completed_v26:
        lines += [
            "",
            "### Identity-denominator audit",
            "",
            "This mechanism table is case-wise provenance, not an available-case aggregate. Newly exposed native identities remain predictions in the released mean-precision denominator; added coverage therefore cannot be promoted as an improvement when mP falls.",
            "",
            "| scene | seed | v25 predicted IDs | v26 predicted IDs | newly exposed IDs | v25 mP50 | v26 mP50 |",
            "|---|---:|---:|---:|---|---:|---:|",
        ]
        for row in completed_v26:
            baseline = next(
                item
                for item in rows
                if item["condition"] == "indoor_online_v25"
                and item["scene"] == row["scene"]
                and item["seed"] == row["seed"]
            )
            lines.append(
                "| {} | {} | {} | {} | {} | {:.4f} | {:.4f} |".format(
                    row["scene"],
                    row["seed"],
                    baseline["counts"]["predicted_instances"],
                    row["counts"]["predicted_instances"],
                    ", ".join(
                        str(value)
                        for value in row["counts"]["recovered_hidden_instance_ids"]
                    )
                    or "none",
                    baseline["metrics"]["instance_ap50"],
                    row["metrics"]["instance_ap50"],
                )
            )
    lines += [
        "",
        "## Timing boundary",
        "",
        "Only the offline surface re-decode, text-only class completion/projection and evaluator stages are timed. These numbers do not modify or measure online mapping FPS.",
        "",
    ]
    if timing["status"] == "complete":
        lines += [
            "| stage | mean seconds/case | P50 | P95 |",
            "|---|---:|---:|---:|",
        ]
        for stage, value in timing["stages"].items():
            lines.append(
                "| {} | {:.3f} | {:.3f} | {:.3f} |".format(
                    stage, value["mean_s"], value["p50_s"], value["p95_s"]
                )
            )
    else:
        lines.append(
            "Complete timing is pending ({}/6 successful cases).".format(
                timing.get("complete_cases", 0)
            )
        )
    lines += [
        "",
        "## Figures and artifacts",
        "",
        "- `01_metric_comparison`: complete two-scene macro comparisons; v26 is explicitly pending until complete.",
        "- `02_v26_minus_v25_scene_deltas`: per-scene seed-mean deltas, never an available-case subset.",
        "- `03_gt_v25_v26_topdown`: fixed, full-scene x/z view using seed 0 chosen a priori; no advantageous crop is selected.",
        "- `04_frozen_source_ellipsoids`: real v25 occupied/free and fitted instance ellipsoids. v26 reuses this exact fitted geometry and only changes decoding.",
        "- `05_offline_redecode_evaluation_timing`: offline re-decode, text-only classification/projection and evaluation only.",
        "- `scene_wise.json`, `scene_seed_metrics.csv`, `aggregate.json`, and `manifest.json`: raw status, metrics, hashes, hierarchy and paired statistics.",
        "",
        "The GMM oracle here compresses frozen OVI predicted instance IDs (ovi_label_gmm_oracle); it is not a GT-instance oracle and is not an online method. Historical OVI/OVO/GMMap rows provide system-level context, not proof of a representation-only effect; the controlled primary comparison is v26 against its exact frozen v25 sources. No undeveloped scene is read for v26 tuning or selection.",
    ]
    prior_cases = prior_attempt.get("cases", [])
    if prior_cases:
        lines += [
            "",
            "## Superseded attempt retained",
            "",
            "The prior `{}` tree is excluded from every current aggregate but retained below so its failure is not silently erased.".format(
                prior_attempt["runs_root"]
            ),
            "",
            "| scene | seed | prior status | failure stage |",
            "|---|---:|---|---|",
        ]
        for case in prior_cases:
            lines.append(
                "| {} | {} | {} | {} |".format(
                    case["scene"],
                    case["seed"],
                    case["status"],
                    case.get("failure_stage", ""),
                )
            )
    all_errors = list(failures) + list(visualization_errors)
    if all_errors:
        lines += ["", "## Failures and incomplete artifacts", ""]
        lines.extend("- {}".format(error) for error in all_errors)
    (output / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument(
        "--prior-attempt-root", type=Path, default=DEFAULT_PRIOR_ATTEMPT
    )
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    references = reference_rows(args.reference)
    # Preserve the artifact audit used for the frozen-geometry figure without
    # duplicating every large v25 record in the compact row schema.
    reference_payload = read_json(args.reference)["replica"]
    audit_lookup = {
        (record["method"], record["scene"], int(record["seed"])): record.get(
            "artifact_audit", {}
        )
        for method in REFERENCE_METHODS
        for record in reference_payload[method]
        if record.get("scene") in SCENES and int(record.get("seed", -1)) in SEEDS
    }
    for row in references:
        row["artifact_audit"] = audit_lookup.get(
            (row["condition"], row["scene"], row["seed"]), {}
        )

    v26_rows, failures = [], []
    for scene in SCENES:
        for seed in SEEDS:
            row, failure = load_v26_row(args.runs_root, scene, seed, references)
            v26_rows.append(row)
            if failure:
                failures.append(failure)
    rows = references + v26_rows
    scene_summaries = summarize_scenes(rows)
    method_summaries = summarize_methods(scene_summaries)
    paired = paired_v26_deltas(scene_summaries)
    timing = timing_summary(rows)
    prior_attempt = audit_prior_attempt(args.prior_attempt_root)

    metric_comparison(method_summaries, args.output)
    scene_delta_figure(scene_summaries, args.output)
    qualitative_errors = qualitative_figure(rows, args.output)
    ellipsoid_audit, ellipsoid_errors = ellipsoid_figure(rows, args.output)
    timing_figure(timing, args.output)
    visualization_errors = qualitative_errors + ellipsoid_errors

    write_json(
        args.output / "scene_wise.json",
        {
            "schema_version": 1,
            "protocol": "Replica office0/room0 development, seeds 0/1/2; OVO deterministic seed 0",
            "rows": rows,
        },
    )
    write_seed_csv(args.output / "scene_seed_metrics.csv", rows)
    write_json(
        args.output / "aggregate.json",
        {
            "schema_version": 1,
            "warning": "Two development scenes only; bootstrap CI is not generalizable.",
            "hierarchy": "seed metrics -> seed mean within scene -> equal-weight scene macro/std/bootstrap",
            "scene_summaries": scene_summaries,
            "method_summaries": method_summaries,
            "paired_v26_minus_reference": paired,
            "timing": timing,
            "ellipsoid_source_audit": ellipsoid_audit,
            "superseded_attempt": prior_attempt,
            "failures": failures,
            "visualization_errors": visualization_errors,
        },
    )
    manifest = {
        "schema_version": 1,
        "generated_by": str(Path(__file__).resolve()),
        "generated_by_sha256": sha256(Path(__file__).resolve()),
        "integration_commit": revision(ROOT),
        "ovi_commit": revision(ROOT / "third_party" / "OVI-MAP"),
        "gmmap_commit": revision(ROOT / "third_party" / "GMMap"),
        "reference": str(args.reference.resolve()),
        "reference_sha256": sha256(args.reference),
        "runs_root": str(args.runs_root.resolve()),
        "superseded_attempt_root": str(args.prior_attempt_root.resolve()),
        "output": str(args.output.resolve()),
        "development_scenes": list(SCENES),
        "seeds": list(SEEDS),
        "bootstrap": {"seed": BOOTSTRAP_SEED, "samples": BOOTSTRAP_SAMPLES},
        "score_mode": "max_occupancy_support",
        "selection_policy": "fixed office0/room0 and seeds 0/1/2; no other scenes read",
        "timing_scope": "offline re-decode, text-only class completion/projection, evaluation; not online FPS",
    }
    write_json(args.output / "manifest.json", manifest)
    write_readme(
        args.output,
        rows,
        scene_summaries,
        method_summaries,
        paired,
        timing,
        prior_attempt,
        failures,
        visualization_errors,
    )


if __name__ == "__main__":
    main()
