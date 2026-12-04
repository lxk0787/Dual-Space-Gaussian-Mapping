#!/usr/bin/env python3
"""Re-decode the frozen indoor-v25 GMMs with the v26 max decoder.

The source runs are selected only through the validated v25 report.  Mapping,
OVI identity, fitted Gaussian records, common-surface geometry, selected views,
and image features are read-only.  Object semantic classes are recreated from
the saved v25 object features using the original text-only SigLIP policy and
are gated against every class observable in the old prediction.  No image
feature is recomputed and ground-truth semantics never construct the mapping.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import pickle
import shlex
import subprocess
import sys
import time
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from plyfile import PlyData
from scipy.spatial import cKDTree


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = (
    PROJECT_ROOT / "reports/latest/indoor_ovi_protocol_v25/scene_wise.json"
)
DEFAULT_RUNS_ROOT = Path("/runs/indoor-v26-responsibility-max-redecode-dev-r2")
EXPECTED_SCENES = ("office0", "room0")
EXPECTED_SEEDS = (0, 1, 2)
DEFAULT_CHECKPOINT_ROOT = Path("/checkpoints/huggingface")
TEXT_CHECKPOINT_FILES = (
    "config.json", "model.safetensors", "special_tokens_map.json",
    "spiece.model", "tokenizer.json", "tokenizer_config.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_immutable_json(path: Path, value: object) -> None:
    payload = json_bytes(value)
    if path.exists():
        if path.read_bytes() != payload:
            raise RuntimeError("existing prepared file differs: {}".format(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def require_file(path: Path, description: str) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError("missing {}: {}".format(description, path))
    return path


def parse_csv_strings(value: str) -> Tuple[str, ...]:
    result = tuple(item.strip() for item in value.split(",") if item.strip())
    if not result:
        raise ValueError("empty comma-separated selection")
    return result


def parse_csv_ints(value: str) -> Tuple[int, ...]:
    return tuple(int(item) for item in parse_csv_strings(value))


def launcher_option(launcher: Mapping[str, object], flag: str) -> str:
    command = launcher.get("mapping")
    if not isinstance(command, list):
        raise ValueError("source launcher has no mapping command")
    values = [command[index + 1] for index, value in enumerate(command[:-1])
              if value == flag]
    if len(values) != 1:
        raise ValueError("source launcher must contain exactly one {}".format(flag))
    return str(values[0])


def resolve_text_checkpoint(vlm_name: str, checkpoint_root: Path) -> Path:
    supported = {"siglip-l-16-384": "google/siglip-large-patch16-384"}
    if vlm_name not in supported:
        raise ValueError("unsupported frozen source text model: {}".format(vlm_name))
    return (checkpoint_root / supported[vlm_name]).resolve()


def select_v25_records(
    report: Mapping[str, object],
    scenes: Iterable[str] = EXPECTED_SCENES,
    seeds: Iterable[int] = EXPECTED_SEEDS,
) -> List[dict]:
    requested = {(str(scene), int(seed)) for scene in scenes for seed in seeds}
    try:
        records = report["replica"]["indoor_online_v25"]
    except (KeyError, TypeError) as error:
        raise ValueError("report has no Replica indoor_online_v25 records") from error
    selected: Dict[Tuple[str, int], dict] = {}
    for record in records:
        key = (str(record.get("scene")), int(record.get("seed", -1)))
        if key not in requested:
            continue
        if key in selected:
            raise ValueError("duplicate v25 report record for {} seed {}".format(*key))
        if record.get("status") != "success":
            raise ValueError("v25 source is not successful for {} seed {}".format(*key))
        if record.get("method") != "indoor_online_v25":
            raise ValueError("unexpected v25 method for {} seed {}".format(*key))
        selected[key] = dict(record)
    missing = sorted(requested.difference(selected))
    if missing:
        raise ValueError("v25 report is missing requested records: {}".format(missing))
    return [selected[key] for key in sorted(selected)]


def source_paths(
    record: Mapping[str, object], source_runs_root: Path = Path("/runs"),
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
) -> Dict[str, Path]:
    scene_metrics = require_file(Path(record["source"]), "source scene metrics")
    source_root = scene_metrics.parent.resolve()
    source_runs_root = source_runs_root.resolve()
    if source_root != source_runs_root and source_runs_root not in source_root.parents:
        raise ValueError(
            "source run is not below {}: {}".format(source_runs_root, source_root)
        )
    reported_hash = str(record.get("source_sha256", ""))
    if not reported_hash or sha256(scene_metrics) != reported_hash:
        raise ValueError("source scene_metrics hash disagrees with v25 report")

    source_launcher = require_file(
        source_root / "launcher.resolved.json", "v25 launcher"
    )
    launcher = json.loads(source_launcher.read_text())
    vlm_name = launcher_option(launcher, "--vlm_name")
    text_checkpoint = resolve_text_checkpoint(vlm_name, checkpoint_root)
    postprocess_json = require_file(
        source_root / "postprocessed/postprocess.json", "v25 postprocess manifest"
    )
    postprocess = json.loads(postprocess_json.read_text())
    inputs = record["inputs"]
    paths = {
        "source_root": source_root,
        "scene_metrics": scene_metrics,
        "source_config": require_file(
            source_root / "config.resolved.yaml", "v25 resolved config"
        ),
        "source_launcher": source_launcher,
        "model": require_file(
            source_root / "serialized_map/lineage_instance_gmm.bin",
            "v25 lineage GMM model",
        ),
        "surface": require_file(Path(postprocess["surface"]), "v25 common surface"),
        "instance_semantics": require_file(
            Path(postprocess["instance_semantics"]), "v25 object semantics"
        ),
        "original_instance": require_file(
            Path(inputs["pred_instance"]), "v25 postprocessed instance prediction"
        ),
        "original_semantic": require_file(
            Path(inputs["pred_semantic"]), "v25 postprocessed semantic prediction"
        ),
        "gt_instance": require_file(Path(inputs["gt_instance"]), "GT instance mesh"),
        "gt_semantic": require_file(Path(inputs["gt_semantic"]), "GT semantic mesh"),
        "postprocess_json": postprocess_json,
    }
    for filename in TEXT_CHECKPOINT_FILES:
        paths["text_checkpoint_{}".format(filename)] = require_file(
            text_checkpoint / filename, "frozen SigLIP {}".format(filename)
        )
    for name, path in paths.items():
        if name == "source_root":
            continue
        if source_root in path.parents:
            continue
        if name in {"gt_instance", "gt_semantic"}:
            continue
        if name.startswith("text_checkpoint_") and text_checkpoint in path.parents:
            continue
        raise ValueError("unexpected source path outside selected run: {}".format(path))
    artifact = record.get("artifact_audit", {}).get("required_files", {})
    expected_model = artifact.get(
        "serialized_map/lineage_instance_gmm.bin", {}
    ).get("sha256")
    if not expected_model or sha256(paths["model"]) != expected_model:
        raise ValueError("lineage GMM model hash disagrees with v25 artifact audit")
    return paths


def command_display(command: Sequence[str], environment: Mapping[str, str]) -> str:
    prefix = " ".join(
        "{}={}".format(key, shlex.quote(value))
        for key, value in sorted(environment.items())
    )
    body = shlex.join([str(value) for value in command])
    return "{} {}".format(prefix, body).strip()


def build_commands(
    paths: Mapping[str, Path], output_root: Path, device: str, gpu: Optional[int],
) -> List[dict]:
    output_root = output_root.resolve()
    environment = {
        "PYTHONPATH": str(PROJECT_ROOT / "src"),
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "6",
        "OPENBLAS_NUM_THREADS": "6",
        "MKL_NUM_THREADS": "6",
        "NUMEXPR_NUM_THREADS": "6",
        "OVI_CHECKPOINT_ROOT": str(
            paths["text_checkpoint_config.json"].parents[2]
        ),
    }
    decode_device = "cpu"
    if device == "cuda":
        if gpu is None or int(gpu) < 0:
            raise ValueError("CUDA re-decode requires an explicit nonnegative --gpu")
        environment.update({
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(int(gpu)),
        })
        decode_device = "cuda:0"
    elif gpu is not None:
        raise ValueError("--gpu is valid only with --device cuda")

    python = sys.executable
    decoded = output_root / "decoded/instance_mesh_v26_max_occupancy.ply"
    postprocessed = output_root / "postprocessed"
    stages = [
        (
            "sanity_v25_sample",
            [python, str(Path(__file__).resolve()), "_sanity",
             "--model", str(paths["model"]), "--surface", str(paths["surface"]),
             "--output", str(output_root / "sanity_v25_sample.json")],
        ),
        (
            "decode_v26",
            [python, str(PROJECT_ROOT / "scripts/decode-lineage-gmm-surface.py"),
             "--model", str(paths["model"]), "--surface", str(paths["surface"]),
             "--output", str(decoded), "--score-mode", "max_occupancy_support",
             "--candidate-components", "2048", "--chunk-size", "2048",
             "--workers", "6", "--device", decode_device],
        ),
        (
            "postprocess_frozen_semantics",
            [python, str(Path(__file__).resolve()), "_postprocess",
             "--surface", str(decoded),
             "--instance-semantics", str(paths["instance_semantics"]),
             "--original-instance", str(paths["original_instance"]),
             "--original-semantic", str(paths["original_semantic"]),
             "--source-postprocess", str(paths["postprocess_json"]),
             "--source-launcher", str(paths["source_launcher"]),
             "--text-checkpoint-dir", str(
                 paths["text_checkpoint_config.json"].parent
             ),
             "--gt-instance", str(paths["gt_instance"]),
             "--output-dir", str(postprocessed)],
        ),
        (
            "evaluate",
            [python, str(PROJECT_ROOT / "scripts/evaluate-ovi-scene.py"),
             "--scene", output_root.parent.name,
             "--seed", output_root.name.split("seed-", 1)[-1],
             "--gt-instance", str(paths["gt_instance"]),
             "--gt-semantic", str(paths["gt_semantic"]),
             "--pred-instance", str(postprocessed / "instance_map_gt.ply"),
             "--pred-semantic", str(postprocessed / "semantic_map_gt.ply"),
             "--work-dir", str(output_root / "evaluation"),
             "--output", str(output_root / "scene_metrics.json"),
             "--task", "Replica"],
        ),
    ]
    return [
        {
            "stage": stage,
            "argv": argv,
            "environment": dict(environment),
            "display": command_display(argv, environment),
        }
        for stage, argv in stages
    ]


def prepare_one(
    record: Mapping[str, object], runs_root: Path, device: str, gpu: Optional[int],
    report_path: Path = DEFAULT_REPORT, source_runs_root: Path = Path("/runs"),
    checkpoint_root: Path = DEFAULT_CHECKPOINT_ROOT,
) -> dict:
    scene, seed = str(record["scene"]), int(record["seed"])
    paths = source_paths(
        record, source_runs_root=source_runs_root,
        checkpoint_root=checkpoint_root,
    )
    output_root = (runs_root / scene / "seed-{}".format(seed)).resolve()
    if paths["source_root"] == output_root or paths["source_root"] in output_root.parents:
        raise ValueError("output must be independent of the v25 source run")
    commands = build_commands(paths, output_root, device, gpu)
    source_manifest = {
        name: {
            "path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)
        }
        for name, path in sorted(paths.items()) if name != "source_root"
    }
    resolved = {
        "schema_version": 1,
        "condition": "frozen-v25-model v26 max-occupancy decoder ablation",
        "scene": scene,
        "seed": seed,
        "source_report": str(report_path.resolve()),
        "source_report_sha256": sha256(report_path.resolve()),
        "source_run": str(paths["source_root"]),
        "output_root": str(output_root),
        "source_score_mode": "occupancy_support",
        "score_mode": "max_occupancy_support",
        "candidate_components": 2048,
        "chunk_size": 2048,
        "device": device,
        "physical_gpu": gpu,
        "semantic_policy": (
            "recompute the complete object-to-class table from frozen v25 object "
            "features with its original SigLIP text policy, require exact agreement "
            "for every old visible object, and never use GT semantic labels"
        ),
        "vision_encoder_calls": 0,
        "distance_threshold_m": 0.05,
        "source_read_only": True,
    }
    plan = {
        "schema_version": 1,
        "resolved": resolved,
        "source_files": source_manifest,
        "commands": commands,
    }
    return plan


def materialize_plan(plan: Mapping[str, object]) -> None:
    output = Path(plan["resolved"]["output_root"])
    write_immutable_json(output / "config.resolved.json", plan["resolved"])
    write_immutable_json(output / "manifest/source_files.json", plan["source_files"])
    write_immutable_json(output / "commands.json", plan["commands"])
    report = Path(plan["resolved"]["source_report"])
    script_manifest = {
        "script": str(Path(__file__).resolve()),
        "script_sha256": sha256(Path(__file__).resolve()),
        "report": str(report.resolve()),
        "report_sha256": sha256(report.resolve()),
        "python": sys.version,
    }
    write_immutable_json(output / "manifest/runner.json", script_manifest)


def verify_source_files(plan: Mapping[str, object]) -> None:
    for name, recorded in plan["source_files"].items():
        path = require_file(Path(recorded["path"]), "source {}".format(name))
        if (
            path.stat().st_size != recorded["bytes"]
            or sha256(path) != recorded["sha256"]
        ):
            raise RuntimeError("source changed after preparation: {}".format(path))


def execute_plan(plan: Mapping[str, object]) -> None:
    output = Path(plan["resolved"]["output_root"])
    log_path = output / "command_log.jsonl"
    verify_source_files(plan)
    try:
        for item in plan["commands"]:
            started = time.time()
            environment = os.environ.copy()
            environment.update(item["environment"])
            result = subprocess.run(
                item["argv"], env=environment, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            stage_log = output / "logs/{}.log".format(item["stage"])
            stage_log.parent.mkdir(parents=True, exist_ok=True)
            stage_log.write_text(result.stdout)
            event = {
                "stage": item["stage"], "display": item["display"],
                "started_timestamp": started, "elapsed_s": time.time() - started,
                "returncode": result.returncode, "log": str(stage_log.resolve()),
            }
            with log_path.open("a") as destination:
                destination.write(json.dumps(event, sort_keys=True) + "\n")
            if result.returncode:
                raise subprocess.CalledProcessError(
                    result.returncode, item["argv"], output=result.stdout
                )
    finally:
        verify_source_files(plan)


def load_postprocess_module():
    path = PROJECT_ROOT / "scripts/postprocess-ovi-run.py"
    spec = importlib.util.spec_from_file_location("gmmapro_frozen_postprocess", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def frozen_instance_to_semantic(
    instance_labels: np.ndarray, semantic_labels: np.ndarray,
) -> Dict[int, int]:
    instances = np.asarray(instance_labels).reshape(-1)
    semantics = np.asarray(semantic_labels).reshape(-1)
    if len(instances) != len(semantics):
        raise ValueError("original instance and semantic predictions differ")
    mapping = {}
    for instance in sorted(int(value) for value in np.unique(instances) if int(value)):
        values = np.unique(semantics[instances == instance])
        if len(values) != 1:
            raise ValueError(
                "original v25 object {} has non-object-level semantic labels {}".format(
                    instance, values.tolist()
                )
            )
        mapping[instance] = int(values[0])
    return mapping


class CountingTextEmbedder:
    """Count text-only forwards without changing the upstream embedder."""

    def __init__(self, base):
        self.base = base
        self.forward_calls = 0
        self.encoded_strings = 0

    def get_text_embed(self, text_candidates):
        self.forward_calls += 1
        self.encoded_strings += len(text_candidates)
        return self.base.get_text_embed(text_candidates)

    def get_canonical_text_embed(self):
        self.forward_calls += 1
        self.encoded_strings += len(self.base.canonical_phrases)
        return self.base.get_canonical_text_embed()


def complete_frozen_semantic_mapping(
    original_visible_mapping: Mapping[int, int],
    instance_semantics: Mapping,
    source_postprocess: Mapping[str, object],
    source_launcher: Mapping[str, object],
    text_checkpoint_dir: Path,
    postprocess,
) -> Tuple[Dict[int, int], dict]:
    """Recreate the original full object table and gate it against old output."""
    if source_postprocess.get("semantic_decode") != "object SigLIP":
        raise ValueError("source semantic decode is not the plain object SigLIP path")
    if source_postprocess.get("sparse_semantic_map") is not None:
        raise ValueError("source used sparse local semantic overrides")
    aggregation = str(source_postprocess.get("semantic_aggregation_policy"))
    prompt_policy = str(source_postprocess.get("semantic_text_prompt_policy"))
    device_name = str(source_postprocess.get("postprocess_device"))
    for field, value in (
        ("semantic_aggregation_policy", aggregation),
        ("semantic_text_prompt_policy", prompt_policy),
        ("postprocess_device", device_name),
    ):
        if str(source_launcher.get(field)) != value:
            raise ValueError(
                "source launcher and postprocess disagree on {}".format(field)
            )
    if device_name not in {"cpu", "cuda"}:
        raise ValueError("unsupported source postprocess device: {}".format(device_name))
    vlm_name = launcher_option(source_launcher, "--vlm_name")
    recorded_root_value = source_launcher.get("environment", {}).get(
        "OVI_CHECKPOINT_ROOT", ""
    )
    if not str(recorded_root_value):
        raise ValueError("source launcher did not record OVI_CHECKPOINT_ROOT")
    recorded_checkpoint = resolve_text_checkpoint(
        vlm_name, Path(recorded_root_value)
    )
    expected_checkpoint = resolve_text_checkpoint(
        vlm_name, Path(os.environ.get("OVI_CHECKPOINT_ROOT", DEFAULT_CHECKPOINT_ROOT))
    )
    text_checkpoint_dir = text_checkpoint_dir.resolve()
    if (
        text_checkpoint_dir != expected_checkpoint
        or text_checkpoint_dir != recorded_checkpoint
    ):
        raise ValueError(
            "text checkpoint path disagrees with source VLM: {} not in ({}, {})".format(
                text_checkpoint_dir, expected_checkpoint, recorded_checkpoint
            )
        )
    checkpoint_files = {
        filename: {
            "path": str(require_file(text_checkpoint_dir / filename, filename)),
            "sha256": sha256(text_checkpoint_dir / filename),
            "bytes": (text_checkpoint_dir / filename).stat().st_size,
        }
        for filename in TEXT_CHECKPOINT_FILES
    }
    checkpoint_fingerprint = hashlib.sha256(json_bytes({
        name: record["sha256"] for name, record in checkpoint_files.items()
    })).hexdigest()

    import torch

    _, label_names, _, valid_ids = postprocess.init_label_colormap("Replica")
    base_embedder = postprocess.TextEmbedder(
        vlm_name, device=torch.device(device_name)
    )
    resolved_checkpoint = getattr(base_embedder, "resolved_checkpoint", None)
    if resolved_checkpoint is None or Path(resolved_checkpoint).resolve() != text_checkpoint_dir:
        raise RuntimeError("TextEmbedder did not load the frozen local checkpoint")
    counting_embedder = CountingTextEmbedder(base_embedder)
    complete_mapping, skipped = postprocess.classify_ovi_instances(
        instance_semantics, label_names, valid_ids,
        counting_embedder, torch.device(device_name),
        aggregation_policy=aggregation,
        text_prompt_policy=prompt_policy,
    )
    complete_mapping = {
        int(instance): int(semantic)
        for instance, semantic in complete_mapping.items()
    }
    disagreements = {
        int(instance): {
            "original": int(semantic),
            "recomputed": complete_mapping.get(int(instance)),
        }
        for instance, semantic in original_visible_mapping.items()
        if complete_mapping.get(int(instance)) != int(semantic)
    }
    if disagreements:
        raise RuntimeError(
            "recomputed SigLIP mapping disagrees with original visible objects: {}"
            .format(disagreements)
        )
    expected_instances = source_postprocess.get("semantic_instances")
    if expected_instances is not None and len(complete_mapping) != int(
        expected_instances
    ):
        raise RuntimeError(
            "recomputed semantic table size {} != source {}".format(
                len(complete_mapping), expected_instances
            )
        )
    provenance = {
        "vlm_name": vlm_name,
        "aggregation_policy": aggregation,
        "text_prompt_policy": prompt_policy,
        "text_device": device_name,
        "source_feature_sha256": None,
        "text_checkpoint_dir": str(text_checkpoint_dir),
        "text_checkpoint_fingerprint": checkpoint_fingerprint,
        "text_checkpoint": checkpoint_files,
        "original_visible_instances_verified": len(original_visible_mapping),
        "complete_mapping_instances": len(complete_mapping),
        "skipped_single_view_instances": sorted(int(value) for value in skipped),
        "vision_encoder_forward_calls": 0,
        "image_feature_extraction_calls": 0,
        "text_encoder_forward_calls": counting_embedder.forward_calls,
        "text_strings_encoded": counting_embedder.encoded_strings,
        "mapping_uses_gt_semantic": False,
    }
    return complete_mapping, provenance


def project_labels_fixed_nn(
    source_points: np.ndarray,
    target_points: np.ndarray,
    source_instance: np.ndarray,
    source_semantic: np.ndarray,
    distance_threshold_m: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply the legacy postprocess-ovi-run fixed 1-NN projection exactly."""
    source_points = np.asarray(source_points)
    target_points = np.asarray(target_points)
    source_instance = np.asarray(source_instance)
    source_semantic = np.asarray(source_semantic)
    if len(source_points) != len(source_instance) or len(source_points) != len(
        source_semantic
    ):
        raise ValueError("surface points and labels differ in length")
    distances, indices = cKDTree(source_points).query(
        target_points, k=1, workers=6
    )
    matched = distances < float(distance_threshold_m)
    instance_labels = np.zeros(len(distances), np.uint16)
    semantic_labels = np.zeros(len(distances), np.uint16)
    instance_labels[matched] = source_instance[indices[matched]]
    semantic_labels[matched] = source_semantic[indices[matched]]
    return instance_labels, semantic_labels, matched


def sanity_worker(argv: Sequence[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=4096)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from gmmapro.evaluation.gmm_compression import decode_model, load_model

    surface = PlyData.read(str(args.surface))
    vertices = surface["vertex"].data
    if "label" not in vertices.dtype.names:
        raise ValueError("v25 sanity surface has no explicit labels")
    count = min(max(1, int(args.sample_size)), len(vertices))
    indices = np.linspace(0, len(vertices) - 1, count, dtype=np.int64)
    points = np.column_stack(
        (vertices["x"][indices], vertices["y"][indices], vertices["z"][indices])
    )
    expected = np.asarray(vertices["label"][indices], np.uint32)
    decoded, diagnostics = decode_model(
        load_model(args.model), points, candidate_components=2048,
        chunk_size=2048, workers=6, device="cpu",
        score_mode="occupancy_support",
    )
    mismatches = int(np.count_nonzero(decoded != expected))
    result = {
        "schema_version": 1, "sample_policy": "uniform vertex indices",
        "sample_size": count, "mismatched_labels": mismatches,
        "label_agreement": float(np.mean(decoded == expected)),
        "model_sha256": sha256(args.model), "surface_sha256": sha256(args.surface),
        "diagnostics": diagnostics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(json_bytes(result))
    if mismatches:
        raise RuntimeError("saved v25 model does not reproduce its original mesh sample")


def postprocess_worker(argv: Sequence[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--surface", type=Path, required=True)
    parser.add_argument("--instance-semantics", type=Path, required=True)
    parser.add_argument("--original-instance", type=Path, required=True)
    parser.add_argument("--original-semantic", type=Path, required=True)
    parser.add_argument("--source-postprocess", type=Path, required=True)
    parser.add_argument("--source-launcher", type=Path, required=True)
    parser.add_argument("--text-checkpoint-dir", type=Path, required=True)
    parser.add_argument("--gt-instance", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    postprocess = load_postprocess_module()
    original_instance_ply = PlyData.read(str(args.original_instance))
    original_semantic_ply = PlyData.read(str(args.original_semantic))
    original_instance = np.asarray(original_instance_ply["vertex"]["label"])
    original_semantic = np.asarray(original_semantic_ply["vertex"]["label"])
    if not np.array_equal(
        postprocess.positions(original_instance_ply),
        postprocess.positions(original_semantic_ply),
    ):
        raise ValueError("original prediction pair has different vertex sequences")
    original_visible_mapping = frozen_instance_to_semantic(
        original_instance, original_semantic
    )

    surface = PlyData.read(str(args.surface))
    with args.instance_semantics.open("rb") as source:
        instance_semantics = pickle.load(source)
    source_labels, encoding = postprocess.decode_source_instance_labels(
        surface, instance_semantics
    )
    source_postprocess = json.loads(args.source_postprocess.read_text())
    source_launcher = json.loads(args.source_launcher.read_text())
    mapping, semantic_provenance = complete_frozen_semantic_mapping(
        original_visible_mapping, instance_semantics,
        source_postprocess, source_launcher,
        args.text_checkpoint_dir, postprocess,
    )
    semantic_provenance["source_feature_sha256"] = sha256(
        args.instance_semantics
    )
    recovered_mapping_instances = sorted(
        set(int(value) for value in np.unique(source_labels) if int(value))
        .difference(original_visible_mapping)
    )
    unavailable = sorted(set(recovered_mapping_instances).difference(mapping))
    if unavailable:
        raise RuntimeError(
            "decoded source objects absent from complete frozen mapping: {}".format(
                unavailable
            )
        )
    source_semantic = np.zeros(len(source_labels), np.uint16)
    for instance, semantic in mapping.items():
        source_semantic[source_labels == instance] = semantic

    gt = PlyData.read(str(args.gt_instance))
    instance_labels, semantic_labels, matched = project_labels_fixed_nn(
        postprocess.positions(surface), postprocess.positions(gt),
        source_labels, source_semantic,
    )
    missing = sorted(
        set(int(value) for value in np.unique(instance_labels) if int(value))
        .difference(mapping)
    )
    if missing:
        raise RuntimeError(
            "v26 exposes objects absent from complete frozen semantic mapping: {}".format(
                missing
            )
        )
    _, label_names, color_map, valid_ids = postprocess.init_label_colormap("Replica")
    instance_colors = np.full((len(instance_labels), 3), 200, np.uint8)
    for instance in np.unique(instance_labels):
        if instance:
            instance_colors[instance_labels == instance] = postprocess.instance_color(
                int(instance)
            )
    semantic_colors = np.full((len(semantic_labels), 3), 200, np.uint8)
    palette = {
        int(valid_ids[index]): np.asarray(color_map[name], np.uint8)
        for index, name in enumerate(label_names)
    }
    for semantic in np.unique(semantic_labels):
        if int(semantic) in palette:
            semantic_colors[semantic_labels == semantic] = palette[int(semantic)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    instance_output = args.output_dir / "instance_map_gt.ply"
    semantic_output = args.output_dir / "semantic_map_gt.ply"
    postprocess.write_gt_surface(
        instance_output, gt, instance_labels, instance_colors,
        "OVI fixed 1-NN instance projection at 0.050 m",
    )
    postprocess.write_gt_surface(
        semantic_output, gt, semantic_labels, semantic_colors,
        "Frozen v25 object semantics on fixed 1-NN projection",
    )
    write_immutable_json(
        args.output_dir / "frozen_instance_to_semantic.json",
        {str(key): value for key, value in sorted(mapping.items())},
    )
    result = {
        "schema_version": 1, "surface": str(args.surface.resolve()),
        "source_label_encoding": encoding,
        "instance_semantics": str(args.instance_semantics.resolve()),
        "instance_output": str(instance_output.resolve()),
        "semantic_output": str(semantic_output.resolve()),
        "semantic_decode": (
            "complete original-v25 object classification recomputed from frozen "
            "object features with visible-label equality gate"
        ),
        "mapping_uses_gt_semantic": False,
        "vision_encoder_forward_calls": 0,
        "image_feature_extraction_calls": 0,
        "text_encoder_forward_calls": semantic_provenance[
            "text_encoder_forward_calls"
        ],
        "mapping_instances": len(mapping), "missing_mapping_instances": missing,
        "recovered_mapping_instances": recovered_mapping_instances,
        "semantic_provenance": semantic_provenance,
        "matched_vertices": int(np.count_nonzero(matched)),
        "matched_fraction": float(np.mean(matched)),
        "distance_threshold_m": 0.05,
        "source_hashes": {
            "surface": sha256(args.surface),
            "instance_semantics": sha256(args.instance_semantics),
            "original_instance": sha256(args.original_instance),
            "original_semantic": sha256(args.original_semantic),
            "source_postprocess": sha256(args.source_postprocess),
            "source_launcher": sha256(args.source_launcher),
        },
    }
    write_immutable_json(args.output_dir / "postprocess.json", result)


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--scenes", default=",".join(EXPECTED_SCENES))
    parser.add_argument("--seeds", default=",".join(map(str, EXPECTED_SEEDS)))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--gpu", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    report_path = require_file(args.report, "v25 scene-wise report")
    report = json.loads(report_path.read_text())
    scenes = parse_csv_strings(args.scenes)
    seeds = parse_csv_ints(args.seeds)
    if not set(scenes).issubset(EXPECTED_SCENES) or not set(seeds).issubset(
        EXPECTED_SEEDS
    ):
        raise ValueError("v26 development re-decode is restricted to office0/room0 seeds 0/1/2")
    records = select_v25_records(report, scenes, seeds)
    plans = [
        prepare_one(
            record, args.runs_root, args.device, args.gpu,
            report_path=report_path,
        )
        for record in records
    ]
    summary = {
        "mode": "execute" if args.execute else (
            "prepare-only" if args.prepare_only else "dry-run"
        ),
        "report": str(report_path), "report_sha256": sha256(report_path),
        "plans": plans,
    }
    if not args.execute and not args.prepare_only:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    for plan in plans:
        materialize_plan(plan)
    if args.execute:
        for plan in plans:
            execute_plan(plan)
    print(json.dumps({
        "mode": summary["mode"],
        "prepared_runs": [plan["resolved"]["output_root"] for plan in plans],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "_sanity":
        sanity_worker(sys.argv[2:])
    elif len(sys.argv) > 1 and sys.argv[1] == "_postprocess":
        postprocess_worker(sys.argv[2:])
    else:
        main()
