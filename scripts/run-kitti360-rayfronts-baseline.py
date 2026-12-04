#!/usr/bin/env python3
"""Run pinned RayFronts semantic baselines on a KITTI-360 trajectory.

This is a dataset adapter, not a reimplementation of RayFronts.  Both the
encoder and ``SemanticVoxelMap`` are instantiated from the pinned external
repository.  KITTI-360 predictions are evaluated only through the official
KITTI-360 scripts used by the GMMap condition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CLASS_NAMES = (
    "road", "sidewalk", "building", "wall", "fence", "pole",
    "traffic light", "traffic sign", "vegetation", "terrain", "sky",
    "person", "rider", "car", "truck", "bus", "train", "motorcycle",
    "bicycle",
)
LABEL_IDS = np.asarray(
    (7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33),
    dtype=np.uint8,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=("rayfronts", "naclip_3d", "trident_3d"), required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/kitti360"))
    parser.add_argument("--rayfronts-root", type=Path, default=Path("/data/external/RayFronts"))
    parser.add_argument(
        "--kitti360-scripts-root",
        type=Path,
        default=Path("/data/external/kitti360Scripts"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=1100)
    parser.add_argument("--step", type=int, default=11)
    parser.add_argument("--max-depth-m", type=float, default=80.0)
    parser.add_argument("--voxel-m", type=float, default=1.0)
    parser.add_argument("--voxel-accum-period", type=int, default=4)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--instance-radius-m", type=float, default=1.5)
    parser.add_argument("--instance-min-points", type=int, default=5)
    parser.add_argument(
        "--skip-instance-diagnostic", action="store_true",
        help="Skip non-native connected-component IDs/evaluation; semantic map and evaluation are unchanged",
    )
    parser.add_argument("--eval-k", type=int, default=5)
    parser.add_argument("--eval-max-distance-m", type=float, default=2.0)
    parser.add_argument(
        "--naclip-checkpoint",
        type=Path,
        default=Path("/checkpoints/RayFronts/NACLIP/ViT-L-14-336px.pt"),
    )
    return parser.parse_args()


def revision(path: Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")


def run_json(command: list[str]) -> dict:
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    return json.loads(completed.stdout)


def optional_instance_ids(xyz, labels, args, cluster):
    """Zero IDs explicitly mean unavailable, never failed native predictions."""
    if args.skip_instance_diagnostic:
        return np.zeros(len(xyz), dtype=np.int64)
    return cluster(xyz, labels, radius_m=args.instance_radius_m,
                   min_points=args.instance_min_points)


def optional_instance_evaluation(args, windows, xyz, labels, instance_ids,
                                 instance_root, project, write_gt, evaluate):
    if args.skip_instance_diagnostic:
        return None, None
    projection = project(
        windows, xyz, instance_ids, labels, instance_root, k=args.eval_k,
        max_distance_m=args.eval_max_distance_m,
    )
    ground_truth = write_gt(windows, instance_root / "ground_truth_windows.txt")
    result = evaluate([
        sys.executable, str(ROOT / "scripts/run-kitti360-official-instance-eval.py"),
        "--dataset-root", str(args.dataset_root), "--predictions-root", str(instance_root),
        "--ground-truth-list", str(ground_truth), "--export-dir", str(instance_root / "eval"), "--quiet",
    ])
    return projection, result


def main() -> None:
    args = parse_args()
    integration_commit_at_start = revision(ROOT)
    runner_sha256_at_start = sha256(Path(__file__))
    if min(args.max_depth_m, args.voxel_m, args.instance_radius_m) <= 0:
        raise ValueError("depth, voxel and instance radius must be positive")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TORCH_HOME", "/root/.cache/torch" if args.encoder == 'trident_3d' else "/checkpoints/torch-hub")
    np.random.seed(args.seed)

    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(args.rayfronts_root.resolve()))
    sys.path.insert(0, str((args.rayfronts_root / "scripts").resolve()))
    sys.path.insert(0, str(args.kitti360_scripts_root.resolve()))
    # The benchmark has no visualization dependency.
    import types
    sys.modules["rerun"] = types.ModuleType("rerun")

    import torch
    from rayfronts.image_encoders.naclip.naclip import NACLIPEncoder
    from rayfronts.image_encoders.naradio import NARadioEncoder
    from rayfronts.mapping.semantic_voxel_map import SemanticVoxelMap
    import eval_utils

    from gmmapro.evaluation.kitti360 import (
        cluster_surface_instances,
        discover_windows,
        read_window_points,
        write_ground_truth_list,
        write_instance_predictions,
        write_semantic_predictions,
    )
    from gmmapro.outdoor import Kitti360Dataset, Kitti360DatasetConfig

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dataset = Kitti360Dataset(
        Kitti360DatasetConfig(
            root=args.dataset_root,
            sequence=args.sequence,
            camera=0,
            start=args.start,
            end=args.end,
            step=args.step,
            max_depth_m=args.max_depth_m,
        )
    )
    height, width = dataset.image_size
    extra_checkpoints = []
    if args.encoder == "rayfronts":
        resolution = tuple(int((value + 15) // 16 * 16) for value in (height, width))
        encoder = NARadioEncoder(
            model_version="radio_v2.5-l",
            lang_model="siglip",
            input_resolution=resolution,
            return_radio_features=True,
            compile=False,
            amp=True,
            device="cuda",
        )
        checkpoint = Path("/checkpoints/torch-hub/hub/checkpoints/radio-v2.5-l_half.pth.tar")
    elif args.encoder == "trident_3d":
        from rayfronts.image_encoders.trident.trident import TridentEncoder
        upstream_hub_load = torch.hub.load
        def cached_dino_hub(repo_or_dir, model, *positional, **kwargs):
            if repo_or_dir == 'facebookresearch/dino:main' and model == 'dino_vitb16':
                return upstream_hub_load('/root/.cache/torch/hub/facebookresearch_dino_main', model,
                                         *positional, source='local', **kwargs)
            return upstream_hub_load(repo_or_dir, model, *positional, **kwargs)
        torch.hub.load = cached_dino_hub
        extra_checkpoints = [Path('/root/.cache/clip/ViT-L-14.pt'),
            Path('/root/.cache/torch/hub/checkpoints/dino_vitbase16_pretrain.pth')]
        checkpoint = Path('/checkpoints/RayFronts/SAM/sam_vit_l_0b3195.pth')
        if not all(x.is_file() for x in extra_checkpoints + [checkpoint]):
            raise FileNotFoundError('required frozen Trident checkpoint absent')
        resolution = (512, 512)
        try:
            encoder = TridentEncoder(device='cuda', clip_type='openai', model_type='ViT-L/14',
                vfm_model='dino', sam_model_type='vit_l', sam_ckpt=str(checkpoint))
        finally:
            torch.hub.load = upstream_hub_load
    else:
        if not args.naclip_checkpoint.is_file():
            raise FileNotFoundError(args.naclip_checkpoint)
        resolution = (224, 224)
        encoder = NACLIPEncoder(
            model_version=str(args.naclip_checkpoint),
            gauss_std=7.0,
            device="cuda",
        )
        checkpoint = args.naclip_checkpoint

    with torch.inference_mode():
        text = encoder.encode_labels(list(CLASS_NAMES)).detach()
    intrinsics = torch.as_tensor(dataset.intrinsics, dtype=torch.float32, device="cuda")
    mapper = SemanticVoxelMap(
        intrinsics_3x3=intrinsics,
        device="cuda",
        visualizer=None,
        encoder=encoder,
        interp_mode="bilinear",
        max_pts_per_frame=-1,
        vox_size=args.voxel_m,
        vox_accum_period=args.voxel_accum_period,
        windowing=False,
    )

    args.output.mkdir(parents=True, exist_ok=True)
    timings: list[float] = []
    frame_records: list[dict] = []
    selected: list[int] = []
    for frame in dataset:
        selected.append(int(frame.frame_id))
        rgb = torch.from_numpy(np.asarray(frame.rgb)).to("cuda", torch.float32)
        rgb = rgb.permute(2, 0, 1).unsqueeze(0) / 255.0
        if tuple(rgb.shape[-2:]) != resolution:
            rgb = torch.nn.functional.interpolate(
                rgb, size=resolution, mode="bilinear", align_corners=False,
            )
        depth_np = np.asarray(frame.depth_m, np.float32)
        depth_np = np.where(np.isfinite(depth_np) & (depth_np > 0), depth_np, np.inf)
        depth = torch.from_numpy(depth_np).to("cuda").unsqueeze(0).unsqueeze(0)
        pose = torch.from_numpy(np.asarray(frame.world_from_camera, np.float32)).to("cuda").unsqueeze(0)
        started = time.perf_counter()
        with torch.inference_mode():
            mapper.process_posed_rgbd(rgb, depth, pose)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        timings.append(elapsed)
        frame_records.append({
            "frame_id": int(frame.frame_id),
            "valid_depth_pixels": int(np.count_nonzero(np.isfinite(depth_np))),
            "latency_s": elapsed,
        })
    with torch.inference_mode():
        mapper.accum_semantic_voxels()
        xyz_tensor = mapper.global_vox_xyz
        features = mapper.global_vox_feat
        language_features = encoder.align_spatial_features_with_language(
            features.unsqueeze(-1).unsqueeze(-1)
        ).squeeze(-1).squeeze(-1)
        class_indices = eval_utils.compute_semseg_preds(
            language_features, text, 0.5, 0.1, 100_000
        )
    xyz = xyz_tensor.detach().cpu().numpy().astype(np.float32)
    indices = class_indices.detach().cpu().numpy().astype(np.int64)
    labels = np.zeros(len(indices), np.uint8)
    valid = indices > 0
    labels[valid] = LABEL_IDS[indices[valid] - 1]
    confidence = mapper.global_vox_conf.detach().cpu().numpy().reshape(-1).astype(np.float32)
    instance_ids = optional_instance_ids(xyz, labels, args, cluster_surface_instances)
    raw = args.output / "raw_predictions.npz"
    np.savez_compressed(raw, xyz=xyz, labels=labels, confidence=confidence, instance_ids=instance_ids)
    map_path = args.output / "official_map.pt"
    mapper.save(map_path)

    windows = [
        window for window in discover_windows(args.dataset_root, args.sequence, "train")
        if window.kind == "static"
        and window.end_frame >= min(selected)
        and window.start_frame <= max(selected)
        and len(read_window_points(window.path)["xyz"]) > 0
    ]
    prediction_root = args.output / "official_predictions"
    semantic_root = prediction_root / "semantic"
    instance_root = prediction_root / "instance"
    semantic_projection = write_semantic_predictions(
        windows, xyz, labels, semantic_root, k=args.eval_k,
        max_distance_m=args.eval_max_distance_m,
    )
    semantic_gt = write_ground_truth_list(windows, semantic_root / "ground_truth_windows.txt")
    semantic_eval = run_json([
        sys.executable, str(ROOT / "scripts/run-kitti360-official-semantic-eval.py"),
        "--dataset-root", str(args.dataset_root), "--predictions-root", str(semantic_root),
        "--ground-truth-list", str(semantic_gt), "--export-dir", str(semantic_root / "eval"), "--quiet",
    ])
    instance_projection, instance_eval = optional_instance_evaluation(
        args, windows, xyz, labels, instance_ids, instance_root,
        write_instance_predictions, write_ground_truth_list, run_json,
    )
    metrics = {
        "schema_version": 1,
        "condition": f"{args.encoder} official-code KITTI-360 dataset adaptation",
        "disclosure": "RayFronts publishes no official KITTI-360 loader or native persistent instance IDs; optional connected-component IDs are secondary diagnostics only.",
        "native_instance_metrics_available": False,
        "instance_diagnostic": "skipped; zero IDs denote unavailable" if args.skip_instance_diagnostic else "geometry-only connected components; not native instance IDs",
        "encoder": args.encoder,
        "frames": len(selected),
        "selected_frames": selected,
        "latency_s": {
            "mean": float(np.mean(timings)), "p50": percentile(timings, 50),
            "p95": percentile(timings, 95),
        },
        "surface_voxels": int(len(xyz)),
        "predicted_instances": None if args.skip_instance_diagnostic else int(len(np.unique(instance_ids[instance_ids > 0]))),
        "peak_rss_kib": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "semantic_projection": semantic_projection,
        "instance_projection": instance_projection,
        "semantic_eval": semantic_eval,
        "instance_eval": instance_eval,
        "artifacts": {
            "raw_prediction": {"path": str(raw), "bytes": raw.stat().st_size, "sha256": sha256(raw)},
            "official_map": {"path": str(map_path), "bytes": map_path.stat().st_size, "sha256": sha256(map_path)},
        },
    }
    (args.output / "scene_metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True), encoding="utf-8"
    )
    resolved_arguments = dict(vars(args))
    resolved_arguments.update({
        "dataset_root": str(args.dataset_root),
        "rayfronts_root": str(args.rayfronts_root),
        "kitti360_scripts_root": str(args.kitti360_scripts_root),
        "output": str(args.output),
        "naclip_checkpoint": str(args.naclip_checkpoint),
    })
    manifest = {
        "schema_version": 1,
        "integration_commit": integration_commit_at_start,
        "runner_sha256_at_start": runner_sha256_at_start,
        "integration_commit_at_completion": revision(ROOT),
        "rayfronts_commit": revision(args.rayfronts_root),
        "checkpoint": {"path": str(checkpoint), "bytes": checkpoint.stat().st_size, "sha256": sha256(checkpoint)},
        "extra_checkpoints": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in extra_checkpoints],
        "arguments": resolved_arguments,
        "class_names": CLASS_NAMES,
        "label_ids": LABEL_IDS.tolist(),
        "rgb_encoder_resolution": resolution,
        "map_math": "pinned RayFronts SemanticVoxelMap, 1 m, all valid LiDAR-projected depth points, accumulation period 4",
        "evaluation": "pinned KITTI-360 official semantic script; static windows only; instance CC diagnostic " + ("skipped" if args.skip_instance_diagnostic else "enabled (secondary)"),
        "frame_records": frame_records,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
