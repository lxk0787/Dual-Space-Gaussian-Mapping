#!/usr/bin/env python3
"""Adapt the unmodified official RayFronts mapper to SemanticKITTI sensors.

Only the dataset adapter and artifact exporter live in this repository. The
encoder, high-dimensional feature fusion and voxel implementation are imported
from the pinned upstream RayFronts checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import types

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CLASSES = (
    "car", "bicycle", "motorcycle", "truck", "other vehicle", "person",
    "bicyclist", "motorcyclist", "road", "parking", "sidewalk", "other ground",
    "building", "fence", "vegetation", "trunk", "terrain", "pole", "traffic sign",
)
RAW_IDS = np.asarray((10, 11, 15, 18, 20, 30, 31, 32, 40, 44, 48, 49, 50, 51, 70, 71, 72, 80, 81), np.uint16)


def positive_finite_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a finite positive number") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return parsed


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("/data/datasets/semantic_kitti"))
    parser.add_argument("--rayfronts-root", type=Path, default=Path("/data/external/RayFronts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sequence", type=int, default=8)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--depth-source", choices=("lidar", "cache"), default="lidar")
    parser.add_argument("--depth-cache", type=Path)
    parser.add_argument(
        "--max-depth-m", type=positive_finite_float, default=10.0,
        help="maximum camera-z depth used to lift LiDAR evidence (default: 10)",
    )
    parser.add_argument("--voxel-m", type=float, default=0.5)
    parser.add_argument("--max-points-per-frame", type=int, default=-1)
    parser.add_argument("--encoder", choices=("rayfronts", "naclip_3d"), default="rayfronts",
                        help="pinned upstream image encoder; map implementation remains SemanticVoxelMap")
    parser.add_argument("--model", default="radio_v2.5-l")
    parser.add_argument("--naclip-checkpoint", type=Path,
                        default=Path("/checkpoints/RayFronts/NACLIP/ViT-L-14-336px.pt"))
    parser.add_argument("--naclip-gauss-std", type=float, default=7.0)
    parser.add_argument(
        "--query-chunk-size", type=int, default=65536,
        help="memory-bounded exact text query over official RayFronts voxel features",
    )
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--skip-official-scripts", action="store_true")
    return parser.parse_args(argv)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_resolved_args(args) -> dict:
    return {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in sorted(vars(args).items())
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    if args.voxel_m <= 0:
        raise ValueError("voxel size must be positive")
    if args.query_chunk_size <= 0:
        raise ValueError("query chunk size must be positive")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("TORCH_HOME", "/checkpoints/torch-hub")
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(args.rayfronts_root))
    # The official package imports its optional viewer eagerly. It is not used
    # in this headless benchmark and the installed viewer targets newer Python.
    sys.modules["rerun"] = types.ModuleType("rerun")
    import torch
    from gmmapro.outdoor import SemanticKittiDataset, SemanticKittiDatasetConfig
    from rayfronts.image_encoders.naradio import NARadioEncoder
    from rayfronts.image_encoders.naclip.naclip import NACLIPEncoder
    from rayfronts.mapping.semantic_voxel_map import SemanticVoxelMap

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dataset = SemanticKittiDataset(SemanticKittiDatasetConfig(
        root=args.dataset_root, sequence=args.sequence, start=args.start, end=args.end,
        step=args.step, max_depth_m=args.max_depth_m, depth_source=args.depth_source,
        depth_cache=args.depth_cache,
    ))
    selected_frames = [int(frame_id) for frame_id in dataset.selected_indices()]
    source_sha256 = {
        "script": sha256_file(Path(__file__).resolve()),
        "evaluator": sha256_file(ROOT / "scripts" / "evaluate-semantickitti-surface.py"),
        "dataset": sha256_file(ROOT / "src" / "gmmapro" / "outdoor" / "semantic_kitti.py"),
    }
    upstream_commit = subprocess.check_output(
        ["git", "-C", str(args.rayfronts_root), "rev-parse", "HEAD"], text=True,
    ).strip()
    if args.encoder == "rayfronts":
        encoder_size = tuple(((int(value) + 15) // 16) * 16 for value in dataset.image_size)
        encoder = NARadioEncoder(
            model_version=args.model, lang_model="siglip", input_resolution=encoder_size,
            return_radio_features=True, compile=False, amp=True, device="cuda",
        )
        checkpoint = Path("/checkpoints/torch-hub/hub/checkpoints/radio-v2.5-l_half.pth.tar")
    else:
        if not args.naclip_checkpoint.is_file():
            raise FileNotFoundError(args.naclip_checkpoint)
        encoder_size = (224, 224)
        encoder = NACLIPEncoder(model_version=str(args.naclip_checkpoint),
                                gauss_std=args.naclip_gauss_std, device="cuda")
        checkpoint = args.naclip_checkpoint
    if checkpoint.is_file():
        source_sha256["encoder_checkpoint"] = sha256_file(checkpoint)
    resolved_config = {
        "condition": f"pinned official RayFronts SemanticVoxelMap with {args.encoder}; dataset adapter only",
        "upstream_commit": upstream_commit,
        "resolved_args": json_resolved_args(args),
        "selected_frames": selected_frames,
        "max_depth_m": args.max_depth_m,
        "gpu": args.gpu,
        "seed": args.seed,
        "source_sha256": source_sha256,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "resolved_config.json", resolved_config)
    mapper = SemanticVoxelMap(
        torch.as_tensor(dataset.intrinsics, dtype=torch.float32, device="cuda"),
        device="cuda", visualizer=None, encoder=encoder, feat_compressor=None,
        interp_mode="bilinear", max_pts_per_frame=args.max_points_per_frame,
        vox_size=args.voxel_m, vox_accum_period=1, windowing=False,
    )
    frame_timings = []
    started_all = time.perf_counter()
    with torch.inference_mode():
        for frame in dataset:
            rgb = cv2.resize(frame.rgb, (encoder_size[1], encoder_size[0]), interpolation=cv2.INTER_LINEAR)
            rgb = torch.from_numpy(rgb).to("cuda", torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            depth = torch.from_numpy(frame.depth_m).to("cuda", torch.float32).unsqueeze(0).unsqueeze(0)
            pose = torch.from_numpy(frame.world_from_camera).to("cuda", torch.float32).unsqueeze(0)
            started = time.perf_counter()
            mapper.process_posed_rgbd(rgb, depth, pose)
            torch.cuda.synchronize()
            frame_timings.append(time.perf_counter() - started)
        mapper.accum_semantic_voxels()
        # Official RayFronts aligns every high-dimensional voxel feature in one
        # allocation. Long SemanticKITTI sequences can require >23 GiB just for
        # that temporary. Chunking the independent voxel dimension preserves
        # the exact align -> cosine -> class-softmax calculation.
        text = encoder.encode_labels(list(CLASSES))
        text = text / text.norm(dim=-1, keepdim=True)
        label_chunks, confidence_chunks = [], []
        for start in range(0, len(mapper.global_vox_xyz), args.query_chunk_size):
            stop = min(start + args.query_chunk_size, len(mapper.global_vox_xyz))
            feature = mapper.global_vox_feat[start:stop]
            feature = encoder.align_spatial_features_with_language(
                feature.unsqueeze(-1).unsqueeze(-1)
            ).squeeze(-1).squeeze(-1)
            feature = feature / feature.norm(dim=-1, keepdim=True)
            probability = torch.softmax(100.0 * (feature @ text.T), dim=-1)
            confidence, class_index = probability.max(dim=-1)
            label_chunks.append(class_index.detach().cpu())
            confidence_chunks.append(confidence.detach().cpu())
        class_index = torch.cat(label_chunks).numpy()
        confidence = torch.cat(confidence_chunks).numpy().astype(np.float32)
        xyz = mapper.global_vox_xyz.detach().cpu().numpy().astype(np.float32)
        labels = RAW_IDS[class_index]
    surface = args.output / "rayfronts_surface.npz"
    np.savez_compressed(surface, xyz=xyz, labels=labels, confidence=confidence)
    mapper.save(args.output / "rayfronts_map.pt")
    payload = {
        "condition": f"pinned official RayFronts SemanticVoxelMap with {args.encoder}; dataset adapter only",
        "encoder": args.encoder,
        "encoder_checkpoint": str(checkpoint.resolve()) if checkpoint.is_file() else None,
        "upstream_commit": upstream_commit,
        "sequence": args.sequence,
        "frames": len(dataset),
        "selected_frames": selected_frames,
        "depth_source": args.depth_source,
        "max_depth_m": args.max_depth_m,
        "voxel_m": args.voxel_m,
        "query_chunk_size": args.query_chunk_size,
        "gpu": args.gpu,
        "seed": args.seed,
        "resolved_args": json_resolved_args(args),
        "source_sha256": source_sha256,
        "query_semantics": "exact official align/cosine/class-softmax chunked only over independent voxels",
        "surface_points": len(xyz),
        "wall_s": time.perf_counter() - started_all,
        "mapping_s_mean": float(np.mean(frame_timings)),
        "mapping_s_p95": float(np.percentile(frame_timings, 95)),
        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "serialized_bytes": (args.output / "rayfronts_map.pt").stat().st_size,
    }
    write_json(args.output / "manifest.json", payload)
    if args.evaluate:
        command = [
            sys.executable, str(ROOT / "scripts" / "evaluate-semantickitti-surface.py"),
            "--surface", str(surface), "--dataset-root", str(args.dataset_root),
            "--sequence", str(args.sequence), "--output", str(args.output / "evaluation"),
            "--derive-instances",
        ]
        if args.start:
            command.extend(("--start", str(args.start)))
        if args.end is not None:
            command.extend(("--end", str(args.end)))
        if args.step != 1:
            command.extend(("--step", str(args.step)))
        if args.skip_official_scripts:
            command.append("--skip-official-scripts")
        subprocess.run(command, check=True)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
