#!/usr/bin/env python3
"""Classify cached SAM2 regions with OVO's learned SigLIP fusion model.

The 1152-D image descriptors are transient. Only one low-dimensional class
score vector per class-agnostic mask is serialized.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from gmmapro.outdoor.mask_refinement import unpack_binary_masks


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semantic-cache", type=Path, required=True)
    parser.add_argument("--mask-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--dataset-root", type=Path, default=Path("/data/datasets/tartanground")
    )
    parser.add_argument("--scene", default="Downtown")
    parser.add_argument("--sequence", default="P0000")
    parser.add_argument(
        "--ovo-root", type=Path, default=Path("/data/external/OVO")
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=Path("/checkpoints/OVO/weights_predictor/base"),
    )
    parser.add_argument("--physical-gpu", type=int, required=True)
    parser.add_argument(
        "--prompt-template-set",
        choices=("bare", "outdoor", "rayfronts_openai"),
        default="bare",
    )
    parser.add_argument(
        "--rayfronts-root",
        type=Path,
        default=Path("/data/external/RayFronts"),
    )
    parser.add_argument("--class-aliases-json", type=Path)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def revision(path: Path) -> str:
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def prompts_for_class(name: str, template_set: str, rayfronts_root: Path):
    if template_set == "bare":
        return [name]
    if template_set == "outdoor":
        return [
            f"a photo of a {name}.",
            f"a photo of the {name}.",
            f"a {name} in a street scene.",
            f"a {name} outdoors.",
        ]
    path = rayfronts_root / "rayfronts/image_encoders/prompt_templates.py"
    spec = importlib.util.spec_from_file_location(
        "pinned_rayfronts_prompt_templates", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return [template(name) for template in module.openai_imagenet_template]


def main() -> None:
    args = parse_args()
    semantic_manifest = json.loads(
        (args.semantic_cache / "manifest.json").read_text(encoding="utf-8")
    )
    mask_manifest = json.loads(
        (args.mask_cache / "manifest.json").read_text(encoding="utf-8")
    )
    frames = semantic_manifest["selected_frames"]
    if frames != mask_manifest["selected_frames"]:
        raise ValueError("semantic and SAM2 mask cache frames differ")
    class_names = semantic_manifest["class_names"]
    if not class_names or class_names[0] != "":
        raise ValueError("class index zero must be ignore")
    aliases = {}
    alias_metadata = None
    if args.class_aliases_json is not None:
        alias_payload = json.loads(
            args.class_aliases_json.read_text(encoding="utf-8")
        )
        aliases = alias_payload.get("aliases", alias_payload)
        unknown = sorted(set(aliases) - set(class_names[1:]))
        if unknown:
            raise ValueError(f"aliases contain unknown classes: {unknown}")
        alias_metadata = {
            "path": str(args.class_aliases_json),
            "bytes": args.class_aliases_json.stat().st_size,
            "sha256": sha256(args.class_aliases_json),
        }
    sys.path.insert(0, str(args.ovo_root))
    import torch
    from ovo.entities.clip_generator import CLIPGenerator

    if not torch.cuda.is_available():
        raise RuntimeError("OVO region scores require explicit CUDA visibility")
    generator = CLIPGenerator(
        {
            "embed_type": "learned",
            "weights_predictor_path": str(args.weights),
            "model_card": "SigLIP-384",
            "use_half": True,
            "mask_res": 384,
        },
        "cuda",
    )
    text = torch.zeros(
        (len(class_names) - 1, generator.clip_dim),
        dtype=torch.float32,
        device="cuda",
    )
    prompt_sets = []
    with torch.inference_mode():
        for index, name in enumerate(class_names[1:]):
            names = aliases.get(name, [name])
            if not names or any(not isinstance(alias, str) for alias in names):
                raise ValueError(f"invalid aliases for {name}")
            prompts = [
                prompt
                for alias in names
                for prompt in prompts_for_class(
                    alias, args.prompt_template_set, args.rayfronts_root
                )
            ]
            prompt_sets.append(prompts)
            embedding = generator.get_txt_embedding(prompts).mean(0).float()
            text[index] = torch.nn.functional.normalize(
                embedding, p=2, dim=-1
            )
    args.output.mkdir(parents=True, exist_ok=True)
    timings = []
    failures = []
    for frame_id in frames:
        image_path = (
            args.dataset_root
            / args.scene
            / "Data_omni"
            / args.sequence
            / "image_lcam_front"
            / f"{frame_id:06d}_lcam_front.png"
        )
        try:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (640, 480), interpolation=cv2.INTER_LINEAR)
            with np.load(args.mask_cache / f"{frame_id:06d}.npz") as archive:
                masks = unpack_binary_masks(
                    archive["packed_masks"], archive["mask_shape"]
                )
                predicted_iou = np.asarray(archive["predicted_iou"], np.float32)
                stability = np.asarray(archive["stability"], np.float32)
            image_tensor = (
                torch.from_numpy(image).permute(2, 0, 1).to("cuda").float()
            )
            mask_tensor = torch.from_numpy(masks).to("cuda")
            started = time.perf_counter()
            with torch.inference_mode():
                descriptors = generator.extract_clip(image_tensor, mask_tensor)
                scores = generator.get_similarity(
                    text, descriptors, *generator.similarity_args
                )
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
            scores_np = scores.float().cpu().numpy()
            winner_index = np.argmax(scores_np, axis=1)
            np.savez_compressed(
                args.output / f"{frame_id:06d}.npz",
                class_scores=scores_np.astype(np.float16),
                winner_class_ids=(winner_index + 1).astype(np.uint16),
                winner_scores=scores_np[
                    np.arange(len(scores_np)), winner_index
                ].astype(np.float16),
                mask_predicted_iou=predicted_iou,
                mask_stability=stability,
            )
            del descriptors, scores, image_tensor, mask_tensor
        except Exception as error:
            failures.append(
                {"frame_id": frame_id, "error": f"{type(error).__name__}: {error}"}
            )
            raise
    model_path = args.weights / "model.pt"
    hparams_path = args.weights / "hparams.yaml"
    manifest = {
        "schema_version": 1,
        "provider": "OVO learned mask/global/bbox SigLIP fusion",
        "scene": args.scene,
        "sequence": args.sequence,
        "selected_frames": frames,
        "class_names": class_names,
        "semantic_evidence_top_k": 1,
        "region_score_shape": ["class_agnostic_masks", len(class_names) - 1],
        "physical_gpu": args.physical_gpu,
        "visible_cuda_device": torch.cuda.get_device_name(0),
        "ovo_commit": revision(args.ovo_root),
        "prompting": {
            "template_set": args.prompt_template_set,
            "templates_per_class": len(prompt_sets[0]) if prompt_sets else 0,
            "expanded_prompts_sha256": hashlib.sha256(
                json.dumps(prompt_sets, sort_keys=True).encode("utf-8")
            ).hexdigest(),
            "rayfronts_commit": (
                revision(args.rayfronts_root)
                if args.prompt_template_set == "rayfronts_openai"
                else None
            ),
            "class_aliases": alias_metadata,
        },
        "sam2_mask_manifest_sha256": sha256(args.mask_cache / "manifest.json"),
        "weights": {
            "model": {
                "path": str(model_path),
                "bytes": model_path.stat().st_size,
                "sha256": sha256(model_path),
            },
            "hparams": {
                "path": str(hparams_path),
                "bytes": hparams_path.stat().st_size,
                "sha256": sha256(hparams_path),
            },
            "siglip_model": "timm/ViT-SO400M-14-SigLIP-384",
        },
        "timing_s": {
            "mean": float(np.mean(timings)),
            "p50": float(np.percentile(timings, 50)),
            "p95": float(np.percentile(timings, 95)),
        },
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated()),
        "dense_1152d_descriptors_persisted": False,
        "failures": failures,
    }
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
