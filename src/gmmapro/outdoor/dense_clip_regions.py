"""Temporary dense OpenCLIP descriptors pooled over proposal masks.

This is a local port of the *reduced* final-attention idea in NACLIP, adapted
to the already pinned OpenCLIP visual tower.  It is not an official NACLIP
implementation: in particular, all preceding blocks, activations, weights,
and the text tower remain those of the configured OpenCLIP checkpoint.

Reference lineage (accessed 2026-09-12):
  NACLIP ``clip/model.py`` at commit
  7f2bb0ab8389e270bae1c4750ffcfe161a73e42c, MIT license,
  https://github.com/sinahmr/NACLIP

Dense tensors live only for one ``encode_regions`` call.  This module never
stores descriptors on Gaussian components and never labels free space.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Mapping, Sequence, Tuple

import numpy as np


ALGORITHM_VERSION = "openclip_dense_mask_naclip_reduced_kk_gaussian_v1"
MASK_POOL_VERSION = "exact_area_patch_average_then_spherical_mean_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cached_openclip_checkpoint_record(
    open_clip_module,
    model_name: str,
    pretrained: str,
    cache_dir: Path,
) -> dict:
    """Resolve and hash the checkpoint already present in the local cache.

    This helper deliberately uses Hugging Face's cache-only lookup.  A new
    descriptor bank must never silently acquire different weights or claim a
    checkpoint digest inferred merely from a model/tag string.
    """

    explicit = Path(str(pretrained))
    if explicit.is_file():
        checkpoint = explicit.resolve()
        return {
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": _sha256(checkpoint),
            "checkpoint_size_bytes": checkpoint.stat().st_size,
            "checkpoint_revision": None,
        }

    config = open_clip_module.get_pretrained_cfg(str(model_name), str(pretrained))
    if not isinstance(config, Mapping) or not config.get("hf_hub"):
        raise ValueError(
            "dense descriptor provenance requires a local file or cached "
            "Hugging Face OpenCLIP checkpoint"
        )
    from huggingface_hub import try_to_load_from_cache

    model_id, configured_filename = os.path.split(str(config["hf_hub"]).rstrip("/"))
    if not configured_filename or "." not in configured_filename:
        # A trailing slash denotes the default OpenCLIP weight filename.  The
        # current loader prefers safetensors when both formats are available.
        model_id = str(config["hf_hub"]).rstrip("/")
        filenames: Sequence[str] = (
            "open_clip_model.safetensors",
            "open_clip_pytorch_model.bin",
        )
    else:
        filenames = (
            configured_filename[:-4] + ".safetensors"
            if configured_filename.endswith((".bin", ".pth"))
            else configured_filename,
            configured_filename,
        )
    checkpoint = None
    for filename in dict.fromkeys(filenames):
        candidate = try_to_load_from_cache(
            repo_id=model_id,
            filename=filename,
            cache_dir=str(Path(cache_dir)),
        )
        if isinstance(candidate, str) and Path(candidate).is_file():
            checkpoint = Path(candidate).resolve()
            break
    if checkpoint is None:
        raise FileNotFoundError(
            f"OpenCLIP checkpoint is not already cached for {model_id!r}"
        )
    revision = checkpoint.parent.name if checkpoint.parent.parent.name == "snapshots" else None
    return {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "checkpoint_revision": revision,
    }


def interpolate_visual_position_embedding(visual, grid: Tuple[int, int], dtype, device):
    """Bicubically resize only patch positions; preserve the CLS position."""

    import torch.nn.functional as functional

    grid_height, grid_width = (int(grid[0]), int(grid[1]))
    old_height, old_width = tuple(int(value) for value in visual.grid_size)
    position = visual.positional_embedding
    if position.ndim != 2 or position.shape[0] != 1 + old_height * old_width:
        raise ValueError("unsupported OpenCLIP visual positional embedding")
    if (grid_height, grid_width) == (old_height, old_width):
        return position.to(device=device, dtype=dtype).unsqueeze(0)
    cls_position = position[:1]
    patch_position = position[1:].reshape(1, old_height, old_width, -1)
    patch_position = patch_position.permute(0, 3, 1, 2)
    patch_position = functional.interpolate(
        patch_position.float(),
        size=(grid_height, grid_width),
        mode="bicubic",
        align_corners=False,
    )
    patch_position = patch_position.permute(0, 2, 3, 1).reshape(
        1, grid_height * grid_width, -1
    )
    return __import__("torch").cat(
        (cls_position.float().unsqueeze(0), patch_position), dim=1
    ).to(device=device, dtype=dtype)


def gaussian_attention_addition(
    grid: Tuple[int, int], sigma: float, *, dtype, device
):
    """Return NACLIP's zero-CLS Gaussian spatial attention addition."""

    import torch

    if not math.isfinite(sigma) or sigma <= 0.0:
        raise ValueError("Gaussian attention sigma must be positive and finite")
    height, width = (int(grid[0]), int(grid[1]))
    if height <= 0 or width <= 0:
        raise ValueError("patch grid must be positive")
    rows, columns = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32),
        indexing="ij",
    )
    coordinates = torch.stack((rows.reshape(-1), columns.reshape(-1)), dim=1)
    squared_distance = (
        coordinates[:, None, :] - coordinates[None, :, :]
    ).square().sum(dim=2)
    patch_addition = torch.exp(-squared_distance / (2.0 * float(sigma) ** 2))
    result = torch.zeros(
        (1 + height * width, 1 + height * width),
        device=device,
        dtype=torch.float32,
    )
    result[1:, 1:] = patch_addition
    return result.to(dtype=dtype)


def naclip_reduced_final_attention(block, tokens, grid: Tuple[int, int], sigma: float):
    """Apply reduced K-K/Gaussian attention using one OpenCLIP final block.

    The input and output use OpenCLIP's batch-first ``[B, L, D]`` layout.  As
    in NACLIP's reduced architecture, this intentionally omits the residual
    connection and final-block MLP.
    """

    import torch
    import torch.nn.functional as functional

    if tokens.ndim != 3:
        raise ValueError("attention tokens must have shape [batch, tokens, width]")
    attention = block.attn
    if not bool(getattr(attention, "batch_first", False)):
        raise ValueError("dense descriptor requires batch-first OpenCLIP attention")
    if attention.in_proj_weight is None:
        raise ValueError("dense descriptor requires combined OpenCLIP QKV weights")
    normalized = block.ln_1(tokens)
    qkv = functional.linear(
        normalized, attention.in_proj_weight, attention.in_proj_bias
    )
    _, keys, values = qkv.chunk(3, dim=-1)
    batch, token_count, width = keys.shape
    heads = int(attention.num_heads)
    if width % heads or token_count != 1 + int(grid[0]) * int(grid[1]):
        raise ValueError("attention token count or head width is inconsistent")
    head_width = width // heads
    keys = keys.reshape(batch, token_count, heads, head_width).transpose(1, 2)
    values = values.reshape(batch, token_count, heads, head_width).transpose(1, 2)
    weights = torch.matmul(keys, keys.transpose(-1, -2)) * (head_width ** -0.5)
    weights = weights + gaussian_attention_addition(
        grid, sigma, dtype=weights.dtype, device=weights.device
    ).reshape(1, 1, token_count, token_count)
    weights = torch.softmax(weights, dim=-1)
    output = torch.matmul(weights, values).transpose(1, 2).contiguous()
    output = output.reshape(batch, token_count, width)
    return attention.out_proj(output)


def fractional_patch_mask_weights(masks, patch_size: Tuple[int, int], padded_shape):
    """Exact fractional mask area in every non-overlapping image patch."""

    import torch
    import torch.nn.functional as functional

    if masks.ndim != 3:
        raise ValueError("proposal masks must have shape [regions, height, width]")
    patch_height, patch_width = (int(patch_size[0]), int(patch_size[1]))
    padded_height, padded_width = (int(padded_shape[0]), int(padded_shape[1]))
    if patch_height <= 0 or patch_width <= 0:
        raise ValueError("patch dimensions must be positive")
    height, width = tuple(int(value) for value in masks.shape[-2:])
    if padded_height < height or padded_width < width:
        raise ValueError("padded shape cannot crop proposal masks")
    if padded_height % patch_height or padded_width % patch_width:
        raise ValueError("padded shape must align to the patch grid")
    values = masks.to(dtype=torch.float32).unsqueeze(1)
    values = functional.pad(
        values, (0, padded_width - width, 0, padded_height - height), value=0.0
    )
    return functional.avg_pool2d(
        values,
        kernel_size=(patch_height, patch_width),
        stride=(patch_height, patch_width),
    ).flatten(1)


def pool_masked_patch_descriptors(patch_descriptors, weights):
    """Pool unit patch descriptors by fractional support and renormalize."""

    import torch
    import torch.nn.functional as functional

    if patch_descriptors.ndim != 2 or weights.ndim != 2:
        raise ValueError("patch descriptors and weights must be matrices")
    if weights.shape[1] != patch_descriptors.shape[0]:
        raise ValueError("mask weights must align with patch descriptors")
    unit_patches = functional.normalize(patch_descriptors.float(), dim=-1)
    sums = weights.float().sum(dim=1)
    pooled = weights.float() @ unit_patches
    norms = torch.linalg.vector_norm(pooled, dim=1)
    valid = (sums > 0.0) & (norms > 0.0) & torch.isfinite(norms)
    output = torch.zeros_like(pooled)
    if bool(valid.any()):
        output[valid] = functional.normalize(pooled[valid], dim=-1)
    return output, valid


class DenseMaskedOpenCLIPRegionEncoder:
    """One-pass, current-frame-only dense region descriptor encoder."""

    def __init__(self, model, *, gaussian_sigma: float = 5.0) -> None:
        visual = model.visual
        if not math.isfinite(gaussian_sigma) or gaussian_sigma <= 0.0:
            raise ValueError("Gaussian attention sigma must be positive and finite")
        if not bool(getattr(visual.transformer, "batch_first", False)):
            raise ValueError("dense descriptor requires a batch-first OpenCLIP ViT")
        if getattr(visual, "attn_pool", None) is not None:
            raise ValueError("dense descriptor does not support attentional pooling")
        if len(visual.transformer.resblocks) < 1:
            raise ValueError("OpenCLIP visual transformer has no residual blocks")
        self.model = model
        self.visual = visual
        self.gaussian_sigma = float(gaussian_sigma)
        self.patch_size = tuple(int(value) for value in visual.patch_size)

    def _image_tensor(self, rgb: np.ndarray):
        import torch

        rgb = np.asarray(rgb)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("RGB image must have shape [height, width, 3]")
        if rgb.dtype != np.uint8:
            raise ValueError("RGB image must use uint8 input values")
        height, width = rgb.shape[:2]
        patch_height, patch_width = self.patch_size
        padded_height = ((height + patch_height - 1) // patch_height) * patch_height
        padded_width = ((width + patch_width - 1) // patch_width) * patch_width
        device = self.visual.conv1.weight.device
        dtype = self.visual.conv1.weight.dtype
        pixels = torch.from_numpy(np.ascontiguousarray(rgb)).to(
            device=device, dtype=torch.float32
        ).permute(2, 0, 1).unsqueeze(0) / 255.0
        mean = torch.as_tensor(
            self.visual.image_mean, device=device, dtype=torch.float32
        ).reshape(1, 3, 1, 1)
        std = torch.as_tensor(
            self.visual.image_std, device=device, dtype=torch.float32
        ).reshape(1, 3, 1, 1)
        normalized = torch.zeros(
            (1, 3, padded_height, padded_width),
            device=device,
            dtype=torch.float32,
        )
        normalized[:, :, :height, :width] = (pixels - mean) / std
        return normalized.to(dtype=dtype), (padded_height, padded_width)

    def encode_dense_patches(self, image):
        import torch
        import torch.nn.functional as functional

        visual = self.visual
        patches = visual.conv1(image)
        grid = (int(patches.shape[-2]), int(patches.shape[-1]))
        tokens = patches.flatten(2).transpose(1, 2)
        cls = visual.class_embedding.reshape(1, 1, -1).to(
            device=tokens.device, dtype=tokens.dtype
        ).expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        tokens = tokens + interpolate_visual_position_embedding(
            visual, grid, tokens.dtype, tokens.device
        )
        tokens = visual.patch_dropout(tokens)
        tokens = visual.ln_pre(tokens)
        blocks = visual.transformer.resblocks
        for block in blocks[:-1]:
            tokens = block(tokens)
        tokens = naclip_reduced_final_attention(
            blocks[-1], tokens, grid, self.gaussian_sigma
        )
        tokens = visual.ln_post(tokens)
        if visual.proj is not None:
            tokens = tokens @ visual.proj
        return functional.normalize(tokens[:, 1:].float(), dim=-1), grid

    def encode_regions(self, rgb: np.ndarray, masks: np.ndarray):
        """Return descriptors and indices of masks with nonzero pooled support."""

        import torch

        masks = np.asarray(masks, bool)
        if masks.ndim != 3 or tuple(masks.shape[1:]) != tuple(np.asarray(rgb).shape[:2]):
            raise ValueError("proposal masks must align with the RGB image")
        if len(masks) == 0:
            dimension = int(self.visual.proj.shape[1])
            return torch.empty(
                (0, dimension), device=self.visual.conv1.weight.device, dtype=torch.float32
            ), np.empty(0, np.int64)
        with torch.inference_mode():
            image, padded_shape = self._image_tensor(rgb)
            patches, grid = self.encode_dense_patches(image)
            mask_tensor = torch.from_numpy(np.ascontiguousarray(masks)).to(
                device=patches.device
            )
            weights = fractional_patch_mask_weights(
                mask_tensor, self.patch_size, padded_shape
            )
            pooled, valid = pool_masked_patch_descriptors(patches[0], weights)
        indices = torch.nonzero(valid, as_tuple=True)[0].cpu().numpy().astype(np.int64, copy=False)
        return pooled[valid], indices

    def predict_local_classes(self, rgb: np.ndarray, text):
        """Temporary dense logits; return only top-1, probability and top-2 gap.

        Upsample logits before competition, crop normalized padding, and discard
        all dense descriptors. Text and patch scores share the same CLIP space.
        """
        import torch
        import torch.nn.functional as functional

        with torch.inference_mode():
            image, padded_shape = self._image_tensor(rgb)
            patches, grid = self.encode_dense_patches(image)
            if text.ndim != 2 or text.shape[0] < 2 or text.shape[1] != patches.shape[-1]:
                raise ValueError("local completion requires an aligned multi-class text vocabulary")
            logits = (100.0 * patches[0] @ text.float().T).T.reshape(1, -1, *grid)
            logits = functional.interpolate(logits, size=padded_shape, mode="bilinear", align_corners=False)
            height, width = np.asarray(rgb).shape[:2]
            logits = logits[0, :, :height, :width]
            values, indices = logits.topk(2, dim=0, sorted=True)
            probability = torch.exp(values[0] - torch.logsumexp(logits, dim=0))
            return (indices[0].cpu().numpy(), probability.cpu().numpy(),
                    (values[0] - values[1]).cpu().numpy())

    def provenance(self) -> dict:
        source_path = Path(__file__).resolve()
        return {
            "algorithm": ALGORITHM_VERSION,
            "algorithm_source": str(source_path),
            "algorithm_source_sha256": _sha256(source_path),
            "reference": "NACLIP reduced K-K/Gaussian final attention, locally ported to OpenCLIP",
            "reference_commit": "7f2bb0ab8389e270bae1c4750ffcfe161a73e42c",
            "gaussian_sigma": self.gaussian_sigma,
            "input_policy": "uint8 full frame; bottom/right pad to patch multiple",
            "padding_value": "OpenCLIP RGB mean (exact zero after normalization)",
            "position_interpolation": "bicubic size interpolation, align_corners=False; CLS unchanged",
            "patch_size": list(self.patch_size),
            "patch_normalization": "L2 FP32 before mask pooling",
            "mask_pool": MASK_POOL_VERSION,
            "region_normalization": "L2 FP32 after weighted spherical mean",
            "dense_feature_lifetime": "current encode_regions call only",
        }
