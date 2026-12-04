"""Frozen outdoor semantic front ends.

Providers emit only low-dimensional class IDs and confidence.  Dense language
features are discarded immediately after prediction and are never inserted
into a Gaussian or voxel map.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import types
from typing import Optional, Sequence, Tuple

import numpy as np

from .semantic_map import SemanticFrame, SemanticPrediction
from .proposals import load_proposal_frame
from .dense_clip_regions import (
    DenseMaskedOpenCLIPRegionEncoder,
    cached_openclip_checkpoint_record,
)
from .region_ownership import assign_exclusive_region_support


@dataclass(frozen=True)
class RegionLanguageFeature:
    """One current-frame proposal feature; never inserted into the map."""

    entity_id: int
    feature: np.ndarray
    weight: float


@dataclass(frozen=True)
class RegionClassEvidence:
    """Bounded current-frame class logits for one proposal region.

    ``mask`` is a reference to the already-loaded proposal mask.  The record
    owns no dense language feature and must be cleared at the next frame.
    """

    entity_id: int
    mask: np.ndarray
    class_logits: np.ndarray
    proposal_quality: float
    quality_adjusted_confidence: float
    passes_quality_gate: bool


@dataclass(frozen=True)
class LocalClassEvidence:
    """Current-frame scalar evidence, never a persistent language feature."""
    class_indices: np.ndarray
    confidence: np.ndarray
    top2_logit_gap: np.ndarray
    proposal_quality: np.ndarray


class GroundTruthOracleProvider:
    name = "gt_2d_semantic_oracle"

    def predict(self, frame: SemanticFrame) -> SemanticPrediction:
        if frame.ground_truth_labels is None:
            raise ValueError("ground-truth labels are unavailable")
        labels = np.asarray(frame.ground_truth_labels, np.uint16)
        return SemanticPrediction(labels=labels, confidence=(labels > 0).astype(np.float32))


class CachedSemanticProvider:
    """Read frozen per-frame labels/confidence from auditable NPZ files."""

    name = "cached_prediction"

    def __init__(self, directory: Path, evidence_top_k: int = 1) -> None:
        self.directory = Path(directory)
        if evidence_top_k <= 0:
            raise ValueError("semantic evidence top-k must be positive")
        self.evidence_top_k = int(evidence_top_k)

    def predict(self, frame: SemanticFrame) -> SemanticPrediction:
        path = self.directory / f"{frame.frame_id:06d}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path) as payload:
            labels = np.asarray(payload["labels"], np.uint16)
            confidence = np.asarray(payload["confidence"], np.float32)
            topk_labels = None
            topk_confidence = None
            semantic_abstain = payload['semantic_abstain'].copy() if 'semantic_abstain' in payload else None
            if self.evidence_top_k > 1:
                if "topk_labels" not in payload or "topk_confidence" not in payload:
                    raise ValueError(
                        f"top-k semantic evidence is unavailable for {path}"
                    )
                topk_labels = np.asarray(payload["topk_labels"], np.uint16)[
                    ..., : self.evidence_top_k
                ]
                topk_confidence = np.asarray(
                    payload["topk_confidence"], np.float32
                )[..., : self.evidence_top_k]
        if labels.shape != frame.depth_m.shape:
            raise ValueError(f"prediction resolution differs for {path}")
        return SemanticPrediction(
            labels, confidence, topk_labels, topk_confidence, semantic_abstain
        )


class KeyframeSemanticProvider:
    """Run a semantic provider at a fixed causal stride and emit no evidence between."""

    name = "causal_keyframe_semantic_provider"

    def __init__(self, provider, stride: int = 2) -> None:
        if stride <= 0:
            raise ValueError("semantic keyframe stride must be positive")
        self.provider = provider
        self.stride = int(stride)
        self.calls = 0
        self.keyframes = 0
        self.last_region_features: tuple[RegionLanguageFeature, ...] = ()
        self.last_region_class_evidence: tuple[RegionClassEvidence, ...] = ()
        self.last_local_class_evidence = None
        self.feature_provenance = getattr(provider, "feature_provenance", None)
        for attribute in (
            "target_class_names",
            "target_label_ids",
            "minimum_confidence",
            "retain_region_class_scores",
            "dense_local_completion",
            "region_pooling_policy",
        ):
            if hasattr(provider, attribute):
                setattr(self, attribute, getattr(provider, attribute))

    def ownership_statistics(self) -> dict:
        method = getattr(self.provider, "ownership_statistics", None)
        if method is None:
            return {}
        return dict(method())

    def predict(self, frame: SemanticFrame) -> SemanticPrediction:
        selected = self.calls % self.stride == 0
        self.calls += 1
        if selected:
            self.keyframes += 1
            prediction = self.provider.predict(frame)
            self.last_region_features = tuple(
                getattr(self.provider, "last_region_features", ())
            )
            self.last_region_class_evidence = tuple(
                getattr(self.provider, "last_region_class_evidence", ())
            )
            self.last_local_class_evidence = getattr(self.provider, "last_local_class_evidence", None)
            return prediction
        self.last_region_features = ()
        self.last_region_class_evidence = ()
        self.last_local_class_evidence = None
        shape = np.asarray(frame.depth_m).shape
        return SemanticPrediction(
            np.zeros(shape, np.uint16), np.zeros(shape, np.float32)
        )


class NARadioSemanticProvider:
    """RayFronts NARADIO semantic predictor with explicit external source pin."""

    name = "rayfronts_naradio"

    def __init__(
        self,
        class_names: Sequence[str],
        rayfronts_root: Path,
        output_label_ids: Optional[Sequence[int]] = None,
        model_version: str = "radio_v2.5-l",
        device: str = "cuda",
        input_resolution: Tuple[int, int] = (480, 640),
        compile_model: bool = False,
        prompt_denoising_threshold: float = 0.5,
        prediction_threshold: float = 0.1,
    ) -> None:
        import torch

        root = str(Path(rayfronts_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        # RayFronts imports its optional visualizer at package import time.
        # This benchmark never instantiates that visualizer, and the current
        # rerun wheel no longer supports the repository's Python 3.8 runtime.
        # A deliberately empty module prevents an irrelevant visualization
        # dependency from blocking the frozen encoder path.
        sys.modules["rerun"] = types.ModuleType("rerun")
        from rayfronts.image_encoders.naradio import NARadioEncoder

        self.torch = torch
        self.class_names = tuple(class_names)
        if not self.class_names:
            raise ValueError("NARADIO requires at least one class")
        if output_label_ids is None:
            output_label_ids = tuple(range(1, len(self.class_names) + 1))
        self.output_label_ids = np.asarray(output_label_ids, dtype=np.int64)
        if self.output_label_ids.shape != (len(self.class_names),):
            raise ValueError("output label IDs must align with class names")
        if len(np.unique(self.output_label_ids)) != len(self.output_label_ids):
            raise ValueError("output label IDs must be unique")
        self.encoder = NARadioEncoder(
            model_version=model_version,
            lang_model="siglip",
            input_resolution=tuple(int(value) for value in input_resolution),
            return_radio_features=True,
            compile=bool(compile_model),
            amp=True,
            device=device,
        )
        # RayFronts' encoder helper does not establish its own no-grad scope.
        # Without this guard, prompt ensembling retains one OpenCLIP autograd
        # graph per outdoor class and can exhaust even a 48 GiB GPU.
        with torch.inference_mode():
            self.text = self.encoder.encode_labels(list(self.class_names)).detach()
        self.prompt_denoising_threshold = float(prompt_denoising_threshold)
        self.prediction_threshold = float(prediction_threshold)

    def predict(self, frame: SemanticFrame) -> SemanticPrediction:
        torch = self.torch
        image = torch.from_numpy(np.asarray(frame.rgb)).to(
            self.encoder.device, dtype=torch.float32
        ).permute(2, 0, 1).unsqueeze(0) / 255.0
        if tuple(image.shape[-2:]) != tuple(self.encoder.input_resolution):
            image = torch.nn.functional.interpolate(
                image,
                size=tuple(int(value) for value in self.encoder.input_resolution),
                mode="bilinear",
                align_corners=False,
            )
        with torch.inference_mode():
            features = self.encoder.encode_image_to_feat_map(image)
            features = self.encoder.align_spatial_features_with_language(features)
            features = torch.nn.functional.interpolate(
                features,
                size=frame.depth_m.shape,
                mode="bilinear",
                align_corners=False,
            )
            features = torch.nn.functional.normalize(features, dim=1)
            text = torch.nn.functional.normalize(self.text, dim=1)
            # RayFronts compute_cos_sim uses a fixed logit scale of 100 before
            # the class softmax.  Matching it is essential: an unscaled
            # softmax makes every outdoor prompt appear low confidence.
            logits = 100.0 * torch.einsum("kc,bchw->bkhw", text, features)
            probability = torch.softmax(logits, dim=1)
            class_peak = probability.flatten(2).amax(dim=2).squeeze(0)
            probability[:, class_peak < self.prompt_denoising_threshold] = -torch.inf
            confidence, labels = probability.max(dim=1)
            label_ids = torch.as_tensor(
                self.output_label_ids,
                device=labels.device,
                dtype=torch.long,
            )
            labels = label_ids[labels]
            labels[confidence < self.prediction_threshold] = 0
        return SemanticPrediction(
            labels.squeeze(0).cpu().numpy().astype(np.uint16),
            confidence.squeeze(0).cpu().numpy().astype(np.float32),
        )


class ProposalCLIPSemanticProvider:
    """Lightweight object/region-level open-vocabulary outdoor frontend.

    FindAnything's cached eSAM regions provide category-agnostic support.  A
    compact OpenCLIP image encoder classifies only a bounded set of region
    crops in one batch.  Dense image/language features are discarded after the
    frame unless the optional object-language side channel is enabled; the
    Gaussian map itself receives class IDs and scalar confidence only.
    """

    name = "esam_proposal_openclip"

    def __init__(
        self,
        class_names: Sequence[str],
        proposal_cache: Path,
        output_label_ids: Sequence[int],
        *,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        cache_dir: Path = Path("/checkpoints/open_clip"),
        device: str = "cuda",
        maximum_regions: int = 48,
        minimum_confidence: float = 0.10,
        mask_background_value: float = 0.45,
        persist_region_features: bool = False,
        crop_box_policy: str = "metadata",
        retain_region_class_scores: bool = False,
        region_descriptor_provider: str = "masked_crop",
        dense_gaussian_sigma: float = 5.0,
        dense_local_completion: bool = False,
        local_prompt_overrides: Optional[dict] = None,
        local_encoder_provider: str = "shared_openclip",
        local_encoder_checkpoint: Optional[str] = None,
        local_encoder_sliding: bool = False,
        region_pooling_policy: str = "full_mask",
    ) -> None:
        import hashlib
        import json
        import open_clip
        import torch

        if maximum_regions <= 0 or not 0.0 <= minimum_confidence <= 1.0:
            raise ValueError("invalid proposal-CLIP configuration")
        if crop_box_policy not in {"metadata", "mask_support"}:
            raise ValueError("crop_box_policy must be metadata or mask_support")
        if region_descriptor_provider not in {
            "masked_crop", "dense_mask_naclip_reduced_kk_gaussian_v1", "native_shared_naclip"
        }:
            raise ValueError("unsupported proposal region descriptor provider")
        if region_pooling_policy not in {"full_mask", "exclusive_support"}:
            raise ValueError(
                "region_pooling_policy must be full_mask or exclusive_support"
            )
        self.torch = torch
        self.proposal_cache = Path(proposal_cache)
        self.region_pooling_policy = str(region_pooling_policy)
        self.last_region_pooling_stats = self._empty_region_pooling_stats()
        self._region_pooling_processed_frames = 0
        self._region_pooling_original_pixels = 0
        self._region_pooling_owned_pixels = 0
        self._region_pooling_dropped_empty_masks = 0
        prompt_class_names = tuple(str(name) for name in class_names)
        self.target_class_names = tuple(
            name.strip().lower() for name in prompt_class_names
        )
        self.output_label_ids = np.asarray(output_label_ids, np.uint16)
        self.target_label_ids = self.output_label_ids.copy()
        if len(self.target_class_names) != len(self.output_label_ids):
            raise ValueError("class names and output IDs must align")
        if (
            not self.target_class_names
            or any(not name for name in self.target_class_names)
            or len(set(self.target_class_names)) != len(self.target_class_names)
            or len(np.unique(self.output_label_ids)) != len(self.output_label_ids)
            or np.any(self.output_label_ids == 0)
        ):
            raise ValueError("target class names and output IDs must be unique and non-zero")
        self.joint_encoder = None
        if region_descriptor_provider == 'native_shared_naclip':
            if not dense_local_completion or local_encoder_provider != 'native_naclip' or not local_encoder_sliding:
                raise ValueError('shared native encoder requires local native sliding completion')
            aliases = dict(local_prompt_overrides or {})
            if set(aliases)-set(self.target_class_names) or any(not isinstance(v,str) or not v.strip() for v in aliases.values()):
                raise ValueError('invalid shared prompt aliases')
            from .native_local_clip import NativeNACLIPLocalEncoder
            self.joint_encoder = NativeNACLIPLocalEncoder(
                [aliases.get(n,n) for n in self.target_class_names],
                checkpoint=local_encoder_checkpoint, device=device, gaussian_sigma=float(dense_gaussian_sigma))
            self.joint_encoder.sliding = True
            self.text = self.joint_encoder.text
            self.local_text = None
            self.local_encoder = self.joint_encoder
            self.dense_region_encoder = None
            self.device = device
            self.maximum_regions = int(maximum_regions)
            self.minimum_confidence = float(minimum_confidence)
            self.persist_region_features = bool(persist_region_features)
            self.retain_region_class_scores = bool(retain_region_class_scores)
            self.dense_local_completion = True
            self.region_descriptor_provider = region_descriptor_provider
            self.last_region_features = ()
            self.last_region_class_evidence = ()
            self.last_local_class_evidence = None
            self.feature_provenance = dict(self.joint_encoder.provenance(),
                feature_dimension=int(self.text.shape[-1]),
                provider='native_shared_naclip_region_and_pixel',
                bank_compatibility='new native B16 region bank; never append B32 crop/dense banks',
                region_pool='fractional mask support, inverse window overlap, normalized patch sum',
                persistent_dense_features=False, visual_encoders=1)
            self.feature_provenance["region_pooling_policy"] = self.region_pooling_policy
            self.feature_provenance["region_pooling_ownership"] = (
                "smaller_area_then_original_proposal_index"
                if self.region_pooling_policy == "exclusive_support"
                else "none"
            )
            return
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name,
            pretrained=pretrained,
            device=device,
            precision="fp16" if str(device).startswith("cuda") else "fp32",
            cache_dir=str(cache_dir),
        )
        self.model = model.eval()
        self.preprocess = preprocess
        self.device = device
        self.maximum_regions = int(maximum_regions)
        self.minimum_confidence = float(minimum_confidence)
        self.mask_background_value = float(mask_background_value)
        self.persist_region_features = bool(persist_region_features)
        self.crop_box_policy = str(crop_box_policy)
        self.region_descriptor_provider = str(region_descriptor_provider)
        self.dense_local_completion = bool(dense_local_completion)
        if (self.dense_local_completion and self.region_descriptor_provider != "masked_crop"
                and local_encoder_provider != "native_naclip"):
            raise ValueError("dense region plus local completion requires independent native local encoder")
        self.last_local_class_evidence = None
        self.retain_region_class_scores = bool(retain_region_class_scores)
        self.last_region_features: tuple[RegionLanguageFeature, ...] = ()
        self.last_region_class_evidence: tuple[RegionClassEvidence, ...] = ()
        tokenizer = open_clip.get_tokenizer(model_name, cache_dir=str(cache_dir))
        prompt_strings = [f"a photo of a {name}" for name in prompt_class_names]
        prompts = tokenizer(prompt_strings).to(device)
        with torch.inference_mode():
            text = self.model.encode_text(prompts)
            self.text = torch.nn.functional.normalize(text.float(), dim=-1)
        self.local_text = self.text
        aliases = dict(local_prompt_overrides or {})
        if aliases and (not self.dense_local_completion or set(aliases) - set(self.target_class_names)
                        or any(not isinstance(v, str) or not v.strip() for v in aliases.values())):
            raise ValueError("local prompt overrides require known targets and nonempty phrases")
        local_prompts = [f"a photo of a {aliases.get(name, phrase)}" for name, phrase in zip(self.target_class_names, prompt_class_names)]
        if aliases:
            with torch.inference_mode():
                self.local_text = torch.nn.functional.normalize(self.model.encode_text(tokenizer(local_prompts).to(device)).float(), dim=-1)
        self.feature_provenance = {
            "provider": self.name,
            "model_name": str(model_name),
            "pretrained": str(pretrained),
            "open_clip_version": str(getattr(open_clip, "__version__", "unknown")),
            "cache_dir": str(Path(cache_dir).resolve()),
            "feature_dimension": int(self.text.shape[-1]),
            "normalization": "OpenCLIP encode_image output L2 normalized in FP32",
            "region_selection": "bounded eSAM proposal crop batch",
            "crop_box_policy": self.crop_box_policy,
            "empty_mask_policy": "skip before OpenCLIP batching",
            "region_class_score_count": int(len(self.target_class_names)),
            "retain_region_class_scores": self.retain_region_class_scores,
            "region_pooling_policy": self.region_pooling_policy,
            "region_pooling_ownership": (
                "smaller_area_then_original_proposal_index"
                if self.region_pooling_policy == "exclusive_support"
                else "none"
            ),
        }
        self.dense_region_encoder = None
        self.local_encoder = None
        if self.dense_local_completion:
            if local_encoder_provider == "shared_openclip":
                self.local_encoder = DenseMaskedOpenCLIPRegionEncoder(self.model, gaussian_sigma=float(dense_gaussian_sigma))
            elif local_encoder_provider == "native_naclip":
                from .native_local_clip import NativeNACLIPLocalEncoder
                if not local_encoder_checkpoint: raise ValueError("native local encoder requires a checkpoint")
                self.local_encoder = NativeNACLIPLocalEncoder(
                    [aliases.get(name, phrase) for name,phrase in zip(self.target_class_names,prompt_class_names)],
                    checkpoint=local_encoder_checkpoint,device=device,gaussian_sigma=float(dense_gaussian_sigma))
                self.local_encoder.sliding = bool(local_encoder_sliding)
            else:
                raise ValueError("unknown local encoder provider")
            self.feature_provenance["local_semantic_completion"] = self.local_encoder.provenance()
            self.feature_provenance["local_semantic_completion"]["persistent_features"] = False
            self.feature_provenance["local_semantic_completion"]["object_bank_injection"] = False
            if local_encoder_provider == "shared_openclip":
                self.feature_provenance["local_semantic_completion"]["prompt_strings"] = local_prompts
                self.feature_provenance["local_semantic_completion"]["normalized_text_sha256"] = hashlib.sha256(self.local_text.cpu().contiguous().numpy().tobytes()).hexdigest()
        if self.region_descriptor_provider != "masked_crop":
            self.dense_region_encoder = DenseMaskedOpenCLIPRegionEncoder(
                self.model, gaussian_sigma=float(dense_gaussian_sigma)
            )
            prompt_digest = hashlib.sha256()
            prompt_digest.update(
                json.dumps(prompt_strings, ensure_ascii=False).encode("utf-8")
            )
            token_bytes = prompts.detach().cpu().contiguous().numpy().tobytes()
            text_bytes = self.text.detach().cpu().contiguous().numpy().tobytes()
            self.feature_provenance.update(
                cached_openclip_checkpoint_record(
                    open_clip, str(model_name), str(pretrained), Path(cache_dir)
                )
            )
            self.feature_provenance.update(self.dense_region_encoder.provenance())
            self.feature_provenance.update({
                "provider": "esam_proposal_dense_mask_openclip",
                "region_descriptor_provider": self.region_descriptor_provider,
                "region_selection": "bounded eSAM masks over one temporary dense frame map",
                "crop_box_policy": "not_applicable_dense_full_frame",
                "prompt_strings_sha256": prompt_digest.hexdigest(),
                "token_ids_sha256": hashlib.sha256(token_bytes).hexdigest(),
                "normalized_text_features_sha256": hashlib.sha256(text_bytes).hexdigest(),
                "bank_compatibility": "distinct descriptor space; do not resume or append a masked-crop bank",
            })

    @staticmethod
    def _empty_region_pooling_stats() -> dict:
        return {
            "selected_mask_count": 0,
            "retained_mask_count": 0,
            "original_pixels": 0,
            "owned_pixels": 0,
            "overlap_pixels_removed": 0,
            "dropped_empty_masks": 0,
        }

    def ownership_statistics(self) -> dict:
        """Return bounded cumulative counters; no masks/features are retained."""

        return {
            "policy": getattr(self, "region_pooling_policy", "full_mask"),
            "processed_frames": int(
                getattr(self, "_region_pooling_processed_frames", 0)
            ),
            "original_pixels": int(
                getattr(self, "_region_pooling_original_pixels", 0)
            ),
            "owned_pixels": int(
                getattr(self, "_region_pooling_owned_pixels", 0)
            ),
            "overlap_pixels_removed": int(
                getattr(self, "_region_pooling_original_pixels", 0)
                - getattr(self, "_region_pooling_owned_pixels", 0)
            ),
            "dropped_empty_masks": int(
                getattr(self, "_region_pooling_dropped_empty_masks", 0)
            ),
        }

    def _accumulate_region_pooling_stats(self) -> None:
        stats = self.last_region_pooling_stats
        self._region_pooling_original_pixels += int(stats["original_pixels"])
        self._region_pooling_owned_pixels += int(stats["owned_pixels"])
        self._region_pooling_dropped_empty_masks += int(
            stats["dropped_empty_masks"]
        )

    @staticmethod
    def _mask_support_box(mask: np.ndarray) -> np.ndarray:
        mask = np.asarray(mask, bool)
        if mask.ndim != 2:
            raise ValueError("proposal mask must be two-dimensional")
        rows, columns = np.nonzero(mask)
        if not len(rows):
            raise ValueError("cannot crop an empty proposal mask")
        return np.asarray(
            [columns.min(), rows.min(), columns.max() + 1, rows.max() + 1],
            np.int64,
        )

    def _region_tensor(self, rgb: np.ndarray, mask: np.ndarray, box) -> object:
        from PIL import Image

        height, width = rgb.shape[:2]
        mask = np.asarray(mask, bool)
        if mask.shape != (height, width):
            raise ValueError("proposal mask and RGB image shapes differ")
        if not np.any(mask):
            raise ValueError("cannot crop an empty proposal mask")
        selected_box = (
            self._mask_support_box(mask)
            if self.crop_box_policy == "mask_support"
            else np.rint(box).astype(np.int64)
        )
        x0, y0, x1, y1 = selected_box
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(width, max(x0 + 1, x1)), min(height, max(y0 + 1, y1))
        crop = np.asarray(rgb[y0:y1, x0:x1], np.float32).copy()
        local_mask = mask[y0:y1, x0:x1]
        crop[~local_mask] = 255.0 * self.mask_background_value
        return self.preprocess(Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8)))

    def _capture_local_evidence(self, frame, proposals, order):
        if self.local_encoder is None:
            return
        indices, probabilities, gaps = self.local_encoder.predict_local_classes(np.asarray(frame.rgb), self.local_text)
        quality = np.zeros(frame.depth_m.shape, np.float32)
        for index in order:
            np.maximum(quality, np.asarray(proposals.masks[index], bool) * float(proposals.scores[index]), out=quality)
        self.last_local_class_evidence = LocalClassEvidence(indices, probabilities, gaps, quality)

    def predict(self, frame: SemanticFrame) -> SemanticPrediction:
        if not hasattr(self, "_region_pooling_processed_frames"):
            self.region_pooling_policy = getattr(
                self, "region_pooling_policy", "full_mask"
            )
            self._region_pooling_processed_frames = 0
            self._region_pooling_original_pixels = 0
            self._region_pooling_owned_pixels = 0
            self._region_pooling_dropped_empty_masks = 0
        self.last_region_features = ()
        self.last_region_class_evidence = ()
        self.last_local_class_evidence = None
        self.last_region_pooling_stats = self._empty_region_pooling_stats()
        self._region_pooling_processed_frames += 1
        proposals = load_proposal_frame(
            self.proposal_cache / f"{frame.frame_id:06d}.npz",
            image_shape=frame.depth_m.shape,
        )
        labels = np.zeros(frame.depth_m.shape, np.uint16)
        confidence = np.zeros(frame.depth_m.shape, np.float32)
        if not len(proposals.masks):
            self._capture_local_evidence(frame, proposals, ())
            return SemanticPrediction(labels, confidence)
        areas = np.asarray(proposals.masks, bool).reshape(len(proposals.masks), -1).sum(1)
        order = np.asarray(
            sorted(
                np.flatnonzero(areas > 0).tolist(),
                key=lambda index: (
                    -float(proposals.scores[index]), int(areas[index]), int(index)
                ),
            )[: self.maximum_regions],
            np.int64,
        )
        if not len(order):
            self._capture_local_evidence(frame, proposals, ())
            return SemanticPrediction(labels, confidence)
        selected_order = order.copy()
        semantic_masks = np.asarray(proposals.masks[order], bool)
        if self.region_pooling_policy == "exclusive_support":
            ownership = assign_exclusive_region_support(semantic_masks, order)
            self.last_region_pooling_stats = ownership.stats()
            self._accumulate_region_pooling_stats()
            semantic_masks = ownership.owned_masks[ownership.retained_indices]
            order = order[ownership.retained_indices]
            if not len(order):
                self._capture_local_evidence(frame, proposals, selected_order)
                return SemanticPrediction(labels, confidence)
        else:
            pixels = int(semantic_masks.sum(dtype=np.int64))
            self.last_region_pooling_stats = {
                "selected_mask_count": int(len(semantic_masks)),
                "retained_mask_count": int(len(semantic_masks)),
                "original_pixels": pixels,
                "owned_pixels": pixels,
                "overlap_pixels_removed": 0,
                "dropped_empty_masks": 0,
            }
            self._accumulate_region_pooling_stats()
        if self.joint_encoder is not None:
            scalar,image,retained = self.joint_encoder.encode_joint(frame.rgb,semantic_masks)
            quality = np.zeros(frame.depth_m.shape,np.float32)
            for index in selected_order:
                np.maximum(quality,proposals.masks[index]*float(proposals.scores[index]),out=quality)
            self.last_local_class_evidence = LocalClassEvidence(*scalar,quality)
            order=order[retained]
            semantic_masks=semantic_masks[retained]
            if not len(order): return SemanticPrediction(labels,confidence)
        else:
            self._capture_local_evidence(frame, proposals, selected_order)
        if self.joint_encoder is not None:
            pass
        elif self.dense_region_encoder is not None:
            image, retained = self.dense_region_encoder.encode_regions(
                np.asarray(frame.rgb), semantic_masks
            )
            order = order[retained]
            semantic_masks = semantic_masks[retained]
            if not len(order):
                return SemanticPrediction(labels, confidence)
        else:
            batch = self.torch.stack(
                [
                    self._region_tensor(
                        np.asarray(frame.rgb), semantic_masks[local_index],
                        (
                            self._mask_support_box(semantic_masks[local_index])
                            if self.region_pooling_policy == "exclusive_support"
                            else proposals.boxes_xyxy[index]
                        ),
                    )
                    for local_index, index in enumerate(order)
                ]
            ).to(self.device)
            try:
                # CLIP keeps scalar logit parameters in fp32 even when the visual
                # tower is fp16, so the first generic parameter is not a reliable
                # input dtype indicator.
                batch = batch.to(dtype=self.model.visual.conv1.weight.dtype)
            except (StopIteration, AttributeError):
                pass
            with self.torch.inference_mode():
                image = self.model.encode_image(batch)
        with self.torch.inference_mode():
            image = self.torch.nn.functional.normalize(image.float(), dim=-1)
            class_logits = 100.0 * image @ self.text.T
            probability = self.torch.softmax(class_logits, dim=1)
            region_confidence, region_class = probability.max(dim=1)
        if self.persist_region_features:
            region_features = image.cpu().numpy().astype(np.float32, copy=False)
            self.last_region_features = tuple(
                RegionLanguageFeature(
                    entity_id=int(proposal_index) + 1,
                    feature=region_features[local_index].copy(),
                    weight=float(proposals.scores[proposal_index]),
                )
                for local_index, proposal_index in enumerate(order)
            )
        region_confidence = region_confidence.cpu().numpy()
        region_class = region_class.cpu().numpy()
        if self.retain_region_class_scores:
            retained_logits = class_logits.cpu().numpy().astype(np.float32, copy=False)
            self.last_region_class_evidence = tuple(
                RegionClassEvidence(
                    entity_id=int(proposal_index) + 1,
                    mask=semantic_masks[local_index],
                    class_logits=retained_logits[local_index].copy(),
                    proposal_quality=float(proposals.scores[proposal_index]),
                    quality_adjusted_confidence=(
                        float(region_confidence[local_index])
                        * float(proposals.scores[proposal_index])
                    ),
                    passes_quality_gate=(
                        float(region_confidence[local_index])
                        * float(proposals.scores[proposal_index])
                        >= self.minimum_confidence
                    ),
                )
                for local_index, proposal_index in enumerate(order)
            )
        # Per-pixel competition preserves overlapping eSAM hypotheses.  The
        # proposal score is an observation confidence, not an identity label.
        for local_index, proposal_index in enumerate(order):
            score = float(region_confidence[local_index]) * float(
                proposals.scores[proposal_index]
            )
            if score < self.minimum_confidence:
                continue
            mask = semantic_masks[local_index]
            update = mask & (score > confidence)
            labels[update] = self.output_label_ids[int(region_class[local_index])]
            confidence[update] = score
        return SemanticPrediction(labels, confidence)


class CityscapesSegFormerProvider:
    """Compact fixed-vocabulary structure/stuff branch for outdoor geometry."""

    name = "segformer_b0_cityscapes_structure"
    CITYSCAPES_NAMES = (
        "road", "sidewalk", "building", "wall", "fence", "pole",
        "traffic light", "traffic sign", "vegetation", "terrain", "sky",
        "person", "rider", "car", "truck", "bus", "train",
        "motorcycle", "bicycle",
    )

    @classmethod
    def _source_target_names(cls, target_class_names, policy="exact"):
        """Name-based coarse ontology prior, never a scene/GT label lookup.

        Exact names always win. Coarse fallbacks do not infer fine subclasses
        such as parking, trunk, or other-ground from an undifferentiated source.
        """
        if policy not in {"exact", "coarse_ontology_v1", "coarse_unknown_only_v2"}:
            raise ValueError("unknown structure taxonomy policy")
        targets={str(n).strip().lower() for n in target_class_names}
        aliases={"vegetation":"foliage", "terrain":"ground",
                 "car":"vehicle", "truck":"vehicle", "bus":"vehicle", "train":"vehicle"}
        result=[]
        for name in cls.CITYSCAPES_NAMES:
            if name in targets:result.append(name)
            elif name=="rider" and "bicyclist" in targets:result.append("bicyclist")
            elif policy=="coarse_ontology_v1" and aliases.get(name) in targets:result.append(aliases[name])
            else:result.append(None)
        return tuple(result)

    @classmethod
    def _reachable_target_class_names(
        cls, target_class_names: Sequence[str], policy: str = "exact"
    ) -> tuple[str, ...]:
        normalized = tuple(
            str(name).strip().lower() for name in target_class_names
        )
        reachable = set(cls._source_target_names(normalized, policy))
        return tuple(name for name in normalized if name in reachable)

    def __init__(
        self,
        class_names: Sequence[str],
        output_label_ids: Sequence[int],
        *,
        model_name: str = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
        cache_dir: Path = Path("/checkpoints/huggingface"),
        device: str = "cuda",
        taxonomy_policy: str = "exact",
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

        self.torch = torch
        self.device = device
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.processor = AutoImageProcessor.from_pretrained(
            model_name, cache_dir=str(cache_dir)
        )
        self.model = SegformerForSemanticSegmentation.from_pretrained(
            model_name, cache_dir=str(cache_dir)
        ).to(device).eval()
        self.target_class_names = tuple(
            str(name).strip().lower() for name in class_names
        )
        self.target_label_ids = np.asarray(output_label_ids, np.uint16).reshape(-1)
        if len(self.target_class_names) != len(self.target_label_ids):
            raise ValueError("class names and output IDs must align")
        normalized = {
            name: int(label)
            for name, label in zip(self.target_class_names, self.target_label_ids)
        }
        # SemanticKITTI calls riders bicyclists/motorcyclists.  This auxiliary
        # fixed-class branch uses the conservative bicyclist target; open-set
        # proposal semantics may still distinguish the two.
        if "rider" not in normalized and "bicyclist" in normalized:
            normalized["rider"] = normalized["bicyclist"]
        self.output_ids = np.asarray(
            [normalized.get(name, 0) for name in self._source_target_names(self.target_class_names, taxonomy_policy)],
            np.uint16,
        )
        self.fallback_output_ids = None
        if taxonomy_policy == "coarse_unknown_only_v2":
            fallback_names = self._source_target_names(self.target_class_names, "coarse_ontology_v1")
            self.fallback_output_ids = np.asarray([normalized.get(n,0) if self.output_ids[i]==0 else 0
                for i,n in enumerate(fallback_names)],np.uint16)
        self.reachable_class_names = self._reachable_target_class_names(
            self.target_class_names, taxonomy_policy
        )
        reachable_names = set(self.reachable_class_names)
        reachable_ids = {
            int(label_id)
            for name, label_id in zip(
                self.target_class_names, self.target_label_ids
            )
            if name in reachable_names
        }
        self.reachable_label_ids = np.asarray(
            sorted(reachable_ids), np.uint16
        )

    def predict(self, frame: SemanticFrame) -> SemanticPrediction:
        torch = self.torch
        inputs = self.processor(images=np.asarray(frame.rgb), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.inference_mode():
            logits = self.model(pixel_values=pixel_values).logits
            logits = torch.nn.functional.interpolate(
                logits, size=frame.depth_m.shape, mode="bilinear", align_corners=False
            )
            probability = torch.softmax(logits, dim=1)
            confidence, index = probability.max(dim=1)
            output_ids = torch.as_tensor(
                self.output_ids.astype(np.int64, copy=False),
                device=index.device,
                dtype=torch.long,
            )
            labels = output_ids[index]
            if self.fallback_output_ids is not None:
                fallback_ids=torch.as_tensor(self.fallback_output_ids.astype(np.int64),device=index.device)
                self.last_fallback_prediction=SemanticPrediction(
                    fallback_ids[index].squeeze(0).cpu().numpy().astype(np.uint16),
                    confidence.squeeze(0).cpu().numpy().astype(np.float32))
                self.last_fallback_frame_id=frame.frame_id
        return SemanticPrediction(
            labels.squeeze(0).cpu().numpy().astype(np.uint16),
            confidence.squeeze(0).cpu().numpy().astype(np.float32),
        )


class HybridLightweightSemanticProvider:
    """Dense real-time structure plus sparse keyframe open-vocabulary regions."""

    name = "segformer_structure_plus_esam_openclip"

    def __init__(
        self,
        structure_provider,
        proposal_provider,
        *,
        proposal_label_ids: Sequence[int],
        override_margin: float = 0.10,
        fusion_policy: str = "legacy_confidence_margin",
        region_override_policy: str = "legacy_confidence_margin",
        minimum_log_likelihood_ratio: float = float(np.log(2.0)),
        require_unique_region_winner: bool = False,
        require_complete_taxonomy: bool = False,
        local_support_policy: str = "proposal_union",
        local_parent_taxonomy: Optional[dict] = None,
        recent_fine_support: Optional[dict] = None,
    ) -> None:
        if override_margin < 0.0:
            raise ValueError("proposal override margin must be non-negative")
        if fusion_policy not in {
            "legacy_confidence_margin",
            "taxonomy_likelihood_ratio",
            "taxonomy_completion_likelihood_ratio",
            "local_taxonomy_completion_likelihood_ratio",
            "local_open_vocabulary_likelihood_ratio",
            "local_missing_vocabulary_likelihood_ratio",
        }:
            raise ValueError("unknown hybrid fusion policy")
        if region_override_policy not in {
            "legacy_confidence_margin",
            "within_clip_odds",
        }:
            raise ValueError("unknown region override policy")
        if (
            region_override_policy == "within_clip_odds"
            and fusion_policy == "taxonomy_likelihood_ratio"
        ):
            raise ValueError(
                "within-CLIP region override is incompatible with taxonomy-wide fusion"
            )
        if (
            not np.isfinite(minimum_log_likelihood_ratio)
            or minimum_log_likelihood_ratio < 0.0
        ):
            raise ValueError("minimum log likelihood ratio must be finite and non-negative")
        self.structure_provider = structure_provider
        self.proposal_provider = proposal_provider
        self.proposal_label_ids = np.asarray(tuple(proposal_label_ids), np.uint16)
        self.override_margin = float(override_margin)
        self.fusion_policy = str(fusion_policy)
        self.region_override_policy = str(region_override_policy)
        self.minimum_log_likelihood_ratio = float(minimum_log_likelihood_ratio)
        self.require_unique_region_winner = bool(require_unique_region_winner)
        if local_support_policy not in {"proposal_union", "parent_taxonomy", "image_domain"}:
            raise ValueError("unknown local support policy")
        if (fusion_policy in {"local_open_vocabulary_likelihood_ratio", "local_missing_vocabulary_likelihood_ratio"}) != (local_support_policy == "image_domain"):
            raise ValueError("open-vocabulary local fusion requires explicit image_domain support")
        if local_support_policy == "image_domain" and (local_parent_taxonomy or recent_fine_support):
            raise ValueError("image-domain routing cannot inherit parent-only support")
        self.local_support_policy = local_support_policy
        self.local_parent_taxonomy = dict(local_parent_taxonomy or {})
        self.last_region_features: tuple[RegionLanguageFeature, ...] = ()
        self.last_region_class_evidence: tuple[RegionClassEvidence, ...] = ()
        self.feature_provenance = getattr(
            proposal_provider, "feature_provenance", None
        )
        self._routing_frames = 0
        self._routing_regions_seen = 0
        self._routing_regions_quality_accepted = 0
        self._routing_regions_with_candidate = 0
        self._routing_ambiguous_regions = 0
        self._routing_pixels = 0
        self._routing_pixels_by_label: dict[int, int] = {}
        self._routing_pixels_filled_from_unknown_by_label: dict[int, int] = {}
        self._routing_pixels_overwritten_by_source_label: dict[int, int] = {}
        self._routing_pixel_transitions: dict[tuple[int, int], int] = {}
        self._region_override_fresh_odds_frames = 0
        self._region_override_legacy_no_fresh_evidence_frames = 0

        target_names = tuple(
            str(name).strip().lower()
            for name in getattr(proposal_provider, "target_class_names", ())
        )
        target_ids = np.asarray(
            getattr(proposal_provider, "target_label_ids", ()), np.uint16
        ).reshape(-1)
        taxonomy_ratio_policy = self.fusion_policy in {
            "taxonomy_likelihood_ratio",
            "taxonomy_completion_likelihood_ratio",
            "local_taxonomy_completion_likelihood_ratio",
            "local_open_vocabulary_likelihood_ratio",
            "local_missing_vocabulary_likelihood_ratio",
        } or self.region_override_policy == "within_clip_odds"
        if (
            self.fusion_policy == "taxonomy_completion_likelihood_ratio"
            and not self.require_unique_region_winner
        ):
            raise ValueError(
                "taxonomy completion requires a unique region winner"
            )
        if taxonomy_ratio_policy and (
            not target_names or len(target_names) != len(target_ids)
        ):
            raise ValueError(
                "taxonomy likelihood-ratio fusion requires proposal target vocabulary"
            )
        if taxonomy_ratio_policy and not getattr(
            proposal_provider, "retain_region_class_scores", False
        ):
            raise ValueError(
                "taxonomy likelihood-ratio fusion requires retained region class scores"
            )
        if taxonomy_ratio_policy and not hasattr(
            structure_provider, "reachable_class_names"
        ):
            raise ValueError(
                "taxonomy likelihood-ratio fusion requires dense reachable taxonomy"
            )
        proposal_minimum_confidence = getattr(
            proposal_provider, "minimum_confidence", None
        )
        if taxonomy_ratio_policy and (
            proposal_minimum_confidence is None
            or not np.isfinite(proposal_minimum_confidence)
            or not 0.0 <= proposal_minimum_confidence <= 1.0
        ):
            raise ValueError(
                "taxonomy likelihood-ratio fusion requires proposal minimum confidence"
            )
        self.proposal_minimum_confidence = (
            float(proposal_minimum_confidence)
            if proposal_minimum_confidence is not None else None
        )
        self.target_class_names = target_names
        self.target_label_ids = target_ids
        structure_reachable = {
            str(name).strip().lower()
            for name in getattr(structure_provider, "reachable_class_names", ())
        }
        self.structure_reachable_class_names = tuple(
            name for name in target_names if name in structure_reachable
        )
        self.dense_missing_class_names = tuple(
            name for name in target_names if name not in structure_reachable
        )
        original_proposal_ids = {int(value) for value in self.proposal_label_ids}
        unknown_proposal_ids = original_proposal_ids - {
            int(value) for value in target_ids
        }
        if taxonomy_ratio_policy and unknown_proposal_ids:
            raise ValueError(
                "proposal allow-list contains IDs outside the target vocabulary"
            )
        dense_missing_ids = {
            int(label_id)
            for name, label_id in zip(target_names, target_ids)
            if name in self.dense_missing_class_names
        }
        if self.fusion_policy == "local_open_vocabulary_likelihood_ratio":
            # A query is not a closed-set structural label or a mandatory
            # proposal object. Every target competes in the SAME local CLIP
            # logit space, including classes already on the proposal allow-list.
            taxonomy_candidate_ids = {int(value) for value in target_ids}
        elif self.fusion_policy == "local_missing_vocabulary_likelihood_ratio":
            # Repair the missing vocabulary, including proposal-only classes,
            # without replacing the dense branch for classes it already has.
            # Competition logits still include ALL classes as alternatives.
            taxonomy_candidate_ids = dense_missing_ids
        elif self.fusion_policy in {"taxonomy_completion_likelihood_ratio", "local_taxonomy_completion_likelihood_ratio"}:
            # Completion is deliberately additive to the frozen legacy
            # proposal path. Only names unreachable by both existing branches
            # are candidates for the likelihood-ratio overlay.
            taxonomy_candidate_ids = dense_missing_ids - original_proposal_ids
        elif self.fusion_policy == "taxonomy_likelihood_ratio":
            taxonomy_candidate_ids = original_proposal_ids | dense_missing_ids
        else:
            taxonomy_candidate_ids = set()
        routable_ids = original_proposal_ids | taxonomy_candidate_ids
        self.proposal_routable_class_names = tuple(
            name
            for name, label_id in zip(target_names, target_ids)
            if int(label_id) in routable_ids
        )
        self._routable_class_indices = np.asarray(
            [
                index
                for index, label_id in enumerate(target_ids)
                if int(label_id) in taxonomy_candidate_ids
            ],
            np.int64,
        )
        self._routable_class_index_set = {
            int(index) for index in self._routable_class_indices
        }
        self._class_index_by_label = {
            int(label_id): int(index)
            for index, label_id in enumerate(target_ids)
        }
        self._proposal_override_class_indices = tuple(
            int(index)
            for index, label_id in enumerate(target_ids)
            if int(label_id) in original_proposal_ids
        )
        self.taxonomy_candidate_class_names = tuple(
            name
            for name, label_id in zip(target_names, target_ids)
            if int(label_id) in taxonomy_candidate_ids
        )
        if self.fusion_policy in {"local_taxonomy_completion_likelihood_ratio", "local_open_vocabulary_likelihood_ratio", "local_missing_vocabulary_likelihood_ratio"}:
            if not getattr(proposal_provider, "dense_local_completion", False):
                raise ValueError("local taxonomy completion requires local patch evidence")
        self._local_frames = 0
        self._local_pixels_by_label = {}
        self._local_gate_counts = {}
        self._parent_labels_by_candidate = {}
        if local_support_policy == "parent_taxonomy":
            name_to_id = dict(zip(self.target_class_names, self.target_label_ids))
            if set(self.local_parent_taxonomy) != set(self.taxonomy_candidate_class_names):
                raise ValueError("parent taxonomy must cover exactly the missing candidate classes")
            for name, parents in self.local_parent_taxonomy.items():
                if (not isinstance(parents, (list,tuple)) or not parents
                        or any(n not in self.structure_reachable_class_names for n in parents)):
                    raise ValueError("parent taxonomy must refer to dense reachable classes")
                parent_ids = [int(name_to_id[n]) for n in parents]
                if set(parent_ids) & set(int(x) for x in self.proposal_label_ids):
                    raise ValueError("semantic refinement must not use thing identities as parent support")
                self._parent_labels_by_candidate[int(name_to_id[name])] = parent_ids
        if require_complete_taxonomy:
            unreachable = [r['name'] for r in self.reachable_taxonomy()['classes'] if not r['hybrid_reachable']]
            if not self.target_class_names or unreachable:
                raise ValueError(f"incomplete semantic routing: {unreachable}")
        self.recent_fine_support = None
        if recent_fine_support is not None:
            if (self.fusion_policy != 'local_taxonomy_completion_likelihood_ratio'
                    or self.local_support_policy != 'parent_taxonomy'):
                raise ValueError('recent fine support requires local parent-taxonomy completion')
            from .semantic_abstention import RecentFineSupport
            self.recent_fine_support = RecentFineSupport(
                self._parent_labels_by_candidate, **recent_fine_support)

    def ownership_statistics(self) -> dict:
        method = getattr(self.proposal_provider, "ownership_statistics", None)
        if method is None:
            return {}
        return dict(method())

    def reachable_taxonomy(self) -> dict[str, object]:
        reachable = set(self.structure_reachable_class_names) | set(
            self.proposal_routable_class_names
        )
        structure_reachable = set(self.structure_reachable_class_names)
        proposal_routable = set(self.proposal_routable_class_names)
        local_candidates = (set(self.taxonomy_candidate_class_names) if self.fusion_policy in {
            "local_taxonomy_completion_likelihood_ratio", "local_open_vocabulary_likelihood_ratio", "local_missing_vocabulary_likelihood_ratio"
        } else set())
        return {
            "reachability_kind": "potential route, not recognition accuracy or observed coverage",
            "local_support_policy": self.local_support_policy,
            "target_class_names": list(self.target_class_names),
            "structure_reachable_class_names": list(
                self.structure_reachable_class_names
            ),
            "dense_missing_class_names": list(self.dense_missing_class_names),
            "proposal_routable_class_names": list(
                self.proposal_routable_class_names
            ),
            "taxonomy_candidate_class_names": list(
                self.taxonomy_candidate_class_names
            ),
            "hybrid_reachable_class_names": [
                name for name in self.target_class_names if name in reachable
            ],
            "classes": [
                {
                    "name": name,
                    "label_id": int(label_id),
                    "structure_reachable": name in structure_reachable,
                    "proposal_routable": name in proposal_routable,
                    "hybrid_reachable": name in reachable,
                    "local_dense_candidate": name in local_candidates,
                    "proposal_only": (name not in structure_reachable and name in proposal_routable
                                      and name not in local_candidates),
                    "mask_independent_local": (name in local_candidates and self.local_support_policy
                                               in {"parent_taxonomy", "image_domain"}),
                    "unrestricted_local_domain": name in local_candidates and self.local_support_policy == "image_domain",
                }
                for name, label_id in zip(
                    self.target_class_names, self.target_label_ids
                )
            ],
        }

    def routing_statistics(self) -> dict[str, object]:
        return {
            "fusion_policy": self.fusion_policy,
            "region_override_policy": self.region_override_policy,
            "region_override_fresh_odds_frames": int(
                self._region_override_fresh_odds_frames
            ),
            "region_override_legacy_no_fresh_evidence_frames": int(
                self._region_override_legacy_no_fresh_evidence_frames
            ),
            "region_override_candidate_label_ids": [
                int(self.target_label_ids[index])
                for index in self._proposal_override_class_indices
            ],
            "local_completion_frames": self._local_frames,
            "recent_fine_support": (dict(self.recent_fine_support.stats)
                                    if self.recent_fine_support is not None else None),
            "local_support_policy": self.local_support_policy,
            "local_parent_taxonomy": self.local_parent_taxonomy,
            "local_completion_pixels_by_label": dict(self._local_pixels_by_label),
            "local_gate_counts_by_label": self._local_gate_counts,
            "minimum_log_likelihood_ratio": self.minimum_log_likelihood_ratio,
            "require_unique_region_winner": self.require_unique_region_winner,
            "ambiguous_regions_rejected": self._routing_ambiguous_regions,
            "proposal_minimum_confidence": self.proposal_minimum_confidence,
            "likelihood_ratio_threshold": float(
                np.exp(self.minimum_log_likelihood_ratio)
            ),
            "frames": int(self._routing_frames),
            "regions_seen": int(self._routing_regions_seen),
            "regions_quality_accepted": int(
                self._routing_regions_quality_accepted
            ),
            "regions_quality_rejected": int(
                self._routing_regions_seen
                - self._routing_regions_quality_accepted
            ),
            "regions_with_routable_candidate": int(
                self._routing_regions_with_candidate
            ),
            "regions_with_non_routable_candidate": int(
                self._routing_regions_quality_accepted
                - self._routing_regions_with_candidate
            ),
            "pixels_routed": int(self._routing_pixels),
            "pixels_routed_by_label_id": {
                str(label_id): int(count)
                for label_id, count in sorted(self._routing_pixels_by_label.items())
            },
            "pixels_filled_from_unknown_by_label_id": {
                str(label_id): int(count)
                for label_id, count in sorted(
                    self._routing_pixels_filled_from_unknown_by_label.items()
                )
            },
            "pixels_overwritten_by_source_label_id": {
                str(label_id): int(count)
                for label_id, count in sorted(
                    self._routing_pixels_overwritten_by_source_label.items()
                )
            },
            "pixel_transitions": {
                f"{source_id}->{target_id}": int(count)
                for (source_id, target_id), count in sorted(
                    self._routing_pixel_transitions.items()
                )
            },
            "unknown_base_reference_policy": (
                "strongest non-candidate target-vocabulary OpenCLIP logit"
            ),
            "score_interpretation": (
                "OpenCLIP logit differences and odds threshold; not a claim of "
                "calibrated posterior probabilities"
            ),
            "taxonomy": self.reachable_taxonomy(),
        }

    def _taxonomy_likelihood_ratio_fusion(
        self,
        base: SemanticPrediction,
        evidence: Sequence[RegionClassEvidence],
        *,
        routable_class_indices: Optional[Sequence[int]] = None,
    ) -> SemanticPrediction:
        if routable_class_indices is None:
            routable_index_set = self._routable_class_index_set
        else:
            routable_indices = np.asarray(
                tuple(routable_class_indices), np.int64
            ).reshape(-1)
            if np.any(routable_indices < 0) or np.any(
                routable_indices >= len(self.target_label_ids)
            ):
                raise ValueError("routable class index is outside target vocabulary")
            routable_index_set = frozenset(int(index) for index in routable_indices)
        labels = np.asarray(base.labels).copy()
        confidence = np.asarray(base.confidence, np.float32).copy()
        base_labels = np.asarray(base.labels)
        shape = labels.shape
        # Scalars below are computed as Python doubles. Retain the same
        # precision so rounding cannot make overlap ties depend on input order.
        best_log_ratio = np.full(shape, -np.inf, np.float64)
        best_quality = np.full(shape, -np.inf, np.float64)
        best_entity = np.full(shape, np.iinfo(np.int64).max, np.int64)
        selected_labels = labels.copy()
        selected_confidence = confidence.copy()

        self._routing_frames += 1
        self._routing_regions_seen += len(evidence)
        for region in evidence:
            logits = np.asarray(region.class_logits, np.float32).reshape(-1)
            if logits.shape != self.target_label_ids.shape or not np.all(
                np.isfinite(logits)
            ):
                raise ValueError("region class logits do not match target vocabulary")
            mask = np.asarray(region.mask, bool)
            if mask.shape != shape:
                raise ValueError("region evidence mask and dense prediction shapes differ")
            if (
                int(region.entity_id) <= 0
                or not np.isfinite(region.proposal_quality)
                or not np.isfinite(region.quality_adjusted_confidence)
                or region.proposal_quality < 0.0
                or region.quality_adjusted_confidence < 0.0
            ):
                raise ValueError("invalid region routing metadata")
            if (
                not region.passes_quality_gate
                or region.quality_adjusted_confidence
                < self.proposal_minimum_confidence
                or not np.any(mask)
            ):
                continue
            self._routing_regions_quality_accepted += 1
            if not routable_index_set:
                continue
            candidate_index = int(np.argmax(logits))
            if candidate_index not in routable_index_set:
                continue
            candidate_label = int(self.target_label_ids[candidate_index])
            candidate_logit = float(logits[candidate_index])
            self._routing_regions_with_candidate += 1
            alternatives = np.delete(logits, candidate_index)
            if self.require_unique_region_winner and (
                not len(alternatives)
                or candidate_logit - float(np.max(alternatives))
                < self.minimum_log_likelihood_ratio
            ):
                # Beating one dense label is insufficient when another CLIP
                # explanation is almost equally likely. Use the same frozen
                # odds threshold against the strongest alternative as well.
                self._routing_ambiguous_regions += 1
                continue

            for base_label in np.unique(base_labels[mask]):
                base_label = int(base_label)
                base_index = self._class_index_by_label.get(base_label)
                if base_index is None:
                    alternatives = np.delete(logits, candidate_index)
                    if not len(alternatives):
                        continue
                    reference_logit = float(np.max(alternatives))
                else:
                    reference_logit = float(logits[base_index])
                log_ratio = candidate_logit - reference_logit
                if log_ratio < self.minimum_log_likelihood_ratio:
                    continue
                eligible = mask & (base_labels == base_label)
                quality = float(region.quality_adjusted_confidence)
                entity_id = int(region.entity_id)
                better = eligible & (
                    (log_ratio > best_log_ratio)
                    | (
                        (log_ratio == best_log_ratio)
                        & (
                            (quality > best_quality)
                            | (
                                (quality == best_quality)
                                & (entity_id < best_entity)
                            )
                        )
                    )
                )
                selected_labels[better] = candidate_label
                selected_confidence[better] = quality
                best_log_ratio[better] = log_ratio
                best_quality[better] = quality
                best_entity[better] = entity_id

        routed = best_entity != np.iinfo(np.int64).max
        routed_pixels = int(np.count_nonzero(routed))
        self._routing_pixels += routed_pixels
        if routed_pixels:
            routed_labels, counts = np.unique(selected_labels[routed], return_counts=True)
            for label_id, count in zip(routed_labels, counts):
                key = int(label_id)
                self._routing_pixels_by_label[key] = (
                    self._routing_pixels_by_label.get(key, 0) + int(count)
                )
            source_labels = base_labels[routed]
            target_labels = selected_labels[routed]
            filled = source_labels == 0
            if np.any(filled):
                fill_labels, fill_counts = np.unique(
                    target_labels[filled], return_counts=True
                )
                for label_id, count in zip(fill_labels, fill_counts):
                    key = int(label_id)
                    self._routing_pixels_filled_from_unknown_by_label[key] = (
                        self._routing_pixels_filled_from_unknown_by_label.get(key, 0)
                        + int(count)
                    )
            overwritten = source_labels != 0
            if np.any(overwritten):
                source_ids, source_counts = np.unique(
                    source_labels[overwritten], return_counts=True
                )
                for label_id, count in zip(source_ids, source_counts):
                    key = int(label_id)
                    self._routing_pixels_overwritten_by_source_label[key] = (
                        self._routing_pixels_overwritten_by_source_label.get(key, 0)
                        + int(count)
                    )
            transitions, transition_counts = np.unique(
                np.stack((source_labels, target_labels), axis=1),
                axis=0,
                return_counts=True,
            )
            for (source_id, target_id), count in zip(
                transitions, transition_counts
            ):
                key = (int(source_id), int(target_id))
                self._routing_pixel_transitions[key] = (
                    self._routing_pixel_transitions.get(key, 0) + int(count)
                )
        return SemanticPrediction(selected_labels, selected_confidence)

    def _legacy_confidence_margin_fusion(
        self,
        base: SemanticPrediction,
        proposal: SemanticPrediction,
    ) -> SemanticPrediction:
        labels = np.asarray(base.labels).copy()
        confidence = np.asarray(base.confidence, np.float32).copy()
        allowed = np.isin(proposal.labels, self.proposal_label_ids)
        update = allowed & (proposal.confidence >= confidence + self.override_margin)
        update |= allowed & (labels == 0) & (proposal.confidence > 0.0)
        labels[update] = proposal.labels[update]
        confidence[update] = proposal.confidence[update]
        return SemanticPrediction(labels, confidence)

    def _local_completion(self, base, evidence):
        if evidence is None:
            return base
        indices = np.asarray(evidence.class_indices)
        probability = np.asarray(evidence.confidence)
        gap = np.asarray(evidence.top2_logit_gap)
        quality = np.asarray(evidence.proposal_quality)
        shape = base.labels.shape
        if any(a.shape != shape for a in (indices, probability, gap, quality)):
            raise ValueError("local completion must align with the current image")
        if (not np.issubdtype(indices.dtype, np.integer) or np.any(indices < 0)
                or np.any(indices >= len(self.target_label_ids))
                or not all(np.all(np.isfinite(a)) for a in (probability, gap, quality))
                or np.any(probability < 0) or np.any(probability > 1)
                or np.any(quality < 0) or np.any(quality > 1) or np.any(gap < 0)):
            raise ValueError("invalid local completion evidence")
        if self.local_support_policy == "parent_taxonomy":
            support = np.zeros(shape, np.float32)
            candidate_labels = self.target_label_ids[indices]
            for candidate, parents in self._parent_labels_by_candidate.items():
                allowed = (candidate_labels == candidate) & np.isin(base.labels, parents)
                support[allowed] = base.confidence[allowed]
        elif self.local_support_policy == "image_domain":
            # Local evidence already spans the current image, even with zero
            # proposal masks. Do not compare unrelated model softmax values,
            # or let a closed-set prediction veto an open-vocabulary class.
            support = np.ones(shape, np.float32)
        else:
            support = quality
        score = probability * support
        candidate = np.isin(indices, self._routable_class_indices)
        confident = candidate & (probability >= self.proposal_minimum_confidence)
        separated = confident & (gap >= self.minimum_log_likelihood_ratio)
        if self.local_support_policy == "image_domain" and self.require_unique_region_winner:
            separated &= gap > 0
        supported = separated & (support > 0) & (score >= self.proposal_minimum_confidence)
        eligible = supported.copy()
        if self.local_support_policy != "image_domain":
            eligible &= ~np.isin(base.labels, self.proposal_label_ids)
        # Compact cumulative diagnostics: class cannot be routed vs confidence,
        # support or protected-label rejection. No GT or embeddings are stored.
        for stage, mask in (("raw_winner", np.ones(shape, bool)), ("candidate", candidate),
                            ("confidence", confident), ("likelihood_ratio", separated),
                            ("support", supported), ("accepted", eligible)):
            counts = self._local_gate_counts.setdefault(stage, {})
            for index, count in zip(*np.unique(indices[mask], return_counts=True)):
                key = str(int(self.target_label_ids[index]))
                counts[key] = counts.get(key, 0) + int(count)
        labels = np.asarray(base.labels).copy()
        confidence = np.asarray(base.confidence).copy()
        labels[eligible] = self.target_label_ids[indices[eligible]]
        confidence[eligible] = score[eligible]
        self._local_frames += 1
        for label, count in zip(*np.unique(labels[eligible], return_counts=True)):
            key = str(int(label))
            self._local_pixels_by_label[key] = self._local_pixels_by_label.get(key, 0) + int(count)
        return SemanticPrediction(labels, confidence)

    def predict(self, frame: SemanticFrame) -> SemanticPrediction:
        self.last_region_features = ()
        self.last_region_class_evidence = ()
        base = self.structure_provider.predict(frame)
        proposal = self.proposal_provider.predict(frame)
        self.last_region_features = tuple(
            getattr(self.proposal_provider, "last_region_features", ())
        )
        self.last_region_class_evidence = tuple(
            getattr(self.proposal_provider, "last_region_class_evidence", ())
        )
        if self.fusion_policy == "taxonomy_likelihood_ratio":
            return self._taxonomy_likelihood_ratio_fusion(
                base, self.last_region_class_evidence
            )
        if self.region_override_policy == "within_clip_odds":
            if self.last_region_class_evidence:
                self._region_override_fresh_odds_frames += 1
                region_override = self._taxonomy_likelihood_ratio_fusion(
                    base,
                    self.last_region_class_evidence,
                    routable_class_indices=self._proposal_override_class_indices,
                )
            else:
                # A provider may expose proposal labels/confidence without a
                # retained current-frame CLIP logit vector. Preserve its legacy
                # output rule rather than silently dropping those labels or
                # pretending that confidence is a calibrated CLIP logit.
                self._region_override_legacy_no_fresh_evidence_frames += 1
                region_override = self._legacy_confidence_margin_fusion(
                    base, proposal
                )
        else:
            region_override = self._legacy_confidence_margin_fusion(base, proposal)
        if self.fusion_policy in {"local_taxonomy_completion_likelihood_ratio", "local_open_vocabulary_likelihood_ratio", "local_missing_vocabulary_likelihood_ratio"}:
            evidence = getattr(self.proposal_provider, "last_local_class_evidence", None)
            result = self._local_completion(region_override, evidence)
            if self.recent_fine_support is not None:
                result = self.recent_fine_support.apply(frame, result, fresh=evidence is not None)
            return result
        if self.fusion_policy == "taxonomy_completion_likelihood_ratio":
            return self._taxonomy_likelihood_ratio_fusion(
                region_override, self.last_region_class_evidence
            )
        return region_override
