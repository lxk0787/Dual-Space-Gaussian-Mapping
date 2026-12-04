"""Auditable overlapping proposal contract for real-time outdoor mapping.

The contract preserves overlapping 2-D hypotheses until they are lifted into
a local 3-D proposal graph.  It does not repeat the SAM2 diagnostic's
irreversible conversion to one uint16 entity ID per pixel.  Source categories
are retained only for audit/filtering and are not an identity or semantic
feature consumed by the causal tracker.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional, Tuple

import cv2
import numpy as np

from .mask_refinement import pack_binary_masks, unpack_binary_masks


@dataclass(frozen=True)
class OutdoorProposalConfig:
    minimum_score: float = 0.30
    minimum_area: int = 32
    maximum_area_fraction: float = 0.50
    duplicate_iou: float = 0.90
    interior_erosion_pixels: int = 2
    boundary_width_pixels: int = 3

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_score <= 1.0:
            raise ValueError("invalid proposal score")
        if self.minimum_area <= 0:
            raise ValueError("minimum proposal area must be positive")
        if not 0.0 < self.maximum_area_fraction <= 1.0:
            raise ValueError("invalid maximum proposal area")
        if not 0.0 <= self.duplicate_iou <= 1.0:
            raise ValueError("invalid proposal duplicate IoU")
        if self.interior_erosion_pixels < 0 or self.boundary_width_pixels < 0:
            raise ValueError("proposal morphology widths cannot be negative")


@dataclass(frozen=True)
class OutdoorProposalFrame:
    masks: np.ndarray
    scores: np.ndarray
    boxes_xyxy: np.ndarray
    source_categories: np.ndarray
    source: str

    def __post_init__(self) -> None:
        masks = np.asarray(self.masks)
        scores = np.asarray(self.scores).reshape(-1)
        boxes = np.asarray(self.boxes_xyxy)
        categories = np.asarray(self.source_categories).reshape(-1)
        if masks.ndim != 3:
            raise ValueError("proposal masks must have shape N x H x W")
        if boxes.shape != (len(masks), 4):
            raise ValueError("proposal boxes must have shape N x 4")
        if len(scores) != len(masks) or len(categories) != len(masks):
            raise ValueError("proposal arrays differ in length")
        if not np.all(np.isfinite(scores)) or np.any(scores < 0.0):
            raise ValueError("proposal scores must be finite and non-negative")
        if not self.source:
            raise ValueError("proposal source must be recorded")

    def interior_and_boundary(
        self, config: OutdoorProposalConfig
    ) -> Tuple[np.ndarray, np.ndarray]:
        masks = np.asarray(self.masks, bool)
        interiors = np.empty_like(masks)
        boundaries = np.empty_like(masks)
        erosion = config.interior_erosion_pixels
        boundary = config.boundary_width_pixels
        erosion_kernel = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * erosion + 1, 2 * erosion + 1)
            )
            if erosion
            else None
        )
        boundary_kernel = (
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * boundary + 1, 2 * boundary + 1)
            )
            if boundary
            else None
        )
        for index, mask in enumerate(masks):
            raw = mask.astype(np.uint8)
            interior = (
                cv2.erode(raw, erosion_kernel).astype(bool)
                if erosion_kernel is not None
                else mask.copy()
            )
            if boundary_kernel is None:
                band = mask & ~interior
            else:
                dilated = cv2.dilate(raw, boundary_kernel).astype(bool)
                eroded = cv2.erode(raw, boundary_kernel).astype(bool)
                band = dilated & ~eroded
            interiors[index] = interior
            boundaries[index] = band
        return interiors, boundaries


@dataclass(frozen=True)
class LiftedOutdoorProposal:
    """Exact row-major spatial lift of one cached 2-D proposal."""

    entity_id: int
    points_world: np.ndarray
    mask_pixels_rc: Optional[np.ndarray]
    mask_flat_indices: np.ndarray
    area: int


def lift_proposal_masks_to_world(
    masks: np.ndarray,
    depth_valid: np.ndarray,
    world_points: np.ndarray,
    *,
    maximum_mask_pixels: int,
    include_mask_pixels: bool,
) -> Tuple[LiftedOutdoorProposal, ...]:
    """Batch the exact legacy per-mask spatial lift without changing order.

    ``np.nonzero`` over ``N x (H*W)`` emits mask-major, row-major indices.
    Slicing those groups therefore exactly matches both ``world[mask & valid]``
    and ``column_stack(nonzero(mask))`` from the reference loop, including the
    deterministic ``linspace`` pixel budget.
    """

    masks = np.asarray(masks, bool)
    depth_valid = np.asarray(depth_valid, bool)
    world_points = np.asarray(world_points)
    if masks.ndim != 3:
        raise ValueError("proposal masks must have shape N x H x W")
    if depth_valid.shape != masks.shape[1:]:
        raise ValueError("depth validity and proposal masks must align")
    if world_points.shape != (*depth_valid.shape, 3):
        raise ValueError("world points and depth validity must align")
    if maximum_mask_pixels <= 0:
        raise ValueError("proposal mask pixel budget must be positive")
    count, height, width = masks.shape
    if count == 0:
        return ()
    mask_indices, flat_indices = np.nonzero(masks.reshape(count, -1))
    areas = np.bincount(mask_indices, minlength=count).astype(np.int64, copy=False)
    offsets = np.r_[0, np.cumsum(areas, dtype=np.int64)]
    valid_flat = depth_valid.reshape(-1)
    world_flat = world_points.reshape(-1, 3)
    output = []
    for mask_index in range(count):
        indices = flat_indices[offsets[mask_index] : offsets[mask_index + 1]]
        valid_indices = indices[valid_flat[indices]]
        if not len(valid_indices):
            continue
        pixels = None
        if include_mask_pixels:
            pixels = np.column_stack(
                (indices // width, indices % width)
            ).astype(np.float32)
            if len(pixels) > maximum_mask_pixels:
                selected = np.linspace(
                    0, len(pixels) - 1, maximum_mask_pixels, dtype=np.int64
                )
                pixels = pixels[selected]
        output.append(
            LiftedOutdoorProposal(
                entity_id=mask_index + 1,
                points_world=world_flat[valid_indices],
                mask_pixels_rc=pixels,
                mask_flat_indices=indices,
                area=int(areas[mask_index]),
            )
        )
    return tuple(output)


def rasterize_stable_proposal_entities(
    proposals: Tuple[LiftedOutdoorProposal, ...],
    local_to_track: Mapping[int, int],
    image_shape: Tuple[int, int],
) -> np.ndarray:
    """Apply the legacy small-mask-first overlap rule from cached indices."""

    height, width = (int(value) for value in image_shape)
    if height <= 0 or width <= 0:
        raise ValueError("entity raster shape must be positive")
    output = np.zeros(height * width, np.int64)
    for proposal in sorted(
        proposals, key=lambda item: (item.area, item.entity_id - 1)
    ):
        track_id = local_to_track.get(proposal.entity_id)
        if track_id is None:
            continue
        indices = np.asarray(proposal.mask_flat_indices, np.int64)
        if np.any(indices < 0) or np.any(indices >= len(output)):
            raise ValueError("proposal indices exceed entity raster")
        vacant = output[indices] == 0
        output[indices[vacant]] = int(track_id)
    return output.reshape(height, width)


def select_overlapping_proposals(
    masks: np.ndarray,
    scores: np.ndarray,
    boxes_xyxy: np.ndarray,
    source_categories: Optional[np.ndarray],
    config: OutdoorProposalConfig,
    *,
    source: str,
) -> OutdoorProposalFrame:
    """Filter exact/near duplicates while retaining legitimate overlap."""

    masks = np.asarray(masks, bool)
    scores = np.asarray(scores, np.float32).reshape(-1)
    boxes = np.asarray(boxes_xyxy, np.float32).reshape(-1, 4)
    categories = (
        np.full(len(masks), -1, np.int16)
        if source_categories is None
        else np.asarray(source_categories, np.int16).reshape(-1)
    )
    OutdoorProposalFrame(masks, scores, boxes, categories, source)
    if not len(masks):
        return OutdoorProposalFrame(masks, scores, boxes, categories, source)
    areas = masks.reshape(len(masks), -1).sum(axis=1)
    valid = (
        (scores >= config.minimum_score)
        & (areas >= config.minimum_area)
        & (areas <= config.maximum_area_fraction * masks.shape[1] * masks.shape[2])
    )
    order = sorted(
        np.flatnonzero(valid).tolist(),
        key=lambda index: (-float(scores[index]), -int(areas[index]), int(index)),
    )
    retained = []
    for index in order:
        duplicate = False
        for previous in retained:
            intersection = int(np.count_nonzero(masks[index] & masks[previous]))
            union = int(areas[index] + areas[previous] - intersection)
            if intersection / max(union, 1) >= config.duplicate_iou:
                duplicate = True
                break
        if not duplicate:
            retained.append(index)
    selected = np.asarray(retained, np.int64)
    return OutdoorProposalFrame(
        masks[selected], scores[selected], boxes[selected], categories[selected], source
    )


def findanything_official_nms(
    boxes_xyxy: np.ndarray, threshold: float = 0.7
) -> np.ndarray:
    """Reproduce FindAnything's released score=1 OpenCV box NMS."""

    boxes = np.asarray(boxes_xyxy, np.int64).reshape(-1, 4)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("invalid NMS threshold")
    if not len(boxes):
        return np.empty(0, np.int64)
    xywh = [
        [int(x0), int(y0), max(int(x1 - x0), 0), max(int(y1 - y0), 0)]
        for x0, y0, x1, y1 in boxes
    ]
    selected = cv2.dnn.NMSBoxes(xywh, [1.0] * len(xywh), 0.5, threshold)
    return np.asarray(selected, np.int64).reshape(-1)


def save_proposal_frame(path: Path, frame: OutdoorProposalFrame) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    packed, shape = pack_binary_masks(np.asarray(frame.masks, bool))
    np.savez_compressed(
        path,
        packed_masks=packed,
        mask_shape=shape,
        scores=np.asarray(frame.scores, np.float32),
        boxes_xyxy=np.asarray(frame.boxes_xyxy, np.float32),
        source_categories=np.asarray(frame.source_categories, np.int16),
        source=np.asarray(frame.source),
        schema_version=np.asarray(1, np.uint16),
    )
    return path.stat().st_size


def load_proposal_frame(
    path: Path, image_shape: Optional[Tuple[int, int]] = None,
) -> OutdoorProposalFrame:
    with np.load(Path(path), allow_pickle=False) as payload:
        if int(payload["schema_version"]) != 1:
            raise ValueError("unsupported outdoor proposal schema")
        frame = OutdoorProposalFrame(
            unpack_binary_masks(payload["packed_masks"], payload["mask_shape"]),
            np.asarray(payload["scores"], np.float32),
            np.asarray(payload["boxes_xyxy"], np.float32),
            np.asarray(payload["source_categories"], np.int16),
            str(np.asarray(payload["source"]).item()),
        )
    if image_shape is None or tuple(frame.masks.shape[1:]) == tuple(image_shape):
        return frame
    target_height, target_width = (int(value) for value in image_shape)
    if target_height <= 0 or target_width <= 0:
        raise ValueError("proposal target image shape must be positive")
    source_height, source_width = frame.masks.shape[1:]
    masks = np.empty((len(frame.masks), target_height, target_width), bool)
    for index, mask in enumerate(frame.masks):
        masks[index] = cv2.resize(
            mask.astype(np.uint8),
            (target_width, target_height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    boxes = np.asarray(frame.boxes_xyxy, np.float32).copy()
    boxes[:, (0, 2)] *= target_width / source_width
    boxes[:, (1, 3)] *= target_height / source_height
    return OutdoorProposalFrame(
        masks,
        frame.scores,
        boxes,
        frame.source_categories,
        (
            f"{frame.source} [deterministic mask restoration "
            f"{source_height}x{source_width}->{target_height}x{target_width}]"
        ),
    )
