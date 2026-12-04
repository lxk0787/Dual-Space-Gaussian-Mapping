"""Boundary-only soft assignment on a local GMMap component adjacency."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class SoftBoundaryConfig:
    erosion_radius_px: int = 1
    boundary_band_px: int = 3
    depth_jump_m: float = 0.04
    low_support: float = 0.25


def soft_boundary_assignment(
    labels, depth_m, support, historical_labels=None, component_map=None,
    config=SoftBoundaryConfig(),
):
    """Return immutable seeds and top-2 boundary assignments.

    CropFormer eroded interiors are seeds.  Depth jumps and low occupied-GMM
    support define the boundary band.  Within that band, labels propagate only
    between pixels sharing a native Gaussian component; historical expansion
    is admitted only where the depth-consistent projected track is present.
    """
    labels = np.asarray(labels, dtype=np.int32)
    depth = np.asarray(depth_m, dtype=np.float32)
    support = np.asarray(support, dtype=np.float32)
    if depth.shape != labels.shape or support.shape != labels.shape:
        raise ValueError("soft-boundary inputs differ in shape")
    components = (
        np.asarray(component_map, dtype=np.int64)
        if component_map is not None else np.arange(labels.size).reshape(labels.shape)
    )
    if components.shape != labels.shape:
        raise ValueError("component map differs in shape")
    boundary = np.zeros(labels.shape, bool)
    label_h = labels[:, 1:] != labels[:, :-1]
    label_v = labels[1:] != labels[:-1]
    boundary[:, 1:] |= label_h; boundary[:, :-1] |= label_h
    boundary[1:] |= label_v; boundary[:-1] |= label_v
    jump_h = np.abs(depth[:, 1:] - depth[:, :-1]) > config.depth_jump_m
    jump_v = np.abs(depth[1:] - depth[:-1]) > config.depth_jump_m
    boundary[:, 1:] |= jump_h; boundary[:, :-1] |= jump_h
    boundary[1:] |= jump_v; boundary[:-1] |= jump_v
    boundary |= support < config.low_support
    if config.boundary_band_px > 0:
        boundary = ndimage.binary_dilation(boundary, iterations=config.boundary_band_px)

    seeds = np.zeros_like(labels)
    for label in sorted(int(value) for value in np.unique(labels) if int(value)):
        mask = labels == label
        eroded = ndimage.binary_erosion(
            mask, iterations=config.erosion_radius_px, border_value=0
        ) if config.erosion_radius_px else mask
        seeds[eroded] = label

    top2 = np.zeros(labels.shape + (2,), dtype=np.int32)
    weights = np.zeros(labels.shape + (2,), dtype=np.float32)
    top2[..., 0] = labels
    weights[..., 0] = (~boundary).astype(np.float32)
    historical = (
        np.asarray(historical_labels, dtype=np.int32)
        if historical_labels is not None else np.zeros_like(labels)
    )
    for component_id in sorted(int(value) for value in np.unique(components[boundary])):
        if component_id == 0:
            continue
        pixels = boundary & (components == component_id)
        neighborhood = ndimage.binary_dilation(pixels, iterations=1)
        candidates, counts = np.unique(seeds[neighborhood & (seeds > 0)], return_counts=True)
        votes = {int(label): float(count) for label, count in zip(candidates, counts)}
        for label, count in zip(*np.unique(historical[pixels & (historical > 0)], return_counts=True)):
            # Historical evidence is already depth-consistent by construction.
            votes[int(label)] = votes.get(int(label), 0.0) + float(count)
        ranked = sorted(votes.items(), key=lambda item: (-item[1], item[0]))[:2]
        if not ranked:
            continue
        total = sum(value for _, value in ranked)
        indices = np.nonzero(pixels)
        for rank, (label, value) in enumerate(ranked):
            top2[indices[0], indices[1], rank] = label
            weights[indices[0], indices[1], rank] = value / total
    return seeds, top2, weights, boundary
