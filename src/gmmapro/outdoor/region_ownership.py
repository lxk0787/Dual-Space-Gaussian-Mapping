"""Category-free, deterministic support ownership for proposal semantics.

Ownership is a temporary semantic-pooling view.  The input proposal masks are
never modified and remain the source of tracking/geometry evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class RegionOwnershipResult:
    """Exclusive masks aligned with the caller's input mask order."""

    owned_masks: np.ndarray
    retained_indices: np.ndarray
    original_pixel_counts: np.ndarray
    owned_pixel_counts: np.ndarray
    dropped_empty_count: int

    def stats(self) -> dict:
        """Return small JSON-compatible aggregate counters for run manifests."""

        original = int(self.original_pixel_counts.sum(dtype=np.int64))
        owned = int(self.owned_pixel_counts.sum(dtype=np.int64))
        return {
            "selected_mask_count": int(len(self.owned_masks)),
            "retained_mask_count": int(len(self.retained_indices)),
            "original_pixels": original,
            "owned_pixels": owned,
            "overlap_pixels_removed": original - owned,
            "dropped_empty_masks": int(self.dropped_empty_count),
        }


def assign_exclusive_region_support(
    masks: np.ndarray,
    source_ids: Sequence[int],
) -> RegionOwnershipResult:
    """Assign each covered pixel to exactly one selected proposal.

    Smaller masks claim pixels first.  Equal-area masks are ordered by their
    stable original proposal index, never by category, class confidence, or
    proposal score.  Output masks stay aligned with the input rows, making the
    result invariant to input permutation when paired with ``source_ids``.
    Empty owned masks are reported, not given invented fallback support.
    """

    array = np.asarray(masks)
    if array.ndim != 3 or array.dtype != np.bool_:
        raise ValueError("region masks must be a boolean N x H x W array")
    ids = np.asarray(source_ids)
    if ids.ndim != 1 or len(ids) != len(array):
        raise ValueError("source IDs must be a one-dimensional array aligned with masks")
    if len(ids) and not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("source IDs must be integers")
    ids = ids.astype(np.int64, copy=False)
    if np.any(ids < 0) or len(np.unique(ids)) != len(ids):
        raise ValueError("source IDs must be unique non-negative integers")

    if array.shape[1] <= 0 or array.shape[2] <= 0:
        raise ValueError("region masks must have positive spatial dimensions")
    original_counts = array.reshape(
        len(array), array.shape[1] * array.shape[2]
    ).sum(axis=1, dtype=np.int64)
    owned = np.zeros_like(array, dtype=bool)
    claimed = np.zeros(array.shape[1:], dtype=bool)
    priority = sorted(
        range(len(array)),
        key=lambda index: (int(original_counts[index]), int(ids[index])),
    )
    for index in priority:
        support = array[index] & ~claimed
        owned[index] = support
        claimed |= support

    owned_counts = owned.reshape(
        len(owned), owned.shape[1] * owned.shape[2]
    ).sum(axis=1, dtype=np.int64)
    retained = np.flatnonzero(owned_counts > 0).astype(np.int64, copy=False)
    return RegionOwnershipResult(
        owned_masks=owned,
        retained_indices=retained,
        original_pixel_counts=original_counts,
        owned_pixel_counts=owned_counts,
        dropped_empty_count=int(len(owned) - len(retained)),
    )
