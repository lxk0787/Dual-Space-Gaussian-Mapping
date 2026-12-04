"""Fine-preserving current-frame proposals from a prior GMMap projection.

The operation is deliberately weaker than tracking: a projected instance may
partition a current category-agnostic entity, but its identity is never copied
to the resulting proposal.  The ordinary online association stage must decide
the identity of every returned part again.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class PriorRefinementConfig:
    """Conservative, deterministic prior-projection partition settings."""

    minimum_prior_coverage: float = 0.80
    maximum_prior_to_current_area_ratio: float = 1.20
    minimum_part_pixels: int = 100
    minimum_distinct_prior_parts: int = 1

    def __post_init__(self) -> None:
        if not 0.0 <= self.minimum_prior_coverage <= 1.0:
            raise ValueError("minimum_prior_coverage must be in [0, 1]")
        if self.maximum_prior_to_current_area_ratio <= 0.0:
            raise ValueError(
                "maximum_prior_to_current_area_ratio must be positive"
            )
        if self.minimum_part_pixels <= 0:
            raise ValueError("minimum_part_pixels must be positive")
        if self.minimum_distinct_prior_parts <= 0:
            raise ValueError("minimum_distinct_prior_parts must be positive")


@dataclass(frozen=True)
class RefinedEntityMask:
    """One proposal part; ``prior_instance_id`` is audit metadata only."""

    source_index: int
    mask: np.ndarray
    prior_instance_id: Optional[int]
    operation: str


@dataclass(frozen=True)
class PriorRefinementResult:
    entities: Tuple[RefinedEntityMask, ...]
    statistics: dict


def refine_masks_with_prior_projection(
    current_masks: Sequence[np.ndarray],
    prior_labels: np.ndarray,
    config: PriorRefinementConfig,
) -> PriorRefinementResult:
    """Partition current proposals using well-covered smaller prior supports.

    This follows the fine-preserving ordering used by FindAnything: current
    proposals and visible prior regions are processed from small to large, and
    an assignable-pixel mask makes the output mutually exclusive.  A prior is
    admitted only when most of its own visible support lies inside the current
    proposal and it is not substantially larger than that proposal.

    Tiny residuals are joined to the largest accepted part.  Consequently no
    input pixel is dropped, and a one-part result is exactly the original
    proposal rather than a disguised identity assignment.
    """

    prior = np.asarray(prior_labels)
    if prior.ndim != 2:
        raise ValueError("prior_labels must be a two-dimensional label image")
    masks = [np.asarray(mask, dtype=bool) for mask in current_masks]
    if any(mask.shape != prior.shape for mask in masks):
        raise ValueError("all current masks must match prior_labels")

    prior_ids, prior_counts = np.unique(prior[prior > 0], return_counts=True)
    prior_areas = {
        int(instance_id): int(area)
        for instance_id, area in zip(prior_ids, prior_counts)
    }
    ordered_current = sorted(
        range(len(masks)), key=lambda index: (int(np.count_nonzero(masks[index])), index)
    )
    assignable = np.ones(prior.shape, dtype=bool)
    output = []
    admitted_prior_parts = 0
    split_entities = 0
    tiny_residual_pixels = 0
    rejected_insufficient_prior_parts = 0

    for source_index in ordered_current:
        available = masks[source_index] & assignable
        current_area = int(np.count_nonzero(available))
        if current_area == 0:
            continue
        candidates = []
        for instance_id in np.unique(prior[available]):
            instance_id = int(instance_id)
            if instance_id <= 0:
                continue
            prior_area = prior_areas[instance_id]
            if prior_area >= (
                config.maximum_prior_to_current_area_ratio * current_area
            ):
                continue
            overlap = int(np.count_nonzero(available & (prior == instance_id)))
            if overlap < config.minimum_part_pixels:
                continue
            if overlap / prior_area < config.minimum_prior_coverage:
                continue
            candidates.append((prior_area, instance_id, overlap))
        candidates.sort(key=lambda item: (item[0], item[1]))

        if len(candidates) < config.minimum_distinct_prior_parts:
            if candidates:
                rejected_insufficient_prior_parts += 1
            candidates = []

        parts = []
        remaining = available.copy()
        for _, instance_id, _ in candidates:
            part = remaining & (prior == instance_id)
            if np.count_nonzero(part) < config.minimum_part_pixels:
                continue
            parts.append([part, instance_id, "prior-partition"])
            remaining[part] = False

        remaining_count = int(np.count_nonzero(remaining))
        if parts and remaining_count:
            if remaining_count >= config.minimum_part_pixels:
                parts.append([remaining, None, "current-residual"])
            else:
                largest = min(
                    range(len(parts)),
                    key=lambda index: (
                        -int(np.count_nonzero(parts[index][0])),
                        int(parts[index][1]),
                    ),
                )
                parts[largest][0] = parts[largest][0] | remaining
                tiny_residual_pixels += remaining_count
        if not parts:
            parts = [[available, None, "unchanged"]]

        # A single accepted part with no separate residual carries no useful
        # partition and must be indistinguishable from the current proposal.
        if len(parts) == 1:
            parts = [[available, None, "unchanged"]]
        else:
            split_entities += 1
            admitted_prior_parts += sum(part[1] is not None for part in parts)

        for mask, instance_id, operation in parts:
            mask = np.asarray(mask, dtype=bool)
            output.append(
                RefinedEntityMask(
                    source_index=source_index,
                    mask=mask,
                    prior_instance_id=(
                        None if instance_id is None else int(instance_id)
                    ),
                    operation=operation,
                )
            )
            assignable[mask] = False

    input_pixels = int(np.count_nonzero(np.logical_or.reduce(masks))) if masks else 0
    output_pixels = sum(int(np.count_nonzero(entity.mask)) for entity in output)
    return PriorRefinementResult(
        entities=tuple(output),
        statistics={
            "input_entities": len(masks),
            "output_entities": len(output),
            "split_entities": split_entities,
            "admitted_prior_parts": admitted_prior_parts,
            "visible_prior_instances": len(prior_areas),
            "input_union_pixels": input_pixels,
            "output_pixels": output_pixels,
            "tiny_residual_pixels_reassigned": tiny_residual_pixels,
            "rejected_insufficient_prior_parts": (
                rejected_insufficient_prior_parts
            ),
        },
    )
