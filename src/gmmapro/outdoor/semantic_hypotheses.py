"""Small deterministic utilities for reversible low-dimensional evidence."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def reversible_top2_hypotheses(
    primary_labels: np.ndarray,
    primary_confidence: np.ndarray,
    alternative_labels: np.ndarray,
    alternative_confidence: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep a disagreeing frozen prediction as a rank-2 hypothesis.

    Agreement is not counted twice.  The result contains only class IDs and
    scalar evidence and is therefore safe for the outdoor semantic backend.
    """
    primary_labels = np.asarray(primary_labels, np.uint16)
    primary_confidence = np.asarray(primary_confidence, np.float32)
    alternative_labels = np.asarray(alternative_labels, np.uint16)
    alternative_confidence = np.asarray(alternative_confidence, np.float32)
    if not (
        primary_labels.shape
        == primary_confidence.shape
        == alternative_labels.shape
        == alternative_confidence.shape
    ):
        raise ValueError("semantic hypotheses must share H x W")
    keep = (
        (alternative_labels > 0)
        & (alternative_labels != primary_labels)
        & (alternative_confidence > 0.0)
    )
    second_labels = np.where(keep, alternative_labels, 0).astype(np.uint16)
    second_confidence = np.where(keep, alternative_confidence, 0.0).astype(
        np.float32
    )
    return (
        np.stack((primary_labels, second_labels), axis=2),
        np.stack((primary_confidence, second_confidence), axis=2),
    )
