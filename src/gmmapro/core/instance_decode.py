"""Shared online instance decoder; frozen evaluation/oracle source stays immutable.

Numerically identical v25/max policies, now using the domain-independent core.
"""
import math
from typing import Dict, Optional, Tuple
import numpy as np
from scipy.spatial import cKDTree
from gmmapro.evaluation.gmm_compression import GaussianModel, _covariances_from_records
from .support_algebra import identity_log_winner, identity_log_winner_torch


def _numpy_log_likelihood_decode(
    points: np.ndarray,
    candidate_indices: np.ndarray,
    means: np.ndarray,
    inverse_covariances: np.ndarray,
    log_normalizers: np.ndarray,
    component_label_indices: np.ndarray,
    instance_labels: np.ndarray,
    support_squared: float,
    aggregate_with_max: bool = False,
) -> np.ndarray:
    delta = points[:, None, :] - means[candidate_indices]
    mahalanobis_squared = np.einsum(
        "nki,nkij,nkj->nk",
        delta,
        inverse_covariances[candidate_indices],
        delta,
        optimize=True,
    )
    scores = log_normalizers[candidate_indices] - 0.5 * mahalanobis_squared
    scores[mahalanobis_squared > support_squared] = -np.inf
    candidate_label_indices = component_label_indices[candidate_indices]
    return identity_log_winner(
        scores, candidate_label_indices, instance_labels, maximum=aggregate_with_max)


def _torch_log_likelihood_decode(
    points: np.ndarray,
    candidate_indices: np.ndarray,
    means,
    inverse_covariances,
    log_normalizers,
    component_label_indices,
    instance_labels,
    support_squared: float,
    device: str,
    aggregate_with_max: bool = False,
) -> np.ndarray:
    import torch

    with torch.no_grad():
        point_tensor = torch.as_tensor(points, dtype=torch.float32, device=device)
        if candidate_indices.strides[0] == 0:
            candidate_tensor = torch.arange(
                candidate_indices.shape[1], dtype=torch.long, device=device
            ).unsqueeze(0).expand(candidate_indices.shape[0], -1)
        else:
            candidate_tensor = torch.as_tensor(
                candidate_indices, dtype=torch.long, device=device
            )
        delta = point_tensor[:, None, :] - means[candidate_tensor]
        mahalanobis_squared = torch.einsum(
            "nki,nkij,nkj->nk",
            delta,
            inverse_covariances[candidate_tensor],
            delta,
        )
        scores = log_normalizers[candidate_tensor] - 0.5 * mahalanobis_squared
        scores = scores.masked_fill(mahalanobis_squared > support_squared, -torch.inf)
        label_indices = component_label_indices[candidate_tensor]
        decoded = identity_log_winner_torch(
            scores, label_indices, instance_labels, maximum=aggregate_with_max)
        return decoded.cpu().numpy().astype(np.uint32, copy=False)


def decode_model(
    model: GaussianModel,
    points: np.ndarray,
    candidate_components: int = 128,
    chunk_size: int = 32768,
    workers: int = -1,
    device: str = "cpu",
    source_labels_for_audit: Optional[np.ndarray] = None,
    score_mode: str = "normalized_likelihood",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Decode labels with truncated exact per-instance GMM log likelihood.

    The truncation is only over spatial candidate components.  Legacy score
    modes combine candidates with a per-instance log-sum-exp.  The explicit
    ``max_*`` modes instead retain the strongest component score for each
    instance.  ``same_instance_candidate_recall`` audits the truncation without
    influencing the prediction.
    """
    if model.component_count == 0:
        raise ValueError("cannot decode an empty model")
    if candidate_components <= 0 or chunk_size <= 0:
        raise ValueError("candidate_components and chunk_size must be positive")
    valid_score_modes = {
        "normalized_likelihood",
        "occupancy_support",
        "max_occupancy_support",
        "mahalanobis_support",
        "max_mahalanobis_support",
    }
    if score_mode not in valid_score_modes:
        raise ValueError("unknown score_mode {}".format(score_mode))
    records = model.records
    means = np.asarray(records["mean"], dtype=np.float64)
    covariance = _covariances_from_records(records)
    sign, log_determinants = np.linalg.slogdet(covariance)
    if np.any(sign <= 0):
        raise ValueError("model contains a non-positive-definite covariance")
    inverse_covariances = np.linalg.inv(covariance)
    weights = np.maximum(np.asarray(records["weight"], dtype=np.float64), 1.0e-30)
    if score_mode == "normalized_likelihood":
        log_normalizers = (
            np.log(weights)
            - 0.5 * log_determinants
            - 1.5 * math.log(2.0 * math.pi)
        )
    elif score_mode in {"occupancy_support", "max_occupancy_support"}:
        log_normalizers = np.log(weights)
    else:
        log_normalizers = np.zeros_like(weights)
    aggregate_with_max = score_mode in {
        "max_occupancy_support", "max_mahalanobis_support"
    }
    instance_labels = np.unique(np.asarray(records["label"], dtype=np.uint32))
    component_label_indices = np.searchsorted(
        instance_labels, np.asarray(records["label"], dtype=np.uint32)
    ).astype(np.int64)
    candidate_count = min(int(candidate_components), model.component_count)
    tree = cKDTree(means) if candidate_count < model.component_count else None
    points = np.asarray(points, dtype=np.float32)
    decoded = np.zeros(len(points), dtype=np.uint32)
    audited = (
        np.asarray(source_labels_for_audit, dtype=np.uint32)
        if source_labels_for_audit is not None
        else None
    )
    if audited is not None and len(audited) != len(points):
        raise ValueError("audit labels and points differ in length")
    audited_foreground = 0
    audited_candidate_hits = 0

    torch_constants = None
    if device != "cpu":
        import torch

        torch_constants = (
            torch.as_tensor(means, dtype=torch.float32, device=device),
            torch.as_tensor(
                inverse_covariances, dtype=torch.float32, device=device
            ),
            torch.as_tensor(log_normalizers, dtype=torch.float32, device=device),
            torch.as_tensor(
                component_label_indices, dtype=torch.long, device=device
            ),
            torch.as_tensor(
                instance_labels.astype(np.int64, copy=False),
                dtype=torch.long,
                device=device,
            ),
        )

    for begin in range(0, len(points), int(chunk_size)):
        end = min(len(points), begin + int(chunk_size))
        if tree is None:
            candidates = np.broadcast_to(
                np.arange(model.component_count, dtype=np.int64),
                (end - begin, model.component_count),
            )
        else:
            _, candidates = tree.query(
                points[begin:end], k=candidate_count, workers=int(workers)
            )
            candidates = np.asarray(candidates, dtype=np.int64)
            if candidates.ndim == 1:
                candidates = candidates[:, None]
        if audited is not None:
            chunk_source = audited[begin:end]
            foreground = chunk_source != 0
            audited_foreground += int(np.count_nonzero(foreground))
            if np.any(foreground):
                candidate_labels = np.asarray(records["label"])[candidates]
                audited_candidate_hits += int(
                    np.count_nonzero(
                        np.any(
                            candidate_labels[foreground]
                            == chunk_source[foreground, None],
                            axis=1,
                        )
                    )
                )
        if device == "cpu":
            decoded[begin:end] = _numpy_log_likelihood_decode(
                points[begin:end].astype(np.float64),
                candidates,
                means,
                inverse_covariances,
                log_normalizers,
                component_label_indices,
                instance_labels,
                float(model.support_sigma) ** 2,
                aggregate_with_max,
            )
        else:
            decoded[begin:end] = _torch_log_likelihood_decode(
                points[begin:end],
                candidates,
                *torch_constants,
                float(model.support_sigma) ** 2,
                device,
                aggregate_with_max,
            )
    diagnostics = {
        "candidate_components": int(candidate_count),
        "score_mode": score_mode,
        "likelihood_truncated": bool(candidate_count < model.component_count),
        "decoded_vertices": int(len(points)),
        "same_instance_candidate_recall": (
            float(audited_candidate_hits / audited_foreground)
            if audited_foreground
            else None
        ),
    }
    return decoded, diagnostics
