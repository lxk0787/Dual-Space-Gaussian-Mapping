"""Domain-independent Gaussian-to-identity support algebra.

These operators have no dataset names, semantic classes or language vectors.
Geometry/identity update policies remain in their causal owners. In particular,
sharing this module does NOT make hard-parent and mixture decoding equivalent.
Keep reduction order/dtype stable: this module is also used by frozen decoders.
"""
import numpy as np


def identity_log_winner(scores, label_indices, labels, *, maximum=False):
    """Reduce component log-support by object, then decode; zero is unknown.

    Inputs are an N x K candidate matrix and sorted unique positive object IDs.
    Candidate order is deliberately retained for exact legacy floating sums.
    Empty/unsupported queries remain unknown. No normalization/calibration is
    implied by these support scores.
    """
    likelihood = np.full((len(scores), len(labels)), -np.inf, dtype=np.float64)
    if not len(labels):
        return np.zeros(len(scores), dtype=np.uint32)
    rows = np.arange(len(scores))
    for column in range(scores.shape[1]):
        columns = label_indices[:, column]
        if maximum:
            likelihood[rows, columns] = np.maximum(
                likelihood[rows, columns], scores[:, column])
        else:
            likelihood[rows, columns] = np.logaddexp(
                likelihood[rows, columns], scores[:, column])
    best = np.argmax(likelihood, axis=1)
    decoded = labels[best].copy()
    decoded[~np.isfinite(likelihood[rows, best])] = 0
    return decoded.astype(np.uint32, copy=False)


def identity_log_winner_torch(scores, label_indices, labels, *, maximum=False):
    """Torch reduction preserving the existing FP32 scatter operation order."""
    import torch

    shape = (len(scores), len(labels))
    if not len(labels):
        return torch.zeros(len(scores), dtype=labels.dtype, device=scores.device)
    maxima = torch.full(shape, -torch.inf, dtype=torch.float32, device=scores.device)
    maxima.scatter_reduce_(1, label_indices, scores, reduce="amax", include_self=True)
    if maximum:
        likelihood = maxima
    else:
        candidate_maximum = torch.gather(maxima, 1, label_indices)
        finite = torch.isfinite(scores)
        exponentials = torch.where(
            finite, torch.exp(scores - candidate_maximum), torch.zeros_like(scores))
        sums = torch.zeros(shape, dtype=torch.float32, device=scores.device)
        sums.scatter_add_(1, label_indices, exponentials)
        likelihood = maxima + torch.log(torch.clamp(sums, min=1.0e-30))
    best_score, best = torch.max(likelihood, dim=1)
    decoded = labels[best]
    return torch.where(torch.isfinite(best_score), decoded, torch.zeros_like(decoded))


def hard_sparse_support(indptr, columns, likelihood, stable_ids):
    """Select geometric support, not object identity; stable ID breaks ties."""
    n = len(indptr) - 1
    ids = np.zeros(n, np.uint64)
    score = np.zeros(n, np.float64)
    if not len(columns):
        return ids, score
    rows = np.repeat(np.arange(n), np.diff(indptr))
    # CSR already partitions edges by point. Global lexsort needlessly sorts
    # millions of unrelated rows; two segmented reductions preserve exactly
    # the maximum likelihood and smallest stable-ID tie break. Empty rows are
    # excluded from reduceat (which otherwise consumes their next edge).
    edge_ids = stable_ids[columns]
    if np.isfinite(likelihood).all() and not np.any(edge_ids < 0):
        occupied = np.diff(indptr) > 0
        starts = np.asarray(indptr[:-1])[occupied]
        score[occupied] = np.maximum.reduceat(likelihood, starts)
        choices = np.where(likelihood == score[rows], edge_ids.astype(np.uint64), np.uint64(np.iinfo(np.uint64).max))
        ids[occupied] = np.minimum.reduceat(choices, starts)
        return ids, score
    order = np.lexsort((stable_ids[columns], -likelihood, rows))
    first = order[np.r_[True, rows[order][1:] != rows[order][:-1]]]
    ids[rows[first]] = stable_ids[columns[first]]
    score[rows[first]] = likelihood[first]
    return ids, score


def normalize_sparse_support(indptr, columns, likelihood, *, accepted=None,
                             factors=None, top_k=None):
    """Mass-conserving observation lift with explicit unknown/pruned mass.

    Factors affect the competition before normalization (legacy R behavior).
    Rejected rows and top-K pruning happen afterwards, without renormalizing
    retained edges. Confidence is NOT treated as a calibrated posterior.
    """
    n = len(indptr) - 1
    rows = np.repeat(np.arange(n), np.diff(indptr))
    weights = likelihood.copy()
    if factors is not None:
        f = np.asarray(factors, np.float64)
        if f.shape != weights.shape or not np.isfinite(f).all() or np.any((f < 0) | (f > 1)):
            raise ValueError('aligned [0,1] visibility/depth/boundary factors required')
        weights *= f
    sums = np.bincount(rows, weights=weights, minlength=n)
    weights /= np.maximum(sums[rows], 1e-300)
    if accepted is not None:
        a = np.asarray(accepted, bool)
        if a.shape != (n,):
            raise ValueError('accepted shape mismatch')
        weights *= a[rows]
    if top_k is not None:
        if top_k < 1:
            raise ValueError('top_k must be positive')
        order = np.lexsort((columns, -weights, rows))
        starts = (np.maximum.accumulate(np.where(
            np.r_[True, rows[order][1:] != rows[order][:-1]],
            np.arange(len(order)), 0)) if len(order) else np.empty(0, int))
        weights[order[np.arange(len(order)) - starts >= top_k]] = 0
    unknown = np.maximum(0., 1. - np.bincount(rows, weights=weights, minlength=n))
    return weights, unknown
