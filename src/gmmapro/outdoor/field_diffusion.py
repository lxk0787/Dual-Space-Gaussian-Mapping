"""Sparse anchored diffusion with global ID alignment and explicit unknown mass."""
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.spatial import cKDTree


def prune_distributions(q, top_k):
    q = q.tocsr(copy=True); q.sum_duplicates(); q.sort_indices()
    rows = np.repeat(np.arange(q.shape[0]), np.diff(q.indptr))
    real = q.indices != 0
    r, c, v = rows[real], q.indices[real], q.data[real]
    order = np.lexsort((c, -v, r))
    r, c, v = r[order], c[order], v[order]
    starts = np.maximum.accumulate(np.where(np.r_[True, r[1:] != r[:-1]], np.arange(len(r)), 0)) if len(r) else np.empty(0, int)
    keep = np.arange(len(r)) - starts < top_k
    r, c, v = r[keep], c[keep], v[keep]
    unknown = np.maximum(0., 1. - np.bincount(r, weights=v, minlength=q.shape[0]))
    return csr_matrix((np.r_[v, unknown], (np.r_[r, np.arange(q.shape[0])], np.r_[c, np.zeros(q.shape[0], int)])), shape=q.shape)


def anchored_diffusion(unary, adjacency, confidence, *, strength=.1, iterations=3, top_k=4, floor=.001):
    y = unary.astype(np.float64).tocsr(copy=True); w = adjacency.astype(np.float64).tocsr(copy=True)
    c = np.maximum(np.asarray(confidence, float), floor)
    if w.shape != (y.shape[0], y.shape[0]) or c.shape != (y.shape[0],):
        raise ValueError('diffusion shape mismatch')
    if np.any(y.data < 0) or np.any(w.data < 0) or not np.isfinite(y.data).all() or not np.isfinite(w.data).all():
        raise ValueError('nonnegative finite diffusion system required')
    if not np.allclose(np.asarray(y.sum(1)).ravel(), 1):
        raise ValueError('unary must be complete distributions including unknown')
    asymmetry = w - w.T
    if asymmetry.nnz and np.max(np.abs(asymmetry.data)) > 1e-12:
        raise ValueError('graph weights must be symmetric')
    # Symmetric global rescale caps every row; independent row normalization
    # would destroy symmetry and change the stated variational objective.
    degree = np.asarray(w.sum(1)).ravel()
    scale = max(float(degree.max()) if len(degree) else 0., 1.)
    w /= scale; degree /= scale
    denominator = c + strength * degree
    anchor = diags(c) @ y
    q = y.copy()
    for _ in range(iterations):
        q = diags(1. / denominator) @ (anchor + strength * w @ q)
        q = prune_distributions(q, top_k)
    return q


def local_adjacency(means, covariance, colors, observed_points, config, *, barrier=None, free_veto=None):
    """Only observed support can connect modes; parent membership grants no edge."""
    means = np.asarray(means, float); n = len(means)
    if not n:
        return csr_matrix((0, 0))
    tree = cKDTree(means)
    distance, neighbors = tree.query(means, k=min(n, config.diffusion_neighbors + 1), distance_upper_bound=config.diffusion_radius_m)
    if neighbors.ndim == 1:
        neighbors = neighbors[:, None]
    val, vec = np.linalg.eigh(covariance)
    reliable = val[:, 0] < .2 * np.maximum(val[:, 1], 1e-12)
    normals = vec[:, :, 0]
    pairs = set()
    for i, row in enumerate(neighbors):
        for j in row:
            if j < n and i != j:
                pairs.add((min(i, int(j)), max(i, int(j))))
    rr, cc, ww = [], [], []
    for i, j in sorted(pairs):
        if not len(observed_points[i]) or not len(observed_points[j]):
            continue
        # Actual retained samples, not overlapping wide AABBs, prove support.
        gap = np.min(np.linalg.norm(np.asarray(observed_points[i])[:, None] - np.asarray(observed_points[j])[None], axis=2))
        if gap > config.support_radius_m:
            continue
        delta = means[i] - means[j]
        normal_weight = 1.
        if reliable[i] and reliable[j]:
            cosine = abs(normals[i] @ normals[j])
            if cosine < config.normal_cosine or max(abs(delta @ normals[i]), abs(delta @ normals[j])) > config.plane_gap_m:
                continue
            normal_weight = cosine ** 2
        if free_veto is not None and free_veto(.5 * (means[i] + means[j])):
            continue
        factor = 1. if barrier is None else float(barrier(i, j))
        if not 0 <= factor <= 1:
            raise ValueError('invalid visual boundary factor')
        weight = factor * normal_weight * np.exp(-.5 * (gap / config.support_radius_m) ** 2
                 - .5 * np.sum((colors[i] - colors[j]) ** 2) / config.rgb_sigma ** 2)
        if weight > 0:
            rr.extend([i, j]); cc.extend([j, i]); ww.extend([weight, weight])
    return csr_matrix((ww, (rr, cc)), shape=(n, n))
