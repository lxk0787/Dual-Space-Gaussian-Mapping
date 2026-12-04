"""Independent coverage-preserving semantic readout, not a tracker change.

Retained local support points are a bounded optimization coreset, not the full
observed map. Outside this coreset, back off to sparse parent evidence rather
than declaring geometrically supported points unknown. Embeddings remain in the
object bank. No GT, dense language field, new geometry, or instance feedback.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from .responsibility_field import local_decode
from .field_diffusion import prune_distributions


def parent_prior(row):
    """Mass-weighted raw evidence, including its explicit unknown channel."""
    ids = np.asarray(row['ids'], np.int64)
    raw = np.asarray(row['raw'], float)
    mass = np.asarray(row['masses'], float)
    if (raw.shape != (len(mass), len(ids)) or not len(ids) or ids[0] != 0
            or np.any(ids[1:] <= ids[:-1]) or np.any(raw < 0) or np.any(mass < 0)
            or not np.isfinite(raw).all() or not np.isfinite(mass).all()):
        raise ValueError('invalid sparse parent evidence')
    weighted = mass @ raw
    total = weighted.sum()
    if total == 0:
        weighted = np.zeros(len(ids)); weighted[0] = 1.
    else:
        weighted = weighted / total
    return ids, weighted


def conditional_parent(points, row, config, *, backoff_active_unknown=False):
    """P = local_known + local_unknown * parent_prior; sum P is exactly one.

Derivative is piecewise analytic inside fixed finite supports. Hard candidate,
support-mask and finite-sigma boundaries are not claimed differentiable.
"""
    points = np.asarray(points, float).reshape(-1, 3)
    prior_ids, prior = parent_prior(row)
    if not row['active']:
        return prior_ids, np.tile(prior, (len(points), 1)), np.zeros((len(points), len(prior), 3))
    local_ids = np.asarray(row.get('diffused_ids', row['ids']), np.int64)
    q = np.asarray(row.get('diffused_q', row['q']))
    channels = np.union1d(prior_ids, local_ids)
    prior_full = np.zeros(len(channels)); prior_full[np.searchsorted(channels, prior_ids)] = prior
    support_mask = np.column_stack([cKDTree(s).query(points)[0] <= config.support_radius_m
                                   if len(s) else np.zeros(len(points), bool) for s in row['support']])
    local, derivative = local_decode(points, row['means'], row['cov'], q,
        support_sigma=config.mode_sigma, support_mask=support_mask, unknown_support=config.unknown_support)
    if local_ids[0] != 0:
        raise ValueError('local unknown channel must be first')
    if not backoff_active_unknown:
        # Conservative control: an active ambiguous parent retains its original
        # local gaps/unknown. The broader backoff is a separate explicit ablation.
        return local_ids, local, derivative
    probability = local[:, :1] * prior_full[None]
    gradient = derivative[:, :1, :] * prior_full[None, :, None]
    target = np.searchsorted(channels, local_ids[1:])
    probability[:, target] += local[:, 1:]
    gradient[:, target, :] += derivative[:, 1:, :]
    return channels, probability, gradient


def coverage_probabilities(backend, points, *, return_gradient=False, backoff_active_unknown=False):
    """Sparse cross-Gaussian mixture, with no mutation of geometry or IDs."""
    points = np.asarray(points, float).reshape(-1, 3)
    support = backend.index.query(points, device=backend.config.device)
    weight, unknown = support.normalized()
    rows = support.rows; parents = backend.snapshot.ids[support.columns]
    # Save/query has already prepared immutable decoder rows. Missing parents
    # have no evidence and remain unknown; this function never fits a model.
    unique = np.unique(parents)
    prepared = {int(p): backend.decoder.cache[int(p)] for p in unique if int(p) in backend.decoder.cache}
    entity_ids = np.array(sorted({0} | {int(e) for r in prepared.values()
        for key in ('ids', 'diffused_ids') for e in r.get(key, [])}), np.int64)
    rr = [np.arange(len(points))]; cc = [np.zeros(len(points), np.int64)]; vv = [unknown]
    gradients = [[np.zeros(len(points))] for _ in range(3)]
    if return_gradient:
        totals = np.bincount(rows, weights=support.likelihood, minlength=len(points))
        total_grad = np.column_stack([np.bincount(rows, weights=support.gradient[:, d], minlength=len(points)) for d in range(3)])
        wg = (support.gradient - weight[:, None] * total_grad[rows]) / np.maximum(totals[rows, None], 1e-300)
    order = np.argsort(parents, kind='stable')
    values, starts = np.unique(parents[order], return_index=True)
    for parent, start, end in zip(values, starts, np.r_[starts[1:], len(order)]):
        selected = order[start:end]; point_rows = rows[selected]
        record = prepared.get(int(parent))
        if record is None:
            ids = np.array([0]); probability = np.ones((len(selected), 1)); derivative = np.zeros((len(selected), 1, 3))
        else:
            ids, probability, derivative = conditional_parent(points[point_rows], record, backend.config,
                backoff_active_unknown=backoff_active_unknown)
        rr.append(np.repeat(point_rows, len(ids)))
        cc.append(np.tile(np.searchsorted(entity_ids, ids), len(selected)))
        vv.append((weight[selected, None] * probability).ravel())
        if return_gradient:
            derivative = weight[selected, None, None] * derivative + wg[selected, None, :] * probability[:, :, None]
            for d in range(3): gradients[d].append(derivative[:, :, d].ravel())
    coordinates = (np.concatenate(rr), np.concatenate(cc)); shape = (len(points), len(entity_ids))
    probability = prune_distributions(csr_matrix((np.concatenate(vv), coordinates), shape=shape), backend.config.top_k)
    derivative = None
    if return_gradient:
        kept = probability.copy(); kept.data = np.ones_like(kept.data)
        kept.data[kept.indices == 0] = 0.; kept.eliminate_zeros()
        derivative = []
        for g in gradients:
            full = csr_matrix((np.concatenate(g), coordinates), shape=shape)
            retained = full.multiply(kept).tocsr()
            residual = -np.asarray(retained.sum(1)).ravel()
            derivative.append(retained + csr_matrix((residual, (np.arange(len(points)), np.zeros(len(points), int))), shape=shape))
    return entity_ids, probability, derivative
