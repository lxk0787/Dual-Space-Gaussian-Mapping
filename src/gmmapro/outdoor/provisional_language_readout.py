"""Readout-only provisional semantics; committed track identity is unchanged.

Every real prototype is still object-level.  A prototype observed fewer than
``minimum_observations`` times receives only a proportional share of its field
responsibility; the removed share is explicit unknown probability.
"""
from types import MappingProxyType

import numpy as np
from scipy.sparse import csr_matrix

from .field_diffusion import prune_distributions
from .field_readout import query_language


class ProvisionalLanguageView:
    """Immutable copied query view, not a statement of stable track identity."""

    def __init__(self, bank):
        minimum = int(bank.minimum_observations)
        if minimum < 1:
            raise ValueError('positive language stability threshold required')
        records, reliability, seen = [], {}, set()
        for source in bank.records(stable_only=False):
            track = int(source['track_id'])
            if track <= 0 or track in seen:
                raise ValueError('unique positive provisional track IDs required')
            seen.add(track)
            prototype = np.asarray(source['prototype'], np.float64).reshape(-1)
            count = int(source['observation_count'])
            if not len(prototype) or not np.isfinite(prototype).all() or np.linalg.norm(prototype) <= 1e-12:
                continue
            if count <= 0:
                continue
            record = dict(source)
            record['prototype'] = prototype.copy()
            records.append(record)
            reliability[track] = min(count / minimum, 1.)
        self._records = tuple(records)
        self.reliability = MappingProxyType(reliability)

    def records(self, *, stable_only=True):
        # query_language requests stable_only=True; in this explicitly named
        # view it means "all finite provisional prototypes", returned as copies.
        return [dict(row, prototype=row['prototype'].copy()) for row in self._records]


def apply_provisional_reliability(responsibility, entity_ids, view, *, top_k, gradients=None):
    """Scale sparse real mass and its derivative; send every loss to unknown."""
    ids = np.asarray(entity_ids, np.int64).reshape(-1)
    q = csr_matrix(responsibility, dtype=np.float64)
    if (q.shape[1] != len(ids) or not len(ids) or ids[0] != 0
            or np.any(ids[1:] <= ids[:-1]) or not isinstance(top_k, (int, np.integer)) or top_k < 1
            or not np.isfinite(q.data).all() or np.any(q.data < 0)
            or not np.allclose(np.asarray(q.sum(1)).ravel(), 1., rtol=0., atol=1e-10)):
        raise ValueError('complete sparse responsibilities with unknown first required')
    scale = np.array([0. if entity == 0 else view.reliability.get(int(entity), 0.) for entity in ids])
    scaled_real = q.multiply(scale).tocsr(); scaled_real.eliminate_zeros()
    scaled = prune_distributions(scaled_real, top_k)
    if gradients is None:
        return scaled, None
    kept = scaled.copy(); kept.data = np.ones_like(kept.data)
    kept.data[kept.indices == 0] = 0.; kept.eliminate_zeros()
    adjusted = []
    for source in gradients:
        gradient = csr_matrix(source, dtype=np.float64)
        if gradient.shape != q.shape or not np.isfinite(gradient.data).all():
            raise ValueError('responsibility gradient shape/values invalid')
        retained = gradient.multiply(scale).multiply(kept).tocsr()
        unknown = -np.asarray(retained.sum(1)).ravel()
        adjusted.append(retained + csr_matrix((unknown, (np.arange(q.shape[0]), np.zeros(q.shape[0], int))), shape=q.shape))
    return scaled, adjusted


def query_provisional_language(responsibility, entity_ids, bank, text_features, label_ids,
                               *, top_k, reject_score=0., gradients=None):
    """Return legacy weighted-cosine confidence plus readout-only diagnostics."""
    view = ProvisionalLanguageView(bank)
    probability, adjusted = apply_provisional_reliability(
        responsibility, entity_ids, view, top_k=top_k, gradients=gradients)
    labels, confidence, derivative = query_language(
        probability, entity_ids, view, text_features, label_ids,
        reject_score=reject_score, gradients=adjusted)
    available = np.array([int(entity) in view.reliability for entity in entity_ids], float)
    mass = np.asarray(probability @ available).ravel()
    conditional = np.divide(confidence, mass, out=np.zeros_like(mass), where=mass > 0)
    diagnostics = dict(available_mass=mass, conditional_cosine=conditional,
                       probability=probability, gradients=adjusted)
    return labels, confidence, derivative, diagnostics
