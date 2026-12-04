"""Shared sparse geometry -> object -> language query contract.

Candidate only: not a silent replacement for the frozen v25/R policies.
Inputs are causal occupied support and object responsibilities, never GT,
class IDs, embeddings on components, or an evaluation surface as supervision.
"""
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .support_algebra import hard_sparse_support, normalize_sparse_support


@dataclass(frozen=True)
class ObjectQuery:
    object_ids: np.ndarray
    probabilities: csr_matrix
    unknown: np.ndarray

    def labels(self):
        """Highest positive object mass; unknown is reported, not hallucinated."""
        matrix = self.probabilities
        labels, score = hard_sparse_support(
            matrix.indptr, matrix.indices, matrix.data, self.object_ids)
        labels[score <= 0] = 0
        return labels.astype(np.int64, copy=False)


class ObjectResponsibilityTable:
    """Bounded low-dimensional responsibility rows, keyed by occupied IDs.

    One-hot rows represent object-conditioned GMM atoms. Multi-object rows
    represent shared native geometry. Both query with the SAME sparse A @ R.
    This does not claim their upstream identity formation is already unified.
    """
    def __init__(self, component_ids, object_ids, responsibilities, *, top_k=4):
        raw = np.asarray(component_ids)
        if raw.size and (raw.dtype.kind not in 'iu' or np.any(raw <= 0)):
            raise ValueError('positive integer component IDs required')
        raw_objects = np.asarray(object_ids)
        if raw_objects.size and (raw_objects.dtype.kind not in 'iu' or np.any(raw_objects <= 0)
                                or np.any(raw_objects > np.iinfo(np.int64).max)):
            raise ValueError('positive int64 object IDs required')
        self.component_ids = np.array(component_ids, dtype=np.uint64, copy=True)
        self.object_ids = np.array(object_ids, dtype=np.int64, copy=True)
        for values in (self.component_ids, self.object_ids):
            if values.ndim != 1 or np.any(values <= 0) or np.any(values[1:] <= values[:-1]):
                raise ValueError('sorted unique positive IDs required')
            values.flags.writeable = False
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError('positive integer top_k required')
        self.matrix = csr_matrix(responsibilities, dtype=np.float64, copy=True)
        if self.matrix.shape != (len(self.component_ids), len(self.object_ids)):
            raise ValueError('responsibility shape mismatch')
        self.matrix.sum_duplicates(); self.matrix.eliminate_zeros(); self.matrix.sort_indices()
        if not np.isfinite(self.matrix.data).all() or np.any(self.matrix.data < 0):
            raise ValueError('finite nonnegative responsibility required')
        if np.any(np.diff(self.matrix.indptr) > top_k):
            raise ValueError('top-K overflow must be explicit, never silently pruned')
        if np.any(np.asarray(self.matrix.sum(axis=1)).ravel() > 1. + 1e-12):
            raise ValueError('identity responsibility duplicates physical mass')

    @classmethod
    def from_records(cls, records, evidence, *, top_k=4):
        """Reject evidence on free or nonexistent components; never drop it."""
        occupied = sorted(int(r['component_id']) for r in records if not r['is_free'])
        if set(map(int, evidence)) - set(occupied):
            raise ValueError('evidence on free or nonexistent Gaussian')
        objects = sorted({int(o) for row in evidence.values() for o in row})
        columns = {o:i for i,o in enumerate(objects)}
        rows, cols, masses = [], [], []
        for i, component in enumerate(occupied):
            for obj, mass in sorted(evidence.get(component, {}).items()):
                rows.append(i); cols.append(columns[int(obj)]); masses.append(float(mass))
        matrix = csr_matrix((masses, (rows, cols)), shape=(len(occupied), len(objects)))
        return cls(occupied, objects, matrix, top_k=top_k)

    def query(self, support, component_ids, *, accepted=None, factors=None):
        """Normalize geometry A, then accumulate object mass A @ R.

        Ordered ID binding prevents stale indices after native fuse/remove.
        Missing/pruned geometry or identity mass becomes unknown. No language
        or class vocabulary enters object identity formation.
        """
        if not np.array_equal(component_ids, self.component_ids):
            raise ValueError('stale support/component identity binding')
        ptr, col, val = np.asarray(support.indptr), np.asarray(support.columns), np.asarray(support.likelihood)
        if (ptr.ndim != 1 or not len(ptr) or ptr.dtype.kind not in 'iu'
                or ptr[0] != 0 or ptr[-1] != len(col) or np.any(ptr[1:] < ptr[:-1])
                or col.ndim != 1 or col.dtype.kind not in 'iu'
                or np.any(col < 0) or np.any(col >= len(self.component_ids))
                or val.shape != col.shape or not np.isfinite(val).all() or np.any(val < 0)):
            raise ValueError('invalid occupied support CSR')
        weights, _ = normalize_sparse_support(
            support.indptr, support.columns, support.likelihood,
            accepted=accepted, factors=factors)
        operator = csr_matrix((weights, support.columns, support.indptr),
                              shape=(len(support.indptr)-1, len(self.component_ids)))
        probabilities = (operator @ self.matrix).tocsr()
        probabilities.eliminate_zeros(); probabilities.sort_indices()
        mass = np.asarray(probabilities.sum(axis=1)).ravel()
        return ObjectQuery(self.object_ids, probabilities, np.maximum(0., 1.-mass))


def grouped_object_mass(query, group_ids):
    """Sum soft evidence before argmax: C @ (A @ R), not C @ argmax(A @ R).

    Zero groups are unpublished support. Unknown stays absent from object mass
    and must still count in the caller's full support denominator. This consumes
    neither semantic classes nor GT and also applies to lifted entity masks.
    """
    groups=np.asarray(group_ids)
    if groups.shape!=(query.probabilities.shape[0],) or groups.dtype.kind not in 'iu' or np.any(groups<0):
        raise ValueError('aligned nonnegative integer group IDs required')
    unique,inverse=np.unique(groups,return_inverse=True)
    reduction=csr_matrix((np.ones(len(groups)),(inverse,np.arange(len(groups)))),
                         shape=(len(unique),len(groups)))
    mass=(reduction@query.probabilities).tocsr()
    mass.sort_indices()
    return {int(group):{int(query.object_ids[c]):float(v)
             for c,v in zip(mass.indices[mass.indptr[i]:mass.indptr[i+1]],
                            mass.data[mass.indptr[i]:mass.indptr[i+1]]) if v>0}
            for i,group in enumerate(unique) if group>0}


@dataclass(frozen=True)
class LanguageSpace:
    """Same dimension does NOT imply compatible SigLIP/CLIP embedding spaces."""
    encoder: str
    checkpoint_sha256: str
    preprocessing: str
    dimension: int

    def __post_init__(self):
        if (not self.encoder or not self.preprocessing or self.dimension < 1
                or len(self.checkpoint_sha256) != 64
                or any(c not in '0123456789abcdef' for c in self.checkpoint_sha256)):
            raise ValueError('complete language-space provenance required')


def query_object_language(query, features, text, *, object_space, text_space):
    """Vocabulary-independent identity, object-only features; no G x D array.

    This is a candidate query operator, not the frozen outdoor hybrid readout.
    Features align with query.object_ids. Zero prototypes contribute no score.
    """
    if object_space != text_space:
        raise ValueError('incompatible language embedding spaces')
    features, text = np.asarray(features, np.float64), np.asarray(text, np.float64)
    if (features.shape != (len(query.object_ids), object_space.dimension)
            or text.ndim != 2 or text.shape[1] != object_space.dimension
            or not np.isfinite(features).all() or not np.isfinite(text).all()):
        raise ValueError('invalid object/text features')
    features = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    text = text / np.maximum(np.linalg.norm(text, axis=1, keepdims=True), 1e-12)
    return query.probabilities @ (features @ text.T)
