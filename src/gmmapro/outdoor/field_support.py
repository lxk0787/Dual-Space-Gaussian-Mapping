"""Exact finite ellipsoid support and sparse, mass-conserving contributions.

Discrete candidate selection is outside differentiation. Geometry values are
copied, sorted by stable ID and immutable. Native free records are excluded.
"""
from dataclasses import dataclass
import hashlib

import numpy as np
from scipy.spatial import cKDTree

from gmmapro.core.support_algebra import (
    hard_sparse_support, normalize_sparse_support,
)


def frozen_array(value, dtype, shape):
    result = np.array(value, dtype=dtype, copy=True).reshape(shape)
    if result.dtype.kind == 'f' and not np.isfinite(result).all():
        raise ValueError('nonfinite support input')
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class GeometrySnapshot:
    revision: int
    ids: np.ndarray
    means: np.ndarray
    covariances: np.ndarray

    def __post_init__(self):
        raw = np.asarray(self.ids)
        if raw.size and (raw.dtype.kind not in 'iu' or np.any(raw <= 0)):
            raise ValueError('positive integer component IDs required')
        ids = frozen_array(self.ids, np.uint64, (-1,))
        if np.any(ids == 0) or np.any(ids[1:] <= ids[:-1]):
            raise ValueError('unique sorted occupied stable IDs required')
        object.__setattr__(self, 'ids', ids)
        object.__setattr__(self, 'means', frozen_array(self.means, np.float64, (len(ids), 3)))
        cov = frozen_array(self.covariances, np.float64, (len(ids), 3, 3))
        if not np.allclose(cov, cov.transpose(0, 2, 1), atol=1e-7):
            raise ValueError('covariance must be symmetric')
        object.__setattr__(self, 'covariances', cov)

    @classmethod
    def from_records(cls, records, revision):
        rows = sorted((r for r in records if not r['is_free']), key=lambda r: int(r['component_id']))
        return cls(revision, [r['component_id'] for r in rows],
                   [r['mean'] for r in rows], [r['covariance'] for r in rows])

    def digest(self):
        h = hashlib.sha256()
        for a in (self.ids, self.means, self.covariances):
            h.update(a.tobytes())
        return h.hexdigest()


class NativeSnapshotCache:
    """Refresh from stable lineage IDs, never from a possibly narrower R-tree."""
    def __init__(self):
        self.records = {}
        self.revision = -1

    def update(self, native, events):
        if not hasattr(native, 'component_snapshots'):
            raise RuntimeError('rebuild GMMap binding with component_snapshots before field mapping')
        requested = set()
        removed = set()
        for op, result, sources in events:
            if op in (1, 'fuse', 'Fuse', 2, 'remove', 'Remove'):
                removed.update(int(s) for s in sources if int(s) != int(result) or op in (2, 'remove', 'Remove'))
            if op in (0, 'add', 'Add', 1, 'fuse', 'Fuse') and result:
                requested.add(int(result))
        for cid in removed:
            self.records.pop(cid, None)
        refreshed = native.component_snapshots(sorted(requested))
        for row in refreshed:
            if not row['is_free']:
                self.records[int(row['component_id'])] = row
        # A result fused away later in this batch must not be resurrected.
        self.revision += 1
        return GeometrySnapshot.from_records(self.records.values(), self.revision)


@dataclass(frozen=True)
class SupportCSR:
    indptr: np.ndarray
    columns: np.ndarray
    likelihood: np.ndarray
    gradient: np.ndarray
    source: object = None

    @property
    def rows(self):
        return np.repeat(np.arange(len(self.indptr) - 1), np.diff(self.indptr))

    def hard(self, snapshot):
        return hard_sparse_support(
            self.indptr, self.columns, self.likelihood, snapshot.ids)

    def normalized(self, *, accepted=None, factors=None, top_k=None):
        """Discarded mass goes to unknown; never renormalize retained edges."""
        return normalize_sparse_support(
            self.indptr, self.columns, self.likelihood,
            accepted=accepted, factors=factors, top_k=top_k)


class EllipsoidSupportIndex:
    """AABB/sphere broad phase followed by exact Mahalanobis support tests."""
    def __init__(self, snapshot, sigma=3., regularizer=1e-5, minimum_likelihood=1e-4, *, engine='scipy',threads=4,maximum_pairs=8000000):
        if sigma <= 0 or regularizer <= 0 or not 0 <= minimum_likelihood <= 1:
            raise ValueError('invalid support parameters')
        self.snapshot, self.sigma, self.minimum = snapshot, float(sigma), float(minimum_likelihood)
        self.covariance = snapshot.covariances + np.eye(3)[None] * regularizer
        eigen = np.linalg.eigvalsh(self.covariance)
        if np.any(eigen <= 0):
            raise ValueError('support covariance must be positive definite')
        self.inverse = np.linalg.inv(self.covariance)
        self.radius = sigma * np.sqrt(eigen[:, -1])
        self.half = sigma * np.sqrt(np.diagonal(self.covariance, axis1=1, axis2=2))
        self.native=None;self.threads=threads;self.maximum_pairs=maximum_pairs
        if engine=='native':
            import gmmap_cpp
            self.native=gmmap_cpp.EllipsoidSupportQuery(snapshot.means,self.inverse,self.half,sigma,minimum_likelihood)
        elif engine!='scipy':raise ValueError('unregistered support engine')

    def query(self, points, *, device='cpu', exhaustive=False, gradients=True):
        p = np.asarray(points, np.float64).reshape(-1, 3)
        if not np.isfinite(p).all():
            raise ValueError('finite points required')
        if self.native is not None and not exhaustive:
            method = self.native.query if gradients else getattr(self.native, 'query_values', self.native.query)
            return SupportCSR(*method(p,self.threads,self.maximum_pairs), source=self)
        rows, cols = [], []
        if len(p) and len(self.snapshot.ids):
            select = np.flatnonzero(np.all(self.snapshot.means + self.half >= p.min(0), axis=1)
                                    & np.all(self.snapshot.means - self.half <= p.max(0), axis=1))
            tree = None if exhaustive else cKDTree(p)
            balls = ([np.arange(len(p)) for _ in select] if exhaustive else
                     tree.query_ball_point(self.snapshot.means[select], np.nextafter(self.radius[select], np.inf)))
            for c, ball in zip(select, balls):
                b = np.asarray(ball, np.int64)
                d = p[b] - self.snapshot.means[c]
                b = b[np.all(np.abs(d) <= np.nextafter(self.half[c], np.inf), axis=1)]
                if len(b):
                    rows.append(b); cols.append(np.full(len(b), c, np.int64))
        r = np.concatenate(rows) if rows else np.empty(0, np.int64)
        c = np.concatenate(cols) if cols else np.empty(0, np.int64)
        if device == 'cpu':
            d = p[r] - self.snapshot.means[c]
            invd = np.einsum('nij,nj->ni', self.inverse[c], d)
            mahal = np.einsum('ni,ni->n', d, invd)
            val = np.exp(-.5 * mahal); grad = -val[:, None] * invd
        else:
            import torch
            with torch.no_grad():
                d = torch.as_tensor(p[r] - self.snapshot.means[c], device=device)
                inv = torch.as_tensor(self.inverse[c], device=device)
                invd = torch.bmm(inv, d[:, :, None]).squeeze(-1)
                mahal = (d * invd).sum(-1)
                val = torch.exp(-.5 * mahal)
                grad = (-val[:, None] * invd).cpu().numpy()
                val, mahal = val.cpu().numpy(), mahal.cpu().numpy()
        keep = (mahal <= self.sigma ** 2) & (val >= self.minimum)
        r, c, val, grad = r[keep], c[keep], val[keep], grad[keep]
        order = np.lexsort((c, r))
        return SupportCSR(np.r_[0, np.cumsum(np.bincount(r, minlength=len(p)))],
                          c[order], val[order], grad[order] if gradients else np.empty((0,3)), self)


def owned_cell_weights(points, entity_ids, cell_m=.5):
    """One unit per world cell/frame, split across overlapping region evidence."""
    p = np.asarray(points, np.float64).reshape(-1, 3)
    ids = np.asarray(entity_ids, np.int64)
    if len(p) != len(ids) or cell_m <= 0 or not np.isfinite(p).all():
        raise ValueError('invalid observation cells')
    cells = np.floor(p / cell_m).astype(np.int64)
    _, inv, count = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return 1. / count[inv]
