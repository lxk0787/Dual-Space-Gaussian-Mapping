"""Gaussian shape distances, not a surrogate for sensor uncertainty.

The Bures covariance term of W2 is defined on positive semidefinite matrices.
Use eigenvalues, never elementwise clipping (negative off-diagonals are valid).
No object IDs, language vectors, permanent caches or random initialization.
"""
import numpy as np


def psd_root(covariance):
    cov = np.asarray(covariance, dtype=np.float64)
    if cov.shape != (3, 3) or not np.isfinite(cov).all():
        raise ValueError('finite 3x3 covariance required')
    tolerance = 1e-10 * max(float(np.linalg.norm(cov)), 1e-12)
    if not np.allclose(cov, cov.T, rtol=0, atol=tolerance):
        raise ValueError('symmetric covariance required')
    values, vectors = np.linalg.eigh((cov + cov.T) * .5)
    if values[0] < -tolerance:
        raise ValueError('positive semidefinite covariance required')
    return (vectors * np.sqrt(np.maximum(values, 0.))) @ vectors.T


def bures_squared(first, second, *, first_root=None):
    """Squared covariance W2 distance, in squared world-distance units.

    Optional root is for local, mutation-free merge searches only. Callers must
    not persist it across upsert/remove/lineage updates. Both operands are PSD,
    possibly rank deficient; no artificial thickness is added to flat surfaces.
    """
    root = psd_root(first) if first_root is None else first_root
    psd_root(second)  # Reject indefinite inputs even if first is rank deficient.
    inner = root @ second @ root
    values = np.linalg.eigvalsh((inner + inner.T) * .5)
    value = np.trace(first) + np.trace(second) - 2 * np.sqrt(np.maximum(values, 0.)).sum()
    return float(max(0., value))
