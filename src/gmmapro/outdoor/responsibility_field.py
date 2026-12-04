"""Local differentiable responsibility kernels; no native geometry gradients."""
import numpy as np


def softmax(logits):
    x = np.asarray(logits, np.float64)
    ex = np.exp(x - x.max(axis=-1, keepdims=True))
    return ex / ex.sum(axis=-1, keepdims=True)


def local_kernel(points, means, covariance, *, support_sigma=2.5, support_mask=None):
    """Dense only within one bounded (<=4 mode) parent neighborhood."""
    p, m, c = map(lambda x: np.asarray(x, np.float64), (points, means, covariance))
    if not all(np.isfinite(x).all() for x in (p, m, c)):
        raise ValueError('nonfinite local kernel')
    inv = np.linalg.inv(c)
    d = p[:, None, :] - m[None]
    invd = np.einsum('mij,nmj->nmi', inv, d)
    mahal = np.einsum('nmi,nmi->nm', d, invd)
    keep = mahal <= support_sigma ** 2
    if support_mask is not None:
        keep &= np.asarray(support_mask, bool)
    k = np.exp(-.5 * mahal) * keep
    dk = -k[:, :, None] * invd
    return k, dk


def local_decode(points, means, covariance, probabilities, *, support_sigma=2.5,
                 support_mask=None, unknown_support=1e-4):
    """Return complete distribution and analytic x derivative, including unknown."""
    q = np.asarray(probabilities, np.float64)
    if q.ndim != 2 or np.any(q < 0) or not np.isfinite(q).all() or not np.allclose(q.sum(1), 1):
        raise ValueError('mode distributions must include unknown column zero')
    k, dk = local_kernel(points, means, covariance, support_sigma=support_sigma, support_mask=support_mask)
    z = k.sum(1) + unknown_support
    dz = dk.sum(1)
    numerator = k @ q
    numerator[:, 0] += unknown_support
    value = numerator / z[:, None]
    dn = np.einsum('nmd,mc->ncd', dk, q)
    derivative = (dn - value[:, :, None] * dz[:, None, :]) / z[:, None, None]
    return value, derivative


def loss_and_logit_gradient(logits, operator, target, weights, prior, ridge=.001):
    """Fixed local support M=A softmax(theta); area-balanced observation CE."""
    a = np.asarray(operator, np.float64)
    y = np.asarray(target, np.float64)
    w = np.asarray(weights, np.float64)
    if np.any(a < 0) or np.any(y < 0) or np.any(w < 0) or not np.allclose(y.sum(1), 1):
        raise ValueError('invalid local training evidence')
    q = softmax(logits)
    pred = a @ q
    # Unassigned operator mass is explicitly unknown, not a trainable class.
    pred[:, 0] += np.maximum(0., 1. - a.sum(1))
    w = w / max(float(w.sum()), 1e-12)
    safe = np.maximum(pred, 1e-12)
    loss = -np.sum(w[:, None] * y * np.log(safe)) + .5 * ridge * np.sum((logits - prior) ** 2)
    dq = a.T @ (-w[:, None] * y / safe)
    grad = q * (dq - (dq * q).sum(1, keepdims=True)) + ridge * (logits - prior)
    return float(loss), grad


def fit_local_logits(operator, target, weights, initial, *, iterations=3, backtracks=3,
                     step=1., ridge=.001, bound=12.):
    """Deterministic projected descent; never accept a nonfinite/increasing step."""
    theta = np.array(initial, dtype=np.float64, copy=True)
    prior = theta.copy(); history = []
    for _ in range(iterations):
        before, grad = loss_and_logit_gradient(theta, operator, target, weights, prior, ridge)
        history.append(before)
        if not np.isfinite(before) or not np.isfinite(grad).all():
            raise ValueError('nonfinite differentiable field objective')
        grad *= min(1., 10. / max(float(np.linalg.norm(grad)), 1e-12))
        accepted = False
        for attempt in range(backtracks):
            candidate = np.clip(theta - step * (.5 ** attempt) * grad, -bound, bound)
            after, _ = loss_and_logit_gradient(candidate, operator, target, weights, prior, ridge)
            if np.isfinite(after) and after <= before:
                theta = candidate; accepted = True; break
        if not accepted:
            break
    history.append(loss_and_logit_gradient(theta, operator, target, weights, prior, ridge)[0])
    return softmax(theta), history
