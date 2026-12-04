"""Analytic Gaussian image projection and distribution overlap.

Camera pose is camera-to-world. Covariance describes spatial extent, not a
depth-error variance. Near-plane/behind-camera patches are explicitly invalid.
"""
import numpy as np


def project_gaussians(means, covariances, pose, intrinsics, *, near=.05, pixel_variance=1.):
    means, cov = np.asarray(means, float).reshape(-1, 3), np.asarray(covariances, float).reshape(-1, 3, 3)
    pose, k = np.asarray(pose, float), np.asarray(intrinsics, float)
    if len(means) != len(cov) or pose.shape != (4, 4) or k.shape != (3, 3):
        raise ValueError('aligned Gaussian/camera arrays required')
    if not all(np.isfinite(x).all() for x in (means, cov, pose, k)) or near <= 0 or pixel_variance <= 0:
        raise ValueError('finite geometry and positive projection floors required')
    r = pose[:3, :3]
    # Dataset poses are often decimal-truncated float32. Accept that roundoff,
    # not scale/shear, and preserve the same supplied pose as the replay path.
    if (not np.allclose(r.T @ r, np.eye(3), atol=1e-4, rtol=0)
            or np.linalg.det(r) < 0 or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(k[2], [0, 0, 1]) or k[0, 0] <= 0 or k[1, 1] <= 0):
        raise ValueError('rigid camera-to-world pose and pinhole calibration required')
    camera = (means-pose[:3, 3]) @ r
    cc = np.einsum('ij,njk,kl->nil', r.T, cov, r)
    if not np.allclose(cc, cc.transpose(0, 2, 1), atol=1e-10) or (len(cc) and np.min(np.linalg.eigvalsh(cc)) < -1e-9):
        raise ValueError('positive semidefinite extent covariance required')
    z = camera[:, 2]
    valid = z > near + 2*np.sqrt(np.maximum(cc[:, 2, 2], 0.))
    safe_z = np.where(valid, z, 1.)
    image = camera @ k.T
    uv = image[:, :2]/safe_z[:, None]
    j = (k[None, :2, :] - uv[:, :, None]*k[None, 2, :])/safe_z[:, None, None]
    projected = np.einsum('nij,njk,nlk->nil', j, cc, j) + np.eye(2)*pixel_variance
    uv[~valid] = 0.; projected[~valid] = np.eye(2)*pixel_variance
    return uv, projected, valid


def bhattacharyya_2d(mean, covariance, other_means, other_covariances):
    """BC in [0,1]; squared Hellinger is 1-BC. No Euclidean 3-D pre-gate."""
    a, b = np.asarray(covariance, float), np.asarray(other_covariances, float)
    delta = np.asarray(other_means, float) - np.asarray(mean, float)
    if a.shape != (2, 2) or b.ndim != 3 or b.shape[1:] != (2, 2) or delta.shape != (len(b), 2):
        raise ValueError('aligned 2-D Gaussian arrays required')
    if (not all(np.isfinite(x).all() for x in (a, b, delta))
            or not np.allclose(a, a.T) or not np.allclose(b, b.transpose(0, 2, 1))
            or np.any(np.linalg.eigvalsh(a) <= 0) or np.any(np.linalg.eigvalsh(b) <= 0)):
        raise ValueError('SPD image covariance required')
    average = (a+b)*.5
    sa, da = np.linalg.slogdet(a); sb, db = np.linalg.slogdet(b); sm, dm = np.linalg.slogdet(average)
    if sa <= 0 or np.any(sb <= 0) or np.any(sm <= 0):
        raise ValueError('SPD image covariance required')
    distance = np.einsum('ni,nij,nj->n', delta, np.linalg.inv(average), delta)
    return np.exp(np.minimum(0., -.125*distance + .25*(da+db)-.5*dm))
