"""Compare Gaussian depth on common image support, not moving crop centroids.

This is a depth-equipped adaptation, not G2SR's learned 2-D splat detector or
UfM*'s published W2 uncertainty estimator. Geometry covariance describes surface
extent. It must not be mistaken for calibrated sensor noise.
"""
import numpy as np


def image_depth_gaussian(mean, covariance, pose, intrinsics):
    """First-order joint (u, v, camera-z) moments of an observed 3-D patch."""
    mean, covariance = np.asarray(mean, float), np.asarray(covariance, float)
    pose, k = np.asarray(pose, float), np.asarray(intrinsics, float)
    if (mean.shape != (3,) or covariance.shape != (3, 3) or pose.shape != (4, 4)
            or k.shape != (3, 3) or not all(np.isfinite(a).all() for a in (mean, covariance, pose, k))
            or not np.allclose(covariance, covariance.T)
            or np.linalg.eigvalsh(covariance).min() < -1e-10
            or not np.allclose(pose[:3,:3].T @ pose[:3,:3], np.eye(3), atol=1e-4)
            or not np.allclose(k[2], [0,0,1])):
        raise ValueError('invalid Gaussian/camera')
    rotation = pose[:3,:3]
    center = (mean-pose[:3,3]) @ rotation
    if center[2] <= 0:
        raise ValueError('patch behind camera')
    uv = (k @ center)[:2] / center[2]
    jacobian = np.vstack(((k[:2]-uv[:,None]*k[2])/center[2], [0,0,1]))
    joint = jacobian @ (rotation.T @ covariance @ rotation) @ jacobian.T
    # Tiny numerical regularization, NOT the 1-pixel display blur: the latter
    # would bias a tilted plane's conditional depth slope toward zero.
    joint[:2,:2] += np.eye(2)*1e-9
    return np.r_[uv, center[2]], joint


def conditional_depth(mean, covariance, pixels):
    mean, covariance, pixels = np.asarray(mean), np.asarray(covariance), np.asarray(pixels)
    slope = np.linalg.solve(covariance[:2,:2], covariance[:2,2])
    return mean[2] + (pixels-mean[:2]) @ slope


def common_depth_disagreement(mean_a, cov_a, mean_b, cov_b, pose, intrinsics):
    """Median squared depth disagreement on common finite 2-sigma support.

    Correspondence is supplied by image overlap, never a depth-error rejection.
    None means no shared image support, not evidence that two depths agree.
    """
    ma, ca = image_depth_gaussian(mean_a, cov_a, pose, intrinsics)
    mb, cb = image_depth_gaussian(mean_b, cov_b, pose, intrinsics)
    center = .5*(ma[:2]+mb[:2])
    eig, axes = np.linalg.eigh(.5*(ca[:2,:2]+cb[:2,:2]))
    delta = axes @ np.diag(np.sqrt(np.maximum(eig, 0.)))
    pixels = np.vstack((center, center+delta.T, center-delta.T))
    keep = np.ones(len(pixels), bool)
    for mean, cov in ((ma, ca), (mb, cb)):
        d = pixels-mean[:2]
        keep &= np.einsum('ni,ij,nj->n', d, np.linalg.inv(cov[:2,:2]), d) <= 4.
    if not keep.any():
        return None
    depth_a = conditional_depth(ma, ca, pixels[keep])
    depth_b = conditional_depth(mb, cb, pixels[keep])
    return float(np.median((depth_a-depth_b)**2))
