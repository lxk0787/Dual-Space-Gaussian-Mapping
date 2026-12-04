"""Metric rectified-stereo calibration contract, independent of any network/GT."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RectifiedStereoCalibration:
    focal_x: float
    baseline_m: float
    principal_x_offset: float

    def __post_init__(self):
        if (not np.isfinite([self.focal_x, self.baseline_m, self.principal_x_offset]).all()
                or self.focal_x <= 0 or self.baseline_m <= 0):
            raise ValueError("finite positive focal length/baseline required")

    @classmethod
    def from_projection(cls, left, right):
        left, right = np.asarray(left, np.float64), np.asarray(right, np.float64)
        if (left.shape != (3, 4) or right.shape != (3, 4)
                or not np.isfinite(left).all() or not np.isfinite(right).all()):
            raise ValueError("finite 3x4 rectified projection matrices required")
        kl, kr = left[:, :3], right[:, :3]
        for k in (kl, kr):
            if (not np.allclose(k[2], [0, 0, 1]) or k[0, 0] <= 0 or k[1, 1] <= 0
                    or not np.allclose([k[0, 1], k[1, 0]], 0)):
                raise ValueError("pinhole intrinsics required")
        if not np.allclose([kl[0, 0], kl[1, 1], kl[1, 2]],
                           [kr[0, 0], kr[1, 1], kr[1, 2]], atol=1e-5):
            raise ValueError("stereo disparity requires matched rectified focal lengths and row principal points")
        tl, tr = np.linalg.solve(kl, left[:, 3]), np.linalg.solve(kr, right[:, 3])
        if not np.allclose(tl[1:], tr[1:], atol=1e-5):
            raise ValueError("baseline must be along rectified x")
        baseline = float(tl[0] - tr[0])
        if baseline <= 0:
            raise ValueError("left/right reversed or degenerate stereo baseline")
        return cls(float(kl[0, 0]), baseline, float(kl[0, 2] - kr[0, 2]))

    def depth(self, disparity, *, scale=1., max_depth_m=None, remove_invisible=True):
        """d=u_left-u_right, z=fx*b/(d-(cx_left-cx_right)). Invalid is NaN.

        `scale` is the image resize factor used for disparity inference; both fx
        and principal offset scale, while the metric baseline does not.
        """
        disparity = np.asarray(disparity, dtype=np.float64)
        if disparity.ndim != 2 or not np.isfinite(scale) or scale <= 0:
            raise ValueError("2D disparity and finite positive scale required")
        if max_depth_m is not None and (not np.isfinite(max_depth_m) or max_depth_m <= 0):
            raise ValueError("positive finite maximum depth required")
        denominator = disparity - self.principal_x_offset * scale
        valid = np.isfinite(denominator) & (denominator > 0)
        if remove_invisible:
            right_u = np.arange(disparity.shape[1])[None, :] - disparity
            valid &= (right_u >= 0) & (right_u < disparity.shape[1])
        result = np.full(disparity.shape, np.nan, np.float32)
        with np.errstate(over="ignore", under="ignore"):
            result[valid] = (self.focal_x * scale * self.baseline_m / denominator[valid]).astype(np.float32)
        result[~np.isfinite(result) | (result <= 0)] = np.nan
        if max_depth_m is not None:
            result[result > max_depth_m] = np.nan
        return result
