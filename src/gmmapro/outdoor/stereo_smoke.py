"""Classical stereo for an input-contract smoke, NEVER a paper depth baseline.

The official FoundationStereo checkpoint is an external prerequisite. This
small sensor-only diagnostic tests whether native ObjectMap runs on dense
registered depth while that prerequisite is unavailable. It is not used to
rank methods or to claim reproduction of FindAnything's accuracy.
"""
from dataclasses import dataclass, asdict

import cv2
import numpy as np

from .stereo_depth import RectifiedStereoCalibration


@dataclass(frozen=True)
class StereoSmokeConfig:
    num_disparities: int = 192
    block_size: int = 5
    uniqueness_ratio: int = 10
    speckle_window_size: int = 100
    speckle_range: int = 2
    disparity_difference: int = 1
    max_depth_m: float = 10.

    def __post_init__(self):
        if (self.num_disparities <= 0 or self.num_disparities % 16 or
                self.block_size < 1 or self.block_size % 2 != 1 or
                min(self.uniqueness_ratio, self.speckle_window_size, self.speckle_range) < 0 or
                not np.isfinite(self.max_depth_m) or self.max_depth_m <= 0):
            raise ValueError("invalid fixed stereo smoke configuration")

    def opencv_arguments(self):
        # OpenCV's standard smoothness scaling for one-channel input. These
        # settings are sensor-contract diagnostics, not GT-selected parameters.
        area = self.block_size**2
        return dict(minDisparity=0, numDisparities=self.num_disparities,
            blockSize=self.block_size, P1=8*area, P2=32*area,
            disp12MaxDiff=self.disparity_difference, preFilterCap=31,
            uniquenessRatio=self.uniqueness_ratio,
            speckleWindowSize=self.speckle_window_size, speckleRange=self.speckle_range,
            mode=cv2.STEREO_SGBM_MODE_SGBM)


def stereo_smoke_depth(left, right, calibration: RectifiedStereoCalibration,
                       config=StereoSmokeConfig()):
    left, right = np.asarray(left), np.asarray(right)
    if (left.shape != right.shape or left.ndim != 3 or left.shape[2] != 3 or
            left.dtype != np.uint8 or right.dtype != np.uint8 or
            left.shape[1] <= config.num_disparities + config.block_size):
        raise ValueError("matched native-resolution uint8 BGR images required")
    gray_left = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
    matcher = cv2.StereoSGBM_create(**config.opencv_arguments())
    disparity = matcher.compute(gray_left, gray_right).astype(np.float32)/16.
    disparity[disparity < 0] = np.nan  # explicit SGBM invalid sentinel
    depth = calibration.depth(disparity, max_depth_m=config.max_depth_m)
    return depth, {"algorithm":"OpenCV StereoSGBM, smoke only; NOT FoundationStereo",
        "config":asdict(config),"opencv_arguments":config.opencv_arguments(),
        "opencv_version":cv2.__version__,"valid_pixels":int(np.isfinite(depth).sum()),
        "valid_fraction":float(np.isfinite(depth).mean()),"depth_quantity":"camera_z_metres"}
