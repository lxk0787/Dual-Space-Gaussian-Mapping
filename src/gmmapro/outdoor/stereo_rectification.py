"""Exact rectification of KITTI's published P2/P3 translation residuals.

Input images are undistorted, projections K[I|t] share parallel axes. P2/P3
may nevertheless include millimetre y/z translation. Rectify this actual pair
instead of silently pretending the baseline is exactly horizontal. Restore
depth to the ORIGINAL left-camera grid and camera-z units for RGB-D consumers.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .stereo_depth import RectifiedStereoCalibration


@dataclass
class StereoPairRectification:
    intrinsics_left: np.ndarray
    rotation_left: np.ndarray
    rotation_right: np.ndarray
    projection_left: np.ndarray
    projection_right: np.ndarray
    maps_left: tuple
    maps_right: tuple
    restore_map: tuple
    native_ray_rectified_z: np.ndarray
    image_size: tuple
    translation_right_from_left: np.ndarray

    @classmethod
    def from_projection(cls, left, right, image_size):
        left,right=np.asarray(left,np.float64),np.asarray(right,np.float64)
        if (left.shape!=(3,4) or right.shape!=(3,4) or
                not np.isfinite(left).all() or not np.isfinite(right).all() or
                len(image_size)!=2 or any(int(s)!=s or s<=0 for s in image_size)):
            raise ValueError("finite 3x4 KITTI projections and positive native image size required")
        kl,kr=left[:,:3].copy(),right[:,:3].copy()
        for k in (kl,kr):
            if (not np.allclose(k[2],[0,0,1]) or k[0,0]<=0 or k[1,1]<=0 or
                    not np.allclose([k[0,1],k[1,0]],0)):
                raise ValueError("undistorted parallel pinhole input required")
        tl,tr=np.linalg.solve(kl,left[:,3]),np.linalg.solve(kr,right[:,3])
        translation=tr-tl
        if translation[0]>=0 or abs(translation[0])<=abs(translation[1]):
            raise ValueError("ordered predominantly horizontal stereo pair required")
        h,w=(int(s) for s in image_size)
        r1,r2,p1,p2,_,_,_=cv2.stereoRectify(kl,None,kr,None,(w,h),np.eye(3),translation,
            flags=cv2.CALIB_ZERO_DISPARITY,alpha=0,newImageSize=(w,h))
        # Must now satisfy the stricter metric disparity contract.
        RectifiedStereoCalibration.from_projection(p1,p2)
        maps1=cv2.initUndistortRectifyMap(kl,None,r1,p1,(w,h),cv2.CV_32FC1)
        maps2=cv2.initUndistortRectifyMap(kr,None,r2,p2,(w,h),cv2.CV_32FC1)
        yy,xx=np.indices((h,w),dtype=np.float64)
        native_ray=np.stack((xx,yy,np.ones_like(xx)),axis=-1)@np.linalg.inv(kl).T
        rectified_ray=native_ray@r1.T
        projected=rectified_ray@p1[:,:3].T
        restore=(np.asarray(projected[:,:,0]/projected[:,:,2],np.float32),
                 np.asarray(projected[:,:,1]/projected[:,:,2],np.float32))
        return cls(kl,r1,r2,p1,p2,maps1,maps2,restore,rectified_ray[:,:,2],(h,w),translation)

    @property
    def calibration(self):
        return RectifiedStereoCalibration.from_projection(self.projection_left,self.projection_right)

    def images(self,left,right):
        if left.shape[:2]!=self.image_size or right.shape!=left.shape:
            raise ValueError("stereo input resolution mismatch")
        return tuple(cv2.remap(image,*maps,interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,borderValue=0)
            for image,maps in ((left,self.maps_left),(right,self.maps_right)))

    def restore_depth(self,rectified_depth,*,max_depth_m):
        depth=np.asarray(rectified_depth,np.float32)
        if depth.shape!=self.image_size or not np.isfinite(max_depth_m) or max_depth_m<=0:
            raise ValueError("native-sized rectified depth and finite range required")
        # Nearest sampling does not blend foreground/background disparity or
        # fill invalid holes. z_rect = z_original * (R_left @ native_ray).z.
        sampled=cv2.remap(depth,*self.restore_map,interpolation=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,borderValue=float('nan'))
        with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
            native=np.asarray(sampled/self.native_ray_rectified_z,np.float32)
        native[(self.native_ray_rectified_z<=0)|~np.isfinite(native)|(native<=0)|(native>max_depth_m)]=np.nan
        return native

    def manifest(self):
        return {"schema":"stereo-pair-rerectification-v1","input":"undistorted KITTI K[I|t] pair",
            "translation_right_from_left":self.translation_right_from_left.tolist(),
            "rotation_left":self.rotation_left.tolist(),"rotation_right":self.rotation_right.tolist(),
            "projection_left":self.projection_left.tolist(),"projection_right":self.projection_right.tolist(),
            "flags":"CALIB_ZERO_DISPARITY","alpha":0,"image_size":list(self.image_size),
            "rgb_interpolation":"linear","depth_restore_interpolation":"nearest; invalid remains invalid",
            "output":"original left-camera resolution, axes and camera-z metres"}
