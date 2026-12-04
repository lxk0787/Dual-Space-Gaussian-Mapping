"""Versioned external/internal coordinate contracts for FindAnything traces.

The fast trace halves RGB before its fixed 320x240 prompt lattice, then doubles
output masks but NOT boxes. Its valid external input is therefore 640x480.
The older ``traced-canonical`` policy is retained only for exact reproduction.
"""
import cv2
import numpy as np

TRACE_INPUT_SIZES = {
    "428d6c0409fffa6f9b5ce713ca635d22b2f4800817c1e4daed323d5c2e38735e": (480, 640),
    "dd76bfa171b70ea580be5361c04f936051f1be5780e57e369c310c8610c24d0f": (240, 320),
}
FAST_SHA = "dd76bfa171b70ea580be5361c04f936051f1be5780e57e369c310c8610c24d0f"
VERIFIED_EXTERNAL_SIZES = {sha: (480, 640) for sha in TRACE_INPUT_SIZES}


class EsamInputAdapter:
    def __init__(self, model_sha256, policy="native"):
        if policy not in ("native", "traced-canonical", "trace-verified"):
            raise ValueError("explicit eSAM input policy required")
        if policy!="native" and model_sha256 not in TRACE_INPUT_SIZES:
            raise ValueError("unknown trace; refuse guessing canonical prompt grid")
        self.policy=policy
        self.size=TRACE_INPUT_SIZES.get(model_sha256) if policy=="traced-canonical" else None
        if policy=="trace-verified":
            self.size=VERIFIED_EXTERNAL_SIZES[model_sha256]
        self.box_to_external_scale = 2.0 if policy=="trace-verified" and model_sha256==FAST_SHA else 1.0
        self.model_sha256=model_sha256

    def prepare(self, rgb):
        image=np.asarray(rgb)
        if image.ndim!=3 or image.shape[2]!=3 or image.dtype!=np.uint8:
            raise ValueError("uint8 HWC RGB required")
        if self.size is None:return image
        return cv2.resize(image,(self.size[1],self.size[0]),interpolation=cv2.INTER_LINEAR)

    def restore(self, masks, boxes, original_shape):
        masks=np.asarray(masks,bool);boxes=np.asarray(boxes,np.float32)
        if masks.ndim!=3 or boxes.shape!=(len(masks),4):
            raise ValueError("aligned NxHxW masks and Nx4 boxes required")
        h,w=original_shape
        if self.size is None:
            if masks.shape[1:]!=(h,w):raise ValueError("native trace output-grid mismatch")
            return masks,boxes
        if masks.shape[1:]!=self.size:raise ValueError("canonical trace output-grid mismatch")
        restored=np.empty((len(masks),h,w),bool)
        for i,mask in enumerate(masks):
            restored[i]=cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST)>0
        scaled=boxes*self.box_to_external_scale*np.asarray([w/self.size[1],h/self.size[0],w/self.size[1],h/self.size[0]],np.float32)
        return restored,scaled

    def manifest(self):
        return dict(policy=self.policy,model_sha256=self.model_sha256,
            canonical_hw=None if self.size is None else list(self.size),
            contract_version=2 if self.policy=="trace-verified" else 1,
            known_legacy_fast_contract_error=self.policy=="traced-canonical" and self.model_sha256==FAST_SHA,
            traced_internal_rgb_scale=0.5 if self.model_sha256==FAST_SHA else 1.0,
            output_box_to_external_scale=self.box_to_external_scale,
            rgb_resize="bilinear" if self.size else "none",mask_restore="nearest" if self.size else "none",
            nms="unchanged official NMS on network-coordinate boxes BEFORE restoration",
            geometry_depth_intrinsics_pose_changed=False)
