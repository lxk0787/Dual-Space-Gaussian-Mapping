"""Sensor-only, aspect-conditioned crops for fixed-grid eSAM traces.

Keep the global proposal pass for large/nonconvex objects. Additional overlapping
crops preserve the traced aspect ratio and reject internally truncated objects.
No depth, class, instance, or semantic ground truth is accepted by this module.
"""
import math
import numpy as np


def canonical_crop_boxes(image_hw, canonical_hw, overlap=0.25):
    h, w = (int(v) for v in image_hw)
    ch, cw = (int(v) for v in canonical_hw)
    if min(h, w, ch, cw) <= 0 or not 0 <= overlap < 1:
        raise ValueError("positive image dimensions and overlap in [0,1) required")
    global_box = (0, 0, w, h)
    if w * ch >= h * cw:
        extent, length = min(w, max(1, round(h * cw / ch))), w
        horizontal = True
    else:
        extent, length = min(h, max(1, round(w * ch / cw))), h
        horizontal = False
    if extent == length:
        return (global_box,)
    stride = max(1, int(extent * (1 - overlap)))
    count = int(math.ceil((length - extent) / stride)) + 1
    # An explicit upper bound prevents accidental unbounded work on panoramas.
    if count > 16:
        raise ValueError("more than 16 aspect-preserving crops; explicit new protocol required")
    starts = np.rint(np.linspace(0, length - extent, count)).astype(int)
    boxes = [(int(x), 0, int(x) + extent, h) if horizontal
             else (0, int(x), w, int(x) + extent) for x in starts]
    return (global_box,) + tuple(dict.fromkeys(boxes))


def restore_crop_proposals(adapter, masks, boxes, crop_box, image_hw, edge_tolerance_px=20.):
    """Restore masks; SAM-style reject near internal crop edges, not image edges."""
    if not np.isfinite(edge_tolerance_px) or edge_tolerance_px < 0:
        raise ValueError("finite nonnegative edge tolerance required")
    h, w = (int(v) for v in image_hw)
    x0, y0, x1, y1 = (int(v) for v in crop_box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("crop must lie within image")
    local_masks, local_boxes = adapter.restore(masks, boxes, (y1-y0, x1-x0))
    global_boxes = local_boxes + np.array([x0, y0, x0, y0], np.float32)
    near_crop = np.isclose(global_boxes, np.array(crop_box)[None, :], atol=edge_tolerance_px, rtol=0)
    near_image = np.isclose(global_boxes, np.array([0, 0, w, h])[None, :], atol=edge_tolerance_px, rtol=0)
    keep = ~np.any(near_crop & ~near_image, axis=1)
    restored = np.zeros((int(keep.sum()), h, w), bool)
    restored[:, y0:y1, x0:x1] = local_masks[keep]
    return restored, global_boxes[keep], keep
