"""Read-only oracle diagnostic of a frozen labelled evaluation surface.

GT is used solely to ask whether the correct class *already exists* nearby.
The resulting category must never be consumed by a map decoder or tuning on a
held-out split. A missing sample is not proof of missing continuous geometry.
"""
import numpy as np
from scipy.spatial import cKDTree


CATEGORY_NAMES = (
    "ignored_gt", "correct", "no_sample_within_radius",
    "competing_correct_class_support", "no_correct_class_support",
)


class SurfaceErrorAudit:
    def __init__(self, surface_xyz, official_labels, max_distance_m):
        points = np.asarray(surface_xyz, np.float64)
        labels = np.asarray(official_labels)
        if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                or labels.shape != (len(points),) or labels.dtype.kind not in "iu"
                or np.any(labels < 0) or np.any(labels > 19)
                or not np.isfinite(max_distance_m) or max_distance_m <= 0):
            raise ValueError("finite surface and official 0..19 integer labels/radius required")
        self.radius = float(max_distance_m)
        self.tree = cKDTree(points) if len(points) else None
        self.labels = labels.copy()
        self.class_trees = {int(c): cKDTree(points[labels == c])
                            for c in np.unique(labels) if c > 0}

    def classify(self, query_xyz, official_gt):
        points = np.asarray(query_xyz, np.float64)
        target = np.asarray(official_gt)
        if (points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all()
                or target.shape != (len(points),) or target.dtype.kind not in "iu"
                or np.any(target < 0) or np.any(target > 19)):
            raise ValueError("finite query and aligned official 0..19 GT required")
        prediction = np.zeros(len(points), np.uint16)
        distance = np.full(len(points), np.inf)
        if self.tree is not None and len(points):
            distance, nearest = self.tree.query(points, k=1, workers=1)
            covered = distance <= self.radius
            prediction[covered] = self.labels[nearest[covered]]
        else:
            covered = np.zeros(len(points), bool)
        codes = np.zeros(len(points), np.uint8)
        valid = target > 0
        codes[valid & (prediction == target)] = 1
        codes[valid & ~covered] = 2
        wrong_covered = valid & covered & (prediction != target)
        codes[wrong_covered] = 4
        # This query uses GT and is intentionally diagnostic, not a proposed
        # prediction. Do not expose a "corrected" label vector from this API.
        for class_id in sorted(self.class_trees):
            indices = np.flatnonzero(wrong_covered & (target == class_id))
            if not len(indices):
                continue
            correct_distance, _ = self.class_trees[class_id].query(points[indices], k=1, workers=1)
            codes[indices[correct_distance <= self.radius]] = 3
        return codes, prediction, distance


def class_category_counts(official_gt, codes):
    target, codes = np.asarray(official_gt), np.asarray(codes)
    if (target.ndim != 1 or codes.shape != target.shape or target.dtype.kind not in "iu"
            or codes.dtype.kind not in "iu" or np.any(target < 0) or np.any(target > 19)
            or np.any(codes < 0) or np.any(codes >= len(CATEGORY_NAMES))
            or np.any((target == 0) != (codes == 0))):
        raise ValueError("aligned official labels and exhaustive diagnostic codes required")
    result = np.zeros((19, len(CATEGORY_NAMES)-1), np.int64)
    valid = target > 0
    np.add.at(result, (target[valid]-1, codes[valid]-1), 1)
    return result
