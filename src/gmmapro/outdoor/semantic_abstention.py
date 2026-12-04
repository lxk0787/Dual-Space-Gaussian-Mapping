"""Causal, short-lived coarse-vote abstention; never propagates fine labels.

The memory contains only genuine fine predictions and sensor surface points.
No GT, object IDs, embeddings, Gaussian ownership, or accumulated pseudo-labels.
"""
from dataclasses import replace
import time

import numpy as np

from .semantic_map import SemanticPrediction, depth_to_world


class RecentFineSupport:
    def __init__(self, parent_labels, *, max_age=1, pixel_radius=1,
                 depth_absolute_m=0.1, depth_relative=0.01, max_points=20000):
        if (max_age != 1 or pixel_radius not in (0, 1) or max_points < 1
                or int(max_points) != max_points
                or not np.isfinite(depth_absolute_m) or depth_absolute_m <= 0
                or not np.isfinite(depth_relative) or depth_relative < 0):
            raise ValueError("invalid bounded fine-support configuration")
        self.parents = {int(k): tuple(int(p) for p in v) for k, v in parent_labels.items()}
        if not self.parents or any(k <= 0 or not v or k in v or min(v) <= 0
                                   for k, v in self.parents.items()):
            raise ValueError("fine support requires positive, distinct parent classes")
        self.pixel_radius = int(pixel_radius)
        self.depth_absolute_m = float(depth_absolute_m)
        self.depth_relative = float(depth_relative)
        self.max_points = int(max_points)
        self.xyz = np.empty((0, 3), np.float64)
        self.labels = np.empty(0, np.uint16)
        self.last_frame_id = None
        self.calls = 0
        self.fresh_call = -10
        self.stats = dict(frames=0, fresh_frames=0, abstained_pixels=0,
                          peak_buffer_bytes=0, processing_s=0.0)

    def apply(self, frame, prediction: SemanticPrediction, *, fresh: bool):
        start = time.perf_counter()
        if self.last_frame_id is not None and frame.frame_id <= self.last_frame_id:
            raise ValueError("fine-support frames must be strictly increasing")
        if prediction.labels.shape != frame.depth_m.shape:
            raise ValueError("fine-support prediction and depth must align")
        self.last_frame_id = frame.frame_id
        self.calls += 1
        self.stats['frames'] += 1
        abstain = np.zeros(frame.depth_m.shape, bool)
        if fresh:
            # Replace, including with an empty observation: no self-renewal.
            valid = (np.isfinite(frame.depth_m) & (frame.depth_m > 0)
                     & np.isin(prediction.labels, tuple(self.parents))
                     & (prediction.confidence > 0))
            if prediction.semantic_abstain is not None:
                valid &= ~prediction.semantic_abstain
            indices = np.flatnonzero(valid)
            if len(indices) > self.max_points:
                indices = indices[np.linspace(0, len(indices)-1, self.max_points, dtype=int)]
            self.xyz = np.ascontiguousarray(depth_to_world(frame).reshape(-1, 3)[indices], dtype=np.float64)
            self.labels = np.ascontiguousarray(prediction.labels.ravel()[indices], dtype=np.uint16)
            self.fresh_call = self.calls
            self.stats['fresh_frames'] += 1
        elif self.calls - self.fresh_call == 1 and len(self.xyz):
            # World -> current camera; visibility uses current measured depth.
            pose = np.asarray(frame.world_from_camera, np.float64)
            camera = (self.xyz - pose[:3, 3]) @ pose[:3, :3]
            valid = np.isfinite(camera).all(axis=1) & (camera[:, 2] > 0)
            camera, labels = camera[valid], self.labels[valid]
            z = camera[:, 2]
            projected = camera @ np.asarray(frame.intrinsics).T
            uv = projected[:, :2] / projected[:, 2:3]
            h, w = frame.depth_m.shape
            margin = self.pixel_radius + 1
            inside = ((uv[:, 0] >= -margin) & (uv[:, 0] < w+margin)
                      & (uv[:, 1] >= -margin) & (uv[:, 1] < h+margin))
            uv, z, labels = np.rint(uv[inside]).astype(np.int64), z[inside], labels[inside]
            for dy in range(-self.pixel_radius, self.pixel_radius+1):
                for dx in range(-self.pixel_radius, self.pixel_radius+1):
                    x, y = uv[:, 0]+dx, uv[:, 1]+dy
                    keep = (x >= 0) & (x < w) & (y >= 0) & (y < h)
                    x, y, depth, fine = x[keep], y[keep], z[keep], labels[keep]
                    measured = frame.depth_m[y, x]
                    consistent = (np.isfinite(measured) & (measured > 0)
                                  & (np.abs(measured-depth) <= self.depth_absolute_m + self.depth_relative*measured))
                    for label, parents in self.parents.items():
                        ok = consistent & (fine == label) & np.isin(prediction.labels[y, x], parents)
                        abstain[y[ok], x[ok]] = True
        else:
            self.xyz = np.empty((0, 3), np.float64)
            self.labels = np.empty(0, np.uint16)
        self.stats['abstained_pixels'] += int(abstain.sum())
        self.stats['peak_buffer_bytes'] = max(self.stats['peak_buffer_bytes'], self.xyz.nbytes+self.labels.nbytes)
        self.stats['processing_s'] += time.perf_counter() - start
        if prediction.semantic_abstain is not None:
            abstain |= prediction.semantic_abstain
        return replace(prediction, semantic_abstain=abstain)
