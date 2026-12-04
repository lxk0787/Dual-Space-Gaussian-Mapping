"""Metric-resolution occupied-parent support for residual semantic decoding.

This is a prediction-side export policy, not an evaluation-mask change.  The
primary surface owns every point it covers, including an explicit unknown.
Only a distance miss may consult this secondary index, at the *same* metric
gate.  No new instance identity, language feature, or semantic evidence is
created.  The exported samples are transient and must be accounted separately
from the compact Gaussian map.
"""
from __future__ import annotations

import math
from typing import Mapping

import numpy as np
from scipy.spatial import cKDTree


def build_residual_parent_surface(
    ellipsoids: Mapping[str, np.ndarray], *, spacing_m: float,
    extent_sigma: float, max_samples_per_component: int = 1_000_000,
) -> dict:
    """Sample the original dominant-class tangent ellipses without axis caps.

    Grid endpoints, ellipse clipping and the center sample match the legacy
    native sampler; only the per-axis sample-count cap is absent.  The memory
    guard fails explicitly rather than silently enlarging sampling intervals.
    Free and unlabelled occupied components are excluded before sampling.
    """
    if not math.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("spacing_m must be finite and positive")
    if not math.isfinite(extent_sigma) or extent_sigma <= 0:
        raise ValueError("extent_sigma must be finite and positive")
    if max_samples_per_component < 1:
        raise ValueError("max_samples_per_component must be positive")
    ids = np.asarray(ellipsoids["component_ids"])
    labels = np.asarray(ellipsoids["semantic_labels"])
    free = np.asarray(ellipsoids["is_free"])
    means = np.asarray(ellipsoids["means"], np.float64)
    covariance = np.asarray(ellipsoids["covariances"], np.float64)
    n = len(ids)
    if (ids.shape != (n,) or labels.shape != (n,) or free.shape != (n,)
            or means.shape != (n, 3) or covariance.shape != (n, 3, 3)):
        raise ValueError("ellipsoid arrays must align")
    if (ids.dtype.kind not in "iu" or labels.dtype.kind not in "iu"
            or np.any(ids <= 0) or len(np.unique(ids)) != n
            or np.any(labels < 0) or np.any(labels > 65535)):
        raise ValueError("invalid component or semantic IDs")
    if free.dtype.kind != "b" or np.any(labels[free] != 0):
        raise ValueError("free components must be boolean-tagged and unlabelled")
    if not np.all(np.isfinite(means)) or not np.all(np.isfinite(covariance)):
        raise ValueError("non-finite ellipsoid geometry")
    points, classes, parents = [], [], []
    rows = np.flatnonzero((~free) & (labels > 0))
    for row in rows[np.argsort(ids[rows], kind="stable")]:
        cov = covariance[row]
        if not np.allclose(cov, cov.T, atol=1e-7, rtol=1e-6):
            raise ValueError("non-symmetric occupied covariance")
        values, vectors = np.linalg.eigh(cov)
        if values[0] < -1e-6 * max(1.0, float(np.max(np.abs(values)))):
            raise ValueError("non-positive-semidefinite occupied covariance")
        order = np.argsort(values)[::-1]
        axes = vectors[:, order[:2]]
        radii = extent_sigma * np.sqrt(np.maximum(values[order[:2]], 0.0))
        counts = [max(1, int(math.ceil(2.0 * radius / spacing_m)) + 1)
                  for radius in radii]
        if counts[0] * counts[1] + 1 > max_samples_per_component:
            raise ValueError("residual surface sample guard exceeded for component {}"
                             .format(int(ids[row])))
        coordinates = [np.asarray([0.0]) if count == 1 else
                       np.linspace(-radius, radius, count)
                       for count, radius in zip(counts, radii)]
        u, v = np.meshgrid(*coordinates, indexing="ij")
        offsets = np.stack((u.reshape(-1), v.reshape(-1)), axis=1)
        normalized = np.zeros_like(offsets)
        for axis, radius in enumerate(radii):
            if radius > 1e-12:
                normalized[:, axis] = offsets[:, axis] / radius
        offsets = offsets[np.sum(normalized * normalized, axis=1) <= 1 + 1e-12]
        if not np.any(np.all(np.isclose(offsets, 0.0), axis=1)):
            offsets = np.concatenate((np.zeros((1, 2)), offsets))
        xyz = means[row][None] + offsets @ axes.T
        points.append(xyz.astype(np.float32))
        classes.append(np.full(len(xyz), labels[row], np.uint16))
        parents.append(np.full(len(xyz), ids[row], np.uint64))
    return {
        "xyz": np.concatenate(points) if points else np.empty((0, 3), np.float32),
        "labels": np.concatenate(classes) if classes else np.empty(0, np.uint16),
        "component_ids": np.concatenate(parents) if parents else np.empty(0, np.uint64),
    }


class ResidualSemanticProjector:
    """Distance-gated second-tier support; existing labels/identities are safe."""

    def __init__(self, surface: Mapping[str, np.ndarray]) -> None:
        self.xyz = np.array(surface["xyz"], dtype=np.float32, copy=True)
        self.labels = np.array(surface["labels"], copy=True)
        self.component_ids = np.array(surface["component_ids"], copy=True)
        n = len(self.labels)
        if (self.xyz.shape != (n, 3) or self.labels.shape != (n,)
                or self.component_ids.shape != (n,)
                or not np.all(np.isfinite(self.xyz))):
            raise ValueError("invalid residual surface arrays")
        if (self.labels.dtype.kind not in "iu" or np.any(self.labels <= 0)
                or np.any(self.labels > 65535)
                or self.component_ids.dtype.kind not in "iu"
                or np.any(self.component_ids <= 0)):
            raise ValueError("residual surface requires positive class and parent IDs")
        # Parent ID followed by xyz makes construction invariant to input order.
        order = np.lexsort((self.xyz[:, 2], self.xyz[:, 1], self.xyz[:, 0],
                            self.component_ids))
        self.xyz = self.xyz[order]
        self.labels = self.labels[order].astype(np.uint16)
        self.component_ids = self.component_ids[order].astype(np.uint64)
        for array in (self.xyz, self.labels, self.component_ids):
            array.setflags(write=False)
        self.tree = cKDTree(self.xyz) if n else None

    def apply(self, query_xyz, primary_semantic, primary_distance, *,
              max_distance_m: float):
        if not math.isfinite(max_distance_m) or max_distance_m <= 0:
            raise ValueError("max_distance_m must be finite and positive")
        xyz = np.asarray(query_xyz, np.float32)
        semantic = np.asarray(primary_semantic)
        distance = np.asarray(primary_distance)
        if (xyz.shape != (len(semantic), 3) or semantic.ndim != 1
                or distance.shape != semantic.shape
                or not np.all(np.isfinite(xyz)) or np.any(np.isnan(distance))
                or np.any(distance < 0) or semantic.dtype.kind not in "iu"
                or np.any(semantic < 0) or np.any(semantic > 65535)):
            raise ValueError("invalid primary prediction or query arrays")
        output = semantic.copy()
        out_distance = distance.copy()
        rows = np.flatnonzero((semantic == 0) & (distance > max_distance_m))
        diagnostics = {"queried": int(len(rows)), "recovered": 0}
        if self.tree is None or not len(rows):
            return output, out_distance, diagnostics
        distances, indices = self.tree.query(xyz[rows], k=2)
        nearest_distance, nearest = distances[:, 0], indices[:, 0]
        # Exact equidistance: native ID, then canonical source sample index.
        ties = np.flatnonzero((distances[:, 0] == distances[:, 1])
                              & (distances[:, 0] <= max_distance_m))
        for index in ties:
            candidates = np.asarray(self.tree.query_ball_point(
                xyz[rows[index]], np.nextafter(nearest_distance[index], np.inf)),
                np.int64)
            delta = self.xyz[candidates].astype(np.float64) - xyz[rows[index]]
            squared = np.einsum("ij,ij->i", delta, delta)
            ordered = np.lexsort((candidates, self.component_ids[candidates], squared))
            nearest[index] = candidates[ordered[0]]
        valid = nearest_distance <= max_distance_m
        output[rows[valid]] = self.labels[nearest[valid]]
        out_distance[rows[valid]] = nearest_distance[valid]
        diagnostics["recovered"] = int(np.count_nonzero(valid))
        return output, out_distance, diagnostics
