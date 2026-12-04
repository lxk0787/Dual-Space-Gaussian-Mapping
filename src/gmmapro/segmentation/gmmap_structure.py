"""Project occupied GMMap components into boundary-preserving 2D regions.

The Gaussian component graph is geometry-only: it never reads instance IDs,
semantic embeddings, TSDF labels, or ground truth.  Components are connected
when their adaptive spatial support overlaps and their tangent planes agree.
CropFormer entities are fused with those structural regions only afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


class GMMapStructureCache:
    """Content-addressed cache for stable-component geometry and graph roots."""

    def __init__(self) -> None:
        self.components: Dict[int, Tuple[Tuple[Any, ...], Dict[str, Any]]] = {}
        self.graphs: Dict[Tuple[Any, ...], Tuple[Dict[int, int], int, int]] = {}
        self.component_hits = 0
        self.component_misses = 0
        self.graph_hits = 0
        self.graph_misses = 0

    @staticmethod
    def signature(raw: Mapping[str, Any], regularizer: float) -> Tuple[Any, ...]:
        mean = np.asarray(raw["mean"], dtype=np.float64).reshape(3)
        covariance = np.asarray(raw["covariance"], dtype=np.float64).reshape(9)
        return (
            float(regularizer), *mean.tolist(), *covariance.tolist(),
            float(raw.get("occupancy_mean", 1.0)),
            float(raw.get("occupancy_variance", 0.0)),
            int(raw.get("measurement_count", 1)),
            float(raw.get("boundary_strength", 0.0)),
            bool(raw.get("is_free", False)),
        )

    def prune(self, retained_ids: Iterable[int]) -> None:
        retained = {int(value) for value in retained_ids}
        for component_id in tuple(self.components):
            if component_id not in retained:
                del self.components[component_id]
        if len(self.graphs) > 16:
            self.graphs.clear()

    def statistics(self) -> Dict[str, int]:
        return {
            "structure_component_cache_hits": self.component_hits,
            "structure_component_cache_misses": self.component_misses,
            "structure_graph_cache_hits": self.graph_hits,
            "structure_graph_cache_misses": self.graph_misses,
            "structure_component_cache_entries": len(self.components),
            "structure_graph_cache_entries": len(self.graphs),
        }


@dataclass(frozen=True)
class GMMapStructureConfig:
    support_mahalanobis_squared: float = 9.0
    covariance_regularizer: float = 1.0e-6
    graph_k_neighbors: int = 8
    graph_radius_scale: float = 2.5
    graph_normal_cosine: float = 0.88
    graph_max_scale_ratio: float = 6.0
    graph_plane_distance_m: float = 0.08
    graph_mahalanobis_squared: float = 6.0
    boundary_strength_cut: float = 0.75
    minimum_region_pixels: int = 100
    minimum_component_reliability: float = 1.0e-6

    def __post_init__(self):
        if self.support_mahalanobis_squared <= 0.0:
            raise ValueError("support Mahalanobis threshold must be positive")
        if self.covariance_regularizer <= 0.0:
            raise ValueError("covariance regularizer must be positive")
        if self.graph_k_neighbors <= 0 or self.graph_radius_scale <= 0.0:
            raise ValueError("invalid Gaussian graph neighborhood")
        if not 0.0 <= self.graph_normal_cosine <= 1.0:
            raise ValueError("normal cosine must be in [0, 1]")
        if self.graph_max_scale_ratio < 1.0:
            raise ValueError("scale ratio must be at least one")
        if self.graph_plane_distance_m < 0.0:
            raise ValueError("plane distance must be non-negative")
        if self.graph_mahalanobis_squared <= 0.0:
            raise ValueError("graph Mahalanobis threshold must be positive")
        if not 0.0 <= self.boundary_strength_cut <= 1.0:
            raise ValueError("boundary strength cut must be in [0, 1]")
        if self.minimum_region_pixels <= 0:
            raise ValueError("minimum region size must be positive")


@dataclass(frozen=True)
class StructuralRegionResult:
    label_map: np.ndarray
    component_map: np.ndarray
    support_map: np.ndarray
    region_components: Mapping[int, Tuple[int, ...]]
    statistics: Mapping[str, int]


@dataclass(frozen=True)
class EntityFusionConfig:
    policy: str = "adaptive"
    minimum_entity_pixels: int = 100
    minimum_intersection_pixels: int = 64
    minimum_crop_fraction: float = 0.05
    minimum_region_purity: float = 0.30
    adaptive_split_crop_fraction: float = 0.18
    adaptive_split_region_purity: float = 0.45
    adaptive_split_combined_coverage: float = 0.70
    adaptive_boundary_band_pixels: int = 3
    union_minimum_crop_coverage: float = 0.50
    union_minimum_region_purity: float = 0.60
    union_maximum_expansion_ratio: float = 1.35
    # Confidence-gated product-of-experts fusion: CropFormer supplies the
    # category-agnostic object prior, while relative occupied-GMM likelihood
    # can alter only a narrow boundary band.  This delays hard splits until
    # multiple structural regions have persistent, high-quality support.
    confidence_minimum_support: float = 0.25
    confidence_minimum_joint: float = 0.45
    confidence_split_joint: float = 0.55
    confidence_split_combined_coverage: float = 0.70
    confidence_boundary_band_pixels: int = 3
    confidence_expansion_support: float = 0.45
    confidence_maximum_expansion_ratio: float = 1.20
    retain_unsupported_crop: bool = True

    def __post_init__(self):
        if self.policy not in (
            "cropformer", "intersection", "union", "adaptive", "confidence_gated"
        ):
            raise ValueError("unknown entity fusion policy: {}".format(self.policy))
        if self.minimum_entity_pixels <= 0 or self.minimum_intersection_pixels <= 0:
            raise ValueError("fusion pixel thresholds must be positive")
        for name in (
            "minimum_crop_fraction",
            "minimum_region_purity",
            "adaptive_split_crop_fraction",
            "adaptive_split_region_purity",
            "adaptive_split_combined_coverage",
            "union_minimum_crop_coverage",
            "union_minimum_region_purity",
            "confidence_minimum_support",
            "confidence_minimum_joint",
            "confidence_split_joint",
            "confidence_split_combined_coverage",
            "confidence_expansion_support",
        ):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError("{} must be in [0, 1]".format(name))
        if self.union_maximum_expansion_ratio < 1.0:
            raise ValueError("union expansion ratio must be at least one")
        if self.adaptive_boundary_band_pixels < 0:
            raise ValueError("adaptive boundary band must be non-negative")
        if self.confidence_boundary_band_pixels < 0:
            raise ValueError("confidence boundary band must be non-negative")
        if self.confidence_maximum_expansion_ratio < 1.0:
            raise ValueError("confidence expansion ratio must be at least one")


@dataclass(frozen=True)
class FusedEntity:
    entity_id: int
    source_cropformer_id: int
    structural_region_ids: Tuple[int, ...]
    mask: np.ndarray
    overlap_score: float
    operation: str


@dataclass(frozen=True)
class EntityFusionResult:
    label_map: np.ndarray
    entities: Tuple[FusedEntity, ...]
    statistics: Mapping[str, Any]


class _UnionFind:
    def __init__(self, values):
        self.parent = {int(value): int(value) for value in values}

    def find(self, value):
        value = int(value)
        parent = self.parent[value]
        while parent != self.parent[parent]:
            parent = self.parent[parent]
        while self.parent[value] != parent:
            following = self.parent[value]
            self.parent[value] = parent
            value = following
        return parent

    def union(self, first, second):
        first, second = self.find(first), self.find(second)
        if first == second:
            return first
        canonical, absorbed = sorted((first, second))
        self.parent[absorbed] = canonical
        return canonical


def _component_arrays(
    components: Sequence[Mapping[str, Any]], regularizer: float,
    cache: GMMapStructureCache | None = None,
):
    retained = []
    for raw in components:
        if bool(raw.get("is_free", False)):
            continue
        component_id = int(raw["component_id"])
        signature = (
            cache.signature(raw, regularizer) if cache is not None else None
        )
        cached = cache.components.get(component_id) if cache is not None else None
        if cached is not None and cached[0] == signature:
            cache.component_hits += 1
            retained.append(dict(cached[1]))
            continue
        if cache is not None:
            cache.component_misses += 1
        mean = np.asarray(raw["mean"], dtype=np.float64).reshape(3)
        covariance = np.asarray(raw["covariance"], dtype=np.float64).reshape(3, 3)
        covariance = 0.5 * (covariance + covariance.T)
        covariance.flat[::4] += regularizer
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance)):
            continue
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        if eigenvalues[0] <= 0.0:
            continue
        item = {
                "id": component_id,
                "mean": mean,
                "covariance": covariance,
                "eigenvalues": eigenvalues,
                "normal": eigenvectors[:, 0],
                "scale": float(np.sqrt(eigenvalues[-1])),
                "normal_scale": float(np.sqrt(eigenvalues[0])),
                "occupancy_mean": max(0.0, float(raw.get("occupancy_mean", 1.0))),
                "occupancy_variance": max(0.0, float(raw.get("occupancy_variance", 0.0))),
                "measurement_count": max(0, int(raw.get("measurement_count", 1))),
                "boundary_strength": max(0.0, float(raw.get("boundary_strength", 0.0))),
            }
        retained.append(item)
        if cache is not None:
            cache.components[component_id] = (signature, dict(item))
    retained.sort(key=lambda item: item["id"])
    if cache is not None:
        cache.prune(item["id"] for item in retained)
    return retained


def _gaussian_graph(
    components, config: GMMapStructureConfig,
    cache: GMMapStructureCache | None = None,
):
    component_ids = [item["id"] for item in components]
    union = _UnionFind(component_ids)
    if len(components) < 2:
        return union, 0, 0
    graph_key = None
    if cache is not None:
        graph_key = (
            tuple(component_ids), config.graph_k_neighbors,
            config.graph_radius_scale, config.graph_normal_cosine,
            config.graph_max_scale_ratio, config.graph_plane_distance_m,
            config.graph_mahalanobis_squared, config.boundary_strength_cut,
            tuple(
                (item["id"], *item["mean"].tolist(), *item["covariance"].reshape(-1).tolist(),
                 item["boundary_strength"])
                for item in components
            ),
        )
        cached = cache.graphs.get(graph_key)
        if cached is not None:
            cache.graph_hits += 1
            roots, accepted, boundary_rejections = cached
            for component_id, root in sorted(roots.items()):
                union.union(component_id, root)
            return union, accepted, boundary_rejections
        cache.graph_misses += 1
    means = np.stack([item["mean"] for item in components])
    tree = cKDTree(means)
    neighbor_count = min(len(components), config.graph_k_neighbors + 1)
    distances, indices = tree.query(means, k=neighbor_count)
    if neighbor_count == 1:
        distances, indices = distances[:, None], indices[:, None]
    accepted = 0
    boundary_rejections = 0
    seen = set()
    for source in range(len(components)):
        left = components[source]
        for distance, target in zip(distances[source, 1:], indices[source, 1:]):
            target = int(target)
            edge = (min(source, target), max(source, target))
            if source == target or edge in seen:
                continue
            seen.add(edge)
            right = components[target]
            if (
                left["boundary_strength"] >= config.boundary_strength_cut
                or right["boundary_strength"] >= config.boundary_strength_cut
            ):
                boundary_rejections += 1
                continue
            scale_ratio = max(left["scale"], right["scale"]) / max(
                min(left["scale"], right["scale"]), 1.0e-9
            )
            adaptive_radius = config.graph_radius_scale * (
                left["scale"] + right["scale"]
            )
            if distance > adaptive_radius or scale_ratio > config.graph_max_scale_ratio:
                continue
            normal_similarity = abs(float(left["normal"] @ right["normal"]))
            if normal_similarity < config.graph_normal_cosine:
                continue
            difference = right["mean"] - left["mean"]
            plane_tolerance = config.graph_plane_distance_m + 2.0 * (
                left["normal_scale"] + right["normal_scale"]
            )
            if max(
                abs(float(difference @ left["normal"])),
                abs(float(difference @ right["normal"])),
            ) > plane_tolerance:
                continue
            joint_covariance = left["covariance"] + right["covariance"]
            try:
                joint_distance = float(
                    difference @ np.linalg.solve(joint_covariance, difference)
                )
            except np.linalg.LinAlgError:
                continue
            if joint_distance > config.graph_mahalanobis_squared:
                continue
            union.union(left["id"], right["id"])
            accepted += 1
    if cache is not None and graph_key is not None:
        cache.graphs[graph_key] = (
            {component_id: union.find(component_id) for component_id in component_ids},
            accepted, boundary_rejections,
        )
    return union, accepted, boundary_rejections


def _depth_to_world(depth, intrinsics, world_from_camera):
    height, width = depth.shape
    ys, xs = np.indices((height, width), dtype=np.float32)
    camera = np.stack(
        (
            (xs - intrinsics[0, 2]) * depth / intrinsics[0, 0],
            (ys - intrinsics[1, 2]) * depth / intrinsics[1, 1],
            depth,
        ),
        axis=-1,
    )
    return (
        camera @ world_from_camera[:3, :3].T + world_from_camera[:3, 3]
    ).astype(np.float32)


def project_gaussian_structure(
    depth_m: np.ndarray,
    intrinsics: np.ndarray,
    world_from_camera: np.ndarray,
    raw_components: Sequence[Mapping[str, Any]],
    config: GMMapStructureConfig = GMMapStructureConfig(),
    cache: GMMapStructureCache | None = None,
) -> StructuralRegionResult:
    """Rasterize a geometry-only Gaussian adjacency partition to a depth view."""
    depth = np.asarray(depth_m, dtype=np.float32)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    world_from_camera = np.asarray(world_from_camera, dtype=np.float64)
    if depth.ndim != 2 or intrinsics.shape != (3, 3) or world_from_camera.shape != (4, 4):
        raise ValueError("invalid camera tensors for structural projection")
    function_start = time.perf_counter()
    valid = np.isfinite(depth) & (depth > 0.0)
    stage_start = time.perf_counter()
    components = _component_arrays(
        raw_components, config.covariance_regularizer, cache
    )
    preparation_us = int((time.perf_counter() - stage_start) * 1.0e6)
    empty_labels = np.zeros(depth.shape, dtype=np.int32)
    empty_components = np.zeros(depth.shape, dtype=np.uint64)
    empty_support = np.zeros(depth.shape, dtype=np.float32)
    if not np.any(valid) or not components:
        return StructuralRegionResult(
            empty_labels,
            empty_components,
            empty_support,
            {},
            {
                "candidate_components": len(raw_components),
                "occupied_components": len(components),
                "visible_components": 0,
                "graph_edges": 0,
                "regions": 0,
                "supported_pixels": 0,
                "timing_component_preparation_us": preparation_us,
                "timing_projection_setup_us": 0,
                "timing_graph_us": 0,
                "timing_raster_us": 0,
                "timing_region_label_us": 0,
                "timing_total_us": int(
                    (time.perf_counter() - function_start) * 1.0e6
                ),
            },
        )

    stage_start = time.perf_counter()
    points_world = _depth_to_world(depth, intrinsics, world_from_camera)
    camera_from_world = np.linalg.inv(world_from_camera)
    rotation = camera_from_world[:3, :3]
    translation = camera_from_world[:3, 3]
    height, width = depth.shape
    visible = []
    for component in components:
        mean_camera = rotation @ component["mean"] + translation
        if mean_camera[2] <= 0.0:
            continue
        covariance_camera = rotation @ component["covariance"] @ rotation.T
        x, y, z = mean_camera
        jacobian = np.array(
            [
                [intrinsics[0, 0] / z, 0.0, -intrinsics[0, 0] * x / (z * z)],
                [0.0, intrinsics[1, 1] / z, -intrinsics[1, 1] * y / (z * z)],
            ],
            dtype=np.float64,
        )
        projected_covariance = jacobian @ covariance_camera @ jacobian.T
        radii = np.sqrt(config.support_mahalanobis_squared) * np.sqrt(
            np.maximum(np.diag(projected_covariance), 1.0)
        )
        center_u = intrinsics[0, 0] * x / z + intrinsics[0, 2]
        center_v = intrinsics[1, 1] * y / z + intrinsics[1, 2]
        x0, x1 = max(0, int(np.floor(center_u - radii[0]))), min(
            width, int(np.ceil(center_u + radii[0])) + 1
        )
        y0, y1 = max(0, int(np.floor(center_v - radii[1]))), min(
            height, int(np.ceil(center_v + radii[1])) + 1
        )
        if x0 >= x1 or y0 >= y1:
            continue
        item = dict(component)
        item["bbox"] = (x0, x1, y0, y1)
        visible.append(item)
    projection_setup_us = int((time.perf_counter() - stage_start) * 1.0e6)

    stage_start = time.perf_counter()
    union, graph_edges, boundary_rejections = _gaussian_graph(
        visible, config, cache
    )
    graph_us = int((time.perf_counter() - stage_start) * 1.0e6)
    stage_start = time.perf_counter()
    component_map = empty_components.copy()
    support_map = empty_support.copy()
    for component in visible:
        x0, x1, y0, y1 = component["bbox"]
        region_points = points_world[y0:y1, x0:x1]
        differences = region_points.astype(np.float64) - component["mean"]
        try:
            inverse = np.linalg.inv(component["covariance"])
        except np.linalg.LinAlgError:
            continue
        distance_squared = np.einsum(
            "...i,ij,...j->...", differences, inverse, differences, optimize=True
        )
        reliability = (
            component["occupancy_mean"]
            / (1.0 + component["occupancy_variance"])
            * np.log1p(component["measurement_count"])
        )
        if reliability < config.minimum_component_reliability:
            continue
        score = (np.exp(-0.5 * distance_squared) * reliability).astype(np.float32)
        supported = valid[y0:y1, x0:x1] & (
            distance_squared <= config.support_mahalanobis_squared
        )
        update = supported & (score > support_map[y0:y1, x0:x1])
        support_map[y0:y1, x0:x1][update] = score[update]
        component_map[y0:y1, x0:x1][update] = np.uint64(component["id"])
    raster_us = int((time.perf_counter() - stage_start) * 1.0e6)

    stage_start = time.perf_counter()
    root_map = np.zeros(depth.shape, dtype=np.uint64)
    visible_ids = np.asarray([item["id"] for item in visible], dtype=np.uint64)
    root_ids = np.asarray(
        [union.find(int(component_id)) for component_id in visible_ids],
        dtype=np.uint64,
    )
    nonzero = component_map != 0
    if np.any(nonzero):
        component_indices = np.searchsorted(visible_ids, component_map[nonzero])
        root_map[nonzero] = root_ids[component_indices]

    label_map = np.zeros(depth.shape, dtype=np.int32)
    region_components: Dict[int, Tuple[int, ...]] = {}
    next_region = 1
    connectivity = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    root_values = np.unique(root_map[nonzero])
    dense_roots = np.zeros(depth.shape, dtype=np.int32)
    if len(root_values):
        dense_roots[nonzero] = (
            np.searchsorted(root_values, root_map[nonzero]) + 1
        ).astype(np.int32)
    root_slices = ndimage.find_objects(dense_roots, max_label=len(root_values))
    for dense_root, root_slice in enumerate(root_slices, start=1):
        if root_slice is None:
            continue
        local_roots = dense_roots[root_slice]
        connected, count = ndimage.label(
            local_roots == dense_root, structure=connectivity
        )
        for connected_id in range(1, count + 1):
            pixels = connected == connected_id
            if np.count_nonzero(pixels) < config.minimum_region_pixels:
                continue
            label_map[root_slice][pixels] = next_region
            local_components = component_map[root_slice]
            ids = tuple(
                sorted(
                    int(value)
                    for value in np.unique(local_components[pixels])
                    if int(value)
                )
            )
            region_components[next_region] = ids
            next_region += 1
    region_label_us = int((time.perf_counter() - stage_start) * 1.0e6)

    return StructuralRegionResult(
        label_map=label_map,
        component_map=component_map,
        support_map=support_map,
        region_components=region_components,
        statistics={
            "candidate_components": int(len(raw_components)),
            "occupied_components": int(len(components)),
            "visible_components": int(len(visible)),
            "graph_edges": int(graph_edges),
            "boundary_edge_rejections": int(boundary_rejections),
            "regions": int(next_region - 1),
            "supported_pixels": int(np.count_nonzero(label_map)),
            "valid_depth_pixels": int(np.count_nonzero(valid)),
            "timing_component_preparation_us": preparation_us,
            "timing_projection_setup_us": projection_setup_us,
            "timing_graph_us": graph_us,
            "timing_raster_us": raster_us,
            "timing_region_label_us": region_label_us,
            "timing_total_us": int(
                (time.perf_counter() - function_start) * 1.0e6
            ),
            **(cache.statistics() if cache is not None else {}),
        },
    )


def _overlap_records(crop_map, structure_map, support_map, config):
    crop_ids = [int(value) for value in np.unique(crop_map) if int(value) != 0]
    region_ids = [int(value) for value in np.unique(structure_map) if int(value) != 0]
    crop_areas = {value: int(np.count_nonzero(crop_map == value)) for value in crop_ids}
    region_areas = {
        value: int(np.count_nonzero(structure_map == value)) for value in region_ids
    }
    records = []
    for crop_id in crop_ids:
        crop_mask = crop_map == crop_id
        values, counts = np.unique(structure_map[crop_mask], return_counts=True)
        for region_id, intersection in zip(values, counts):
            region_id, intersection = int(region_id), int(intersection)
            if region_id == 0 or intersection < config.minimum_intersection_pixels:
                continue
            crop_fraction = intersection / max(crop_areas[crop_id], 1)
            region_purity = intersection / max(region_areas[region_id], 1)
            if (
                crop_fraction < config.minimum_crop_fraction
                or region_purity < config.minimum_region_purity
            ):
                continue
            region_support = np.asarray(
                support_map[structure_map == region_id], dtype=np.float64
            )
            positive_support = region_support[region_support > 0.0]
            support_scale = (
                float(np.percentile(positive_support, 90.0))
                if len(positive_support)
                else 0.0
            )
            overlap_support = np.asarray(
                support_map[crop_mask & (structure_map == region_id)],
                dtype=np.float64,
            )
            support_confidence = (
                float(np.mean(np.clip(overlap_support / support_scale, 0.0, 1.0)))
                if support_scale > 0.0 and len(overlap_support)
                else 0.0
            )
            joint_confidence = float(
                np.cbrt(max(crop_fraction * region_purity * support_confidence, 0.0))
            )
            records.append(
                {
                    "crop_id": crop_id,
                    "region_id": region_id,
                    "intersection": intersection,
                    "crop_fraction": crop_fraction,
                    "region_purity": region_purity,
                    "iou": intersection
                    / max(crop_areas[crop_id] + region_areas[region_id] - intersection, 1),
                    "support_confidence": support_confidence,
                    "support_scale": support_scale,
                    "joint_confidence": joint_confidence,
                }
            )
    return crop_ids, crop_areas, region_areas, records


def fuse_cropformer_with_structure(
    cropformer_map: np.ndarray,
    structural_regions: StructuralRegionResult,
    config: EntityFusionConfig = EntityFusionConfig(),
) -> EntityFusionResult:
    """Fuse category-agnostic 2D entities with GMMap structural regions.

    A fused entity may contain any number of Gaussian components.  Gaussian
    component identity is never interpreted as object identity.
    """
    crop_map = np.asarray(cropformer_map, dtype=np.int32)
    structure_map = np.asarray(structural_regions.label_map, dtype=np.int32)
    support_map = np.asarray(structural_regions.support_map, dtype=np.float32)
    if crop_map.shape != structure_map.shape:
        raise ValueError("CropFormer and GMMap structure maps differ in shape")
    if support_map.shape != crop_map.shape:
        raise ValueError("GMMap structure labels and support differ in shape")
    crop_ids, crop_areas, region_areas, records = _overlap_records(
        crop_map, structure_map, support_map, config
    )
    by_crop: Dict[int, list] = {crop_id: [] for crop_id in crop_ids}
    for record in records:
        by_crop[record["crop_id"]].append(record)
    for values in by_crop.values():
        values.sort(key=lambda item: (-item["intersection"], item["region_id"]))

    proposed = []
    split_crops = 0
    union_crops = 0
    unsupported_crops = 0
    boundary_refined_crops = 0
    boundary_pixels_removed = 0
    boundary_pixels_added = 0
    confidence_fallback_crops = 0
    confidence_split_crops = 0
    for crop_id in crop_ids:
        crop_mask = crop_map == crop_id
        matches = by_crop[crop_id]
        if config.policy == "cropformer" or not matches:
            unsupported_crops += int(not matches)
            proposed.append((crop_id, (), crop_mask, 1.0, "cropformer"))
            continue

        if config.policy == "intersection":
            for match in matches:
                mask = crop_mask & (structure_map == match["region_id"])
                proposed.append(
                    (crop_id, (match["region_id"],), mask, match["iou"], "intersection")
                )
            if config.retain_unsupported_crop:
                matched_mask = np.isin(structure_map, [m["region_id"] for m in matches])
                residual = crop_mask & ~matched_mask
                if np.count_nonzero(residual) >= config.minimum_entity_pixels:
                    proposed.append((crop_id, (), residual, 0.0, "unsupported-residual"))
            continue

        if config.policy == "union":
            assigned = [
                match for match in matches
                if match["crop_fraction"] >= config.union_minimum_crop_coverage
                and match["region_purity"] >= config.union_minimum_region_purity
            ]
            mask = crop_mask.copy()
            accepted_regions = []
            for match in assigned:
                expanded = mask | (structure_map == match["region_id"])
                if np.count_nonzero(expanded) <= (
                    config.union_maximum_expansion_ratio * crop_areas[crop_id]
                ):
                    mask = expanded
                    accepted_regions.append(match["region_id"])
            union_crops += int(bool(accepted_regions))
            proposed.append(
                (
                    crop_id,
                    tuple(sorted(accepted_regions)),
                    mask,
                    max((m["iou"] for m in assigned), default=0.0),
                    "union" if accepted_regions else "cropformer-fallback",
                )
            )
            continue

        if config.policy == "confidence_gated":
            accepted = [
                match for match in matches
                if match["support_confidence"] >= config.confidence_minimum_support
                and match["joint_confidence"] >= config.confidence_minimum_joint
            ]
            split_matches = [
                match for match in accepted
                if match["joint_confidence"] >= config.confidence_split_joint
            ]
            split_coverage = sum(
                match["crop_fraction"] for match in split_matches
            )
            if (
                len(split_matches) >= 2
                and split_coverage >= config.confidence_split_combined_coverage
            ):
                confidence_split_crops += 1
                assigned = np.zeros(crop_map.shape, dtype=bool)
                for match in split_matches:
                    mask = crop_mask & (structure_map == match["region_id"])
                    assigned |= mask
                    proposed.append(
                        (
                            crop_id,
                            (match["region_id"],),
                            mask,
                            match["joint_confidence"],
                            "confidence-split",
                        )
                    )
                residual = crop_mask & ~assigned
                if (
                    config.retain_unsupported_crop
                    and np.count_nonzero(residual) >= config.minimum_entity_pixels
                ):
                    proposed.append(
                        (crop_id, (), residual, 0.0, "confidence-residual")
                    )
                continue
            if not accepted:
                confidence_fallback_crops += 1
                proposed.append(
                    (crop_id, (), crop_mask, 1.0, "confidence-cropformer-fallback")
                )
                continue
            accepted_regions = tuple(
                sorted(match["region_id"] for match in accepted)
            )
            selected_structure = np.isin(structure_map, accepted_regions)
            band = config.confidence_boundary_band_pixels
            inside_distance = ndimage.distance_transform_edt(crop_mask)
            outside_distance = ndimage.distance_transform_edt(~crop_mask)
            # CropFormer interior is immutable. Only GMMap-supported boundary
            # pixels can be removed/added, preventing a weak large Gaussian
            # from swallowing an entire neighboring entity.
            interior = crop_mask & (inside_distance > band)
            supported_inside = crop_mask & selected_structure
            mask = interior | supported_inside
            normalized_support = np.zeros(crop_map.shape, dtype=np.float32)
            for match in accepted:
                region = structure_map == match["region_id"]
                normalized_support[region] = np.maximum(
                    normalized_support[region],
                    np.clip(
                        support_map[region] / max(match["support_scale"], 1.0e-12),
                        0.0,
                        1.0,
                    ),
                )
            expansion = (
                ~crop_mask
                & selected_structure
                & (outside_distance <= band)
                & (normalized_support >= config.confidence_expansion_support)
            )
            maximum_area = int(
                np.ceil(
                    config.confidence_maximum_expansion_ratio
                    * crop_areas[crop_id]
                )
            )
            expansion_budget = max(0, maximum_area - int(np.count_nonzero(mask)))
            expansion_indices = np.flatnonzero(expansion)
            if len(expansion_indices) > expansion_budget:
                order = np.lexsort(
                    (
                        expansion_indices,
                        -normalized_support.reshape(-1)[expansion_indices],
                    )
                )
                expansion_indices = expansion_indices[order[:expansion_budget]]
            mask.reshape(-1)[expansion_indices] = True
            removed = int(np.count_nonzero(crop_mask & ~mask))
            added = int(np.count_nonzero(mask & ~crop_mask))
            boundary_refined_crops += int(removed > 0 or added > 0)
            boundary_pixels_removed += removed
            boundary_pixels_added += added
            proposed.append(
                (
                    crop_id,
                    accepted_regions,
                    mask,
                    max(match["joint_confidence"] for match in accepted),
                    "confidence-boundary",
                )
            )
            continue

        significant = [
            match for match in matches
            if match["crop_fraction"] >= config.adaptive_split_crop_fraction
            and match["region_purity"] >= config.adaptive_split_region_purity
        ]
        significant_coverage = sum(match["crop_fraction"] for match in significant)
        if (
            len(significant) >= 2
            and significant_coverage >= config.adaptive_split_combined_coverage
        ):
            split_crops += 1
            assigned = np.zeros(crop_map.shape, dtype=bool)
            for match in significant:
                mask = crop_mask & (structure_map == match["region_id"])
                assigned |= mask
                proposed.append(
                    (crop_id, (match["region_id"],), mask, match["iou"], "adaptive-split")
                )
            residual = crop_mask & ~assigned
            if (
                config.retain_unsupported_crop
                and np.count_nonzero(residual) >= config.minimum_entity_pixels
            ):
                proposed.append((crop_id, (), residual, 0.0, "adaptive-residual"))
        else:
            accepted_regions = tuple(sorted(match["region_id"] for match in matches))
            supported = crop_mask & np.isin(structure_map, accepted_regions)
            if config.adaptive_boundary_band_pixels > 0:
                selected_structure = np.isin(structure_map, accepted_regions)
                inside_distance = ndimage.distance_transform_edt(crop_mask)
                outside_distance = ndimage.distance_transform_edt(~crop_mask)
                interior = crop_mask & (
                    inside_distance > config.adaptive_boundary_band_pixels
                )
                mask = interior | supported
                expansion = (
                    ~crop_mask
                    & selected_structure
                    & (outside_distance <= config.adaptive_boundary_band_pixels)
                )
                maximum_area = int(
                    np.ceil(
                        config.union_maximum_expansion_ratio * crop_areas[crop_id]
                    )
                )
                if np.count_nonzero(mask | expansion) <= maximum_area:
                    mask |= expansion
                removed = int(np.count_nonzero(crop_mask & ~mask))
                added = int(np.count_nonzero(mask & ~crop_mask))
                boundary_refined_crops += int(removed > 0 or added > 0)
                boundary_pixels_removed += removed
                boundary_pixels_added += added
                operation = "adaptive-boundary"
            else:
                mask = crop_mask if config.retain_unsupported_crop else supported
                operation = "adaptive-preserve"
            proposed.append(
                (
                    crop_id,
                    accepted_regions,
                    mask,
                    max((match["iou"] for match in matches), default=0.0),
                    operation,
                )
            )

    label_map = np.zeros(crop_map.shape, dtype=np.int32)
    entities = []
    # Resolve union-policy overlap deterministically by confidence, then crop ID.
    proposed.sort(key=lambda item: (-item[3], item[0], item[1]))
    for crop_id, region_ids, raw_mask, score, operation in proposed:
        mask = np.asarray(raw_mask, dtype=bool) & (label_map == 0)
        if np.count_nonzero(mask) < config.minimum_entity_pixels:
            continue
        entity_id = len(entities) + 1
        label_map[mask] = entity_id
        component_ids = sorted(
            {
                component_id
                for region_id in region_ids
                for component_id in structural_regions.region_components.get(region_id, ())
            }
        )
        entities.append(
            FusedEntity(
                entity_id=entity_id,
                source_cropformer_id=int(crop_id),
                structural_region_ids=tuple(region_ids),
                mask=mask,
                overlap_score=float(score),
                operation=operation,
            )
        )

    return EntityFusionResult(
        label_map=label_map,
        entities=tuple(entities),
        statistics={
            "policy": config.policy,
            "cropformer_entities": int(len(crop_ids)),
            "structural_regions": int(len(structural_regions.region_components)),
            "eligible_pairs": int(len(records)),
            "output_entities": int(len(entities)),
            "adaptive_split_crops": int(split_crops),
            "union_expanded_crops": int(union_crops),
            "unsupported_crops": int(unsupported_crops),
            "boundary_refined_crops": int(boundary_refined_crops),
            "boundary_pixels_removed": int(boundary_pixels_removed),
            "boundary_pixels_added": int(boundary_pixels_added),
            "confidence_fallback_crops": int(confidence_fallback_crops),
            "confidence_split_crops": int(confidence_split_crops),
            "entity_pixels": int(np.count_nonzero(label_map)),
        },
    )
