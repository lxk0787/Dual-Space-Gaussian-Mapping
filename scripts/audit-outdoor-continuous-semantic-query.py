#!/usr/bin/env python3
"""Evaluation-only continuous query of a frozen outdoor semantic map.

This rehydrates the serialized sufficient statistics and invokes the existing
``GaussianSemanticMap.predict`` path. It does not alter mapping, decoding, or
the frozen surface. Ground truth is used only to select/report audit rows.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from gmmapro.evaluation.semantic_kitti import OFFICIAL_CLASS_NAMES, SurfaceScanProjector, remap_official
from gmmapro.outdoor.config import gaussian_semantic_config_from_mapping
from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.semantic_map import (
    GaussianSemanticMap,
    _LocalSemanticMode,
    _SemanticRegionPrototype,
    _SemanticRegionSeed,
)


def archive(path):
    with np.load(path, allow_pickle=False) as payload:
        return {key: payload[key].copy() for key in payload.files}


def covariance_from_upper(values):
    values = np.asarray(values, np.float64).reshape(-1, 6)
    output = np.zeros((len(values), 3, 3), np.float64)
    output[:, (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)] = values
    output[:, (1, 2, 2), (0, 0, 1)] = values[:, (1, 2, 4)]
    return output


class _FrozenComponents:
    def __init__(self, components):
        self.components = tuple(components)

    def query_components(self, lower, upper, occupied):
        return list(self.components) if occupied else []


def _moment(weight, mean, covariance):
    mean = np.asarray(mean, np.float64)
    return mean * weight, (np.asarray(covariance) + np.outer(mean, mean)) * weight


def load_frozen_map(run):
    run = Path(run)
    config = json.loads((run / "resolved_config.json").read_text())
    ellipsoids = archive(run / "raw_predictions/gmmap_ellipsoids.npz")
    occupied = ~np.asarray(ellipsoids["is_free"], bool)
    components = [
        {
            "component_id": int(component),
            "mean": mean,
            "covariance": covariance,
            "is_free": False,
        }
        for component, mean, covariance in zip(
            ellipsoids["component_ids"][occupied],
            ellipsoids["means"][occupied],
            ellipsoids["covariances"][occupied],
        )
    ]
    mapper = GaussianSemanticMap(
        _FrozenComponents(components),
        gaussian_semantic_config_from_mapping(config["gmmap"]),
    )
    table = archive(run / "maps/gmmap/semantic_table.npz")
    table_covariance = covariance_from_upper(table["spatial_mode_covariance_upper"])
    for component, class_id, weight, mean, covariance in zip(
        table["component_ids"], table["class_ids"], table["weights"],
        table["spatial_mode_means"], table_covariance,
    ):
        component, class_id, weight = int(component), int(class_id), float(weight)
        coordinate_sum, outer_sum = _moment(weight, mean, covariance)
        mapper._evidence.setdefault(component, {})[class_id] = weight
        mapper._semantic_sums.setdefault(component, {})[class_id] = coordinate_sum
        mapper._semantic_outer_sums.setdefault(component, {})[class_id] = outer_sum

    modes = archive(run / "maps/gmmap/semantic_local_modes.npz")
    mode_covariance = covariance_from_upper(modes["spatial_mode_covariance_upper"])
    state_names = ("tentative", "active", "rolled_back")
    for index in range(len(modes["mode_ids"])):
        weight = float(modes["weights"][index])
        coordinate_sum, outer_sum = _moment(
            weight, modes["spatial_mode_means"][index], mode_covariance[index]
        )
        mode = _LocalSemanticMode(
            int(modes["mode_ids"][index]),
            int(modes["parent_component_ids"][index]),
            int(modes["class_ids"][index]),
            weight, coordinate_sum, outer_sum,
            int(modes["observations"][index]), -1,
            int(modes["last_update_steps"][index]),
            int(modes["view_masks"][index]),
            modes["camera_min"][index].astype(np.float64),
            modes["camera_max"][index].astype(np.float64),
            state_names[int(modes["states"][index])],
            int(modes["revisions"][index]), str(modes["rollback_reasons"][index]),
        )
        mapper._local_modes[mode.mode_id] = mode
        mapper._parent_mode_ids.setdefault(mode.parent_component_id, set()).add(mode.mode_id)

    seeds = archive(run / "maps/gmmap/semantic_region_seeds.npz")
    seed_covariance = covariance_from_upper(seeds["spatial_mode_covariance_upper"])
    for index in range(len(seeds["seed_ids"])):
        weight = float(seeds["weights"][index])
        coordinate_sum, outer_sum = _moment(
            weight, seeds["spatial_mode_means"][index], seed_covariance[index]
        )
        seed = _SemanticRegionSeed(
            int(seeds["seed_ids"][index]),
            int(seeds["parent_component_ids"][index]),
            int(seeds["class_ids"][index]),
            weight, coordinate_sum, outer_sum,
            int(seeds["observations"][index]), int(seeds["last_frame_ids"][index]),
            int(seeds["view_masks"][index]),
            seeds["camera_min"][index].astype(np.float64),
            seeds["camera_max"][index].astype(np.float64),
            int(seeds["revisions"][index]),
        )
        mapper._region_seeds[seed.seed_id] = seed
        mapper._region_seed_ids_by_parent.setdefault(seed.parent_component_id, set()).add(seed.seed_id)

    regions = archive(run / "maps/gmmap/semantic_regions.npz")
    region_covariance = covariance_from_upper(regions["covariance_upper"])
    for index, region_id in enumerate(regions["region_ids"]):
        def sliced(name):
            offsets = regions[name + "_offsets"]
            return tuple(int(value) for value in regions[name + "_ids"][offsets[index]:offsets[index + 1]])
        region = _SemanticRegionPrototype(
            int(region_id), int(regions["class_ids"][index]),
            sliced("mode"), sliced("seed"), sliced("component"),
            float(regions["weights"][index]), int(regions["observations"][index]),
            int(regions["view_masks"][index]), regions["centers"][index].astype(np.float64),
            region_covariance[index], bool(regions["committed"][index]),
        )
        mapper._semantic_regions[region.region_id] = region
        if region.committed:
            for mode_id in region.mode_ids:
                mapper._region_by_mode[mode_id] = region.region_id
            for seed_id in region.seed_ids:
                mapper._region_by_seed[seed_id] = region.region_id
    mapper._region_dirty = False
    return mapper, config, tuple(components)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True)
    parser.add_argument("--class-id", type=int, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    classes = tuple(args.class_id or (19,))
    if any(value <= 0 or value >= len(OFFICIAL_CLASS_NAMES) for value in classes):
        raise ValueError("class IDs must use the official 1..19 taxonomy")
    mapper, config, components = load_frozen_map(args.run)
    points, target = [], []
    query_sources = []
    for path in sorted(args.queries.glob("*.npz")):
        with np.load(path, allow_pickle=False) as query:
            gt = remap_official(query["gt_semantic_raw"])
            selected = (
                query["observed_mask"] & query["static_mask"]
                & (query["ranges_m"] <= 80.0) & np.isin(gt, classes)
            )
            points.append(query["query_xyz"][selected])
            target.append(gt[selected])
        query_sources.append(record(path))
    points = np.concatenate(points).astype(np.float64)
    target = np.concatenate(target)
    with np.load(args.run / "raw_predictions/gmmap.npz", allow_pickle=False) as surface:
        projector = SurfaceScanProjector(surface["xyz"], surface["labels"], surface["instance_ids"])
        surface_labels, _, surface_distance = projector.project(points, max_distance_m=0.5)

    original_config = mapper.config
    mapper.config = replace(original_config, adaptive_spatial_modes=False)
    parent_labels, _ = mapper.predict(points)
    mapper.config = original_config
    continuous_labels, _ = mapper.predict(points)
    decoded = {
        "surface_knn": remap_official(surface_labels),
        "continuous_parent": remap_official(parent_labels),
        "continuous_parent_and_local_modes": remap_official(continuous_labels),
    }
    rows = {}
    for name, labels in decoded.items():
        rows[name] = {
            "correct": int(np.count_nonzero(labels == target)),
            "accuracy": float(np.mean(labels == target)),
            "unknown": int(np.count_nonzero(labels == 0)),
            "prediction_histogram": {
                OFFICIAL_CLASS_NAMES[value]: int(np.count_nonzero(labels == value))
                for value in sorted(int(item) for item in np.unique(labels))
            },
        }
    output = {
        "schema": "outdoor-frozen-continuous-semantic-query-v1",
        "scope": "evaluation-only query of serialized float32 sufficient statistics; GT selects and scores rows but never enters prediction",
        "classes": {str(value): OFFICIAL_CLASS_NAMES[value] for value in classes},
        "points": len(points),
        "decoders": rows,
        "attribution": {
            "surface_wrong_continuous_parent_correct": int(np.count_nonzero((decoded["surface_knn"] != target) & (decoded["continuous_parent"] == target))),
            "surface_wrong_continuous_modes_correct": int(np.count_nonzero((decoded["surface_knn"] != target) & (decoded["continuous_parent_and_local_modes"] == target))),
            "parent_wrong_local_modes_correct": int(np.count_nonzero((decoded["continuous_parent"] != target) & (decoded["continuous_parent_and_local_modes"] == target))),
            "parent_correct_local_modes_wrong": int(np.count_nonzero((decoded["continuous_parent"] == target) & (decoded["continuous_parent_and_local_modes"] != target))),
            "surface_correct_continuous_modes_wrong": int(np.count_nonzero((decoded["surface_knn"] == target) & (decoded["continuous_parent_and_local_modes"] != target))),
            "surface_and_continuous_modes_both_correct": int(np.count_nonzero((decoded["surface_knn"] == target) & (decoded["continuous_parent_and_local_modes"] == target))),
        },
        "surface_distance_m": {
            "mean": float(np.mean(surface_distance)),
            "p95": float(np.percentile(surface_distance, 95)),
            "outside_0_5m": int(np.count_nonzero(surface_distance > 0.5)),
        },
        "rehydrated": {"occupied_components": len(components), "local_modes": len(mapper._local_modes), "region_seeds": len(mapper._region_seeds), "regions": len(mapper._semantic_regions)},
        "source": record(args.run / "manifest.json"),
        "serialized_inputs": [record(args.run / path) for path in (
            "raw_predictions/gmmap.npz", "raw_predictions/gmmap_ellipsoids.npz",
            "maps/gmmap/semantic_table.npz", "maps/gmmap/semantic_local_modes.npz",
            "maps/gmmap/semantic_region_seeds.npz", "maps/gmmap/semantic_regions.npz",
        )],
        "queries": query_sources,
        "gt_used_in_inference": False,
        "network_or_mapping_rerun": False,
        "limitations": "Rehydration uses serialized float32 moments and all archived occupied components; it is a mathematical audit, not a claimed replacement decoder.",
    }
    args.output.mkdir(parents=True)
    (args.output / "continuous_query.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"points": len(points), "decoders": rows, "attribution": output["attribution"]}, indent=2))


if __name__ == "__main__":
    main()
