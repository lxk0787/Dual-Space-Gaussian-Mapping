#!/usr/bin/env python3
"""CPU microbenchmark for cached geometric association decisions."""
import json
import time
import copy
from dataclasses import replace

import numpy as np

from gmmapro.tracking import (
    ProjectionContext, TrackFirstAssociation, TrackFirstConfig, TrackObservation,
)
from gmmapro.tracking.track_first import _Track


def benchmark_lineage_batch():
    """Representative worst-case lineage churn from the room0 200f run."""
    config = TrackFirstConfig(
        window=5, observation_history_enabled=True,
        robust_history_enabled=True, support_points_total=2048,
    )
    template = TrackFirstAssociation(config=config)
    for instance_id in range(1, 101):
        track = _Track(instance_id)
        track.component_history = [
            (frame, {1000 + instance_id: 1.0, 2000 + instance_id: .5})
            for frame in range(5)
        ]
        track.component_histogram = {
            1000 + instance_id: 5.0, 2000 + instance_id: 2.5,
        }
        track.support_component_histogram = {
            1000 + instance_id: 2.0, 2000 + instance_id: 1.0,
        }
        template._tracks[instance_id] = track
    template._rebuild_component_index()
    events = []
    next_id = 100000
    for index in range(3000):
        source = 1001 + index % 100 if index < 100 else next_id - 100
        events.append((next_id, (source, 300000 + index)))
        next_id += 1
    sequential = copy.deepcopy(template)
    started = time.perf_counter()
    for result, sources in events:
        sequential.migrate_components(result, sources)
    sequential_s = time.perf_counter() - started
    batched = copy.deepcopy(template)
    started = time.perf_counter()
    batched.migrate_component_events(events)
    batched_s = time.perf_counter() - started
    assert {
        key: value.component_histogram for key, value in sequential._tracks.items()
    } == {
        key: value.component_histogram for key, value in batched._tracks.items()
    }
    return {
        "benchmark": "track_first_lineage_batch_v1",
        "tracks": 100,
        "lineage_events": 3000,
        "sequential_seconds": sequential_s,
        "batched_seconds": batched_s,
        "speedup": sequential_s / batched_s,
    }


def benchmark_legacy():
    tracker = TrackFirstAssociation(window=5, lock_threshold=.2)
    for instance_id in range(1, 201):
        tracker.register_birth(
            instance_id,
            TrackObservation(
                0, instance_id, component_histogram=((instance_id, 1.0),),
                bounds_min_xyz=(instance_id * .1, 0., 0.),
                bounds_max_xyz=(instance_id * .1 + .05, .05, .05),
            ),
        )
    observations = tuple(
        TrackObservation(
            0, index,
            native_scores=((index % 200 + 1, .8),),
            component_histogram=((index % 200 + 1, 1.0),),
            reprojection_scores=((index % 200 + 1, .8),),
            bounds_min_xyz=((index % 200 + 1) * .1, 0., 0.),
            bounds_max_xyz=((index % 200 + 1) * .1 + .05, .05, .05),
        )
        for index in range(1100)
    )
    started = time.perf_counter()
    for frame in range(50):
        tracker.choose(frame, tuple(replace(item, frame_id=frame) for item in observations))
    elapsed = (time.perf_counter() - started) / 50.0
    return {"benchmark": "track_first_replay_v1", "seconds_per_frame": elapsed,
            "target_seconds_per_frame": .5, "statistics": tracker.statistics()}


def benchmark_history(
    robust=False, continuity_guard=False, visibility_cascade=False,
    consensus_alias=False,
):
    height, width = 240, 320
    intrinsics = np.array([[200., 0., 160.], [0., 200., 120.], [0., 0., 1.]])
    depth = np.full((height, width), 2.0, np.float32)
    context = ProjectionContext(0, depth, np.eye(4), intrinsics)
    tracker = TrackFirstAssociation(config=TrackFirstConfig(
        window=5, lock_threshold=.2, observation_history_enabled=True,
        minimum_confirmed_observations=3, tentative_max_age=10,
        component_weight=.375 if continuity_guard else (.45 if robust else .35),
        reprojection_weight=.375 if continuity_guard else (.45 if robust else .35),
        native_weight=.15 if continuity_guard else (0.0 if robust else .20),
        aabb_weight=.10,
        minimum_cues=1 if robust else 2,
        robust_history_enabled=robust,
        support_points_total=2048,
        projection_splat_radius_px=2,
        projection_min_support=16,
        tentative_max_misses=10,
        native_continuity_guard=continuity_guard,
        confirmed_match_cascade=visibility_cascade,
        visibility_conditioned_affinity=visibility_cascade,
        visible_contradiction_gate=visibility_cascade,
        retired_tentative_alias=consensus_alias,
    ))
    tracker.choose(0, (), projection_context=context)
    templates = []
    for instance_id in range(1, 201):
        center_u = 12 + (instance_id - 1) % 20 * 15
        center_v = 12 + (instance_id - 1) // 20 * 21
        rows, columns = np.mgrid[center_v - 4:center_v + 4, center_u - 4:center_u + 4]
        z = np.full(rows.size, 2.0)
        points = np.column_stack((
            (columns.reshape(-1) - intrinsics[0, 2]) * z / intrinsics[0, 0],
            (rows.reshape(-1) - intrinsics[1, 2]) * z / intrinsics[1, 1],
            z,
        )).astype(np.float32)
        mask = np.zeros((height, width), bool)
        mask[rows, columns] = True
        observation = TrackObservation(
            0, instance_id, component_histogram=((instance_id, 1.0),),
            bounds_min_xyz=tuple(np.min(points, axis=0)),
            bounds_max_xyz=tuple(np.max(points, axis=0)),
            mask=mask, surface_points_world=points,
        )
        tracker.register_birth(instance_id, observation)
        templates.append(observation)
    # A realistic selected frame contains a few dozen fused entities while
    # roughly two hundred map tracks remain candidates/occluded.
    observations = tuple(templates[:32])
    started = time.perf_counter()
    for frame in range(1, 21):
        current = tuple(replace(item, frame_id=frame) for item in observations)
        tracker.choose(
            frame, current,
            projection_context=replace(context, frame_id=frame),
        )
    elapsed = (time.perf_counter() - started) / 20.0
    return {"benchmark": (
                "track_first_consensus_alias_v9" if consensus_alias else
                ("track_first_visibility_cascade_v8" if visibility_cascade else
                ("track_first_continuity_guard_v7" if continuity_guard else
                ("track_first_robust_v4" if robust else "track_first_history_v3")
                )
                )
            ), "seconds_per_frame": elapsed,
            "target_seconds_per_frame": .5, "statistics": tracker.statistics()}


def main():
    print(json.dumps({
        "results": [benchmark_legacy(), benchmark_history(), benchmark_history(True),
                    benchmark_history(True, True),
                    benchmark_history(True, True, True),
                    benchmark_history(True, True, True, True),
                    benchmark_lineage_batch()],
    }, indent=2))


if __name__ == "__main__":
    main()
