#!/usr/bin/env python3
"""Microbenchmark persistent outdoor-track geometry reductions."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from gmmapro.outdoor.instance_tracks import (
    CausalOutdoorInstanceTracker,
    OutdoorTrackConfig,
    OutdoorTrackObservation,
)


class _TransientGeometryTracker(CausalOutdoorInstanceTracker):
    """Reference the previous per-assignment-phase geometry lifetime."""

    def update(self, frame_index, observations, projection_context=None):
        for track in self._tracks.values():
            track._geometry = None
        return super().update(frame_index, observations, projection_context)


def _observations(
    centers: np.ndarray, entity_ids: np.ndarray, *, seed: int, points: int
) -> tuple[OutdoorTrackObservation, ...]:
    rng = np.random.default_rng(seed)
    output = []
    for entity_id, center in zip(entity_ids.tolist(), centers):
        cloud = rng.normal(0.0, 0.12, size=(points, 3)).astype(np.float32)
        cloud += center
        output.append(OutdoorTrackObservation(entity_id, cloud))
    return tuple(output)


def _run(
    tracker_type,
    *,
    active_tracks: int,
    observations_per_frame: int,
    points: int,
    frames: int,
) -> tuple[float, list[tuple[int, int, float, bool]], tuple[np.ndarray, np.ndarray]]:
    config = OutdoorTrackConfig(
        support_radius_m=0.75,
        maximum_aabb_gap_m=1.5,
        maximum_centroid_distance_m=3.0,
        minimum_support_fraction=0.1,
        minimum_affinity=0.2,
        maximum_missed_frames=frames + 2,
        coreset_voxel_m=0.08,
        maximum_coreset_points=512,
        minimum_observation_points=3,
    )
    tracker = tracker_type(config)
    centers = np.zeros((active_tracks, 3), np.float32)
    centers[:, 0] = np.arange(active_tracks, dtype=np.float32) * 4.0
    all_ids = np.arange(1, active_tracks + 1, dtype=np.int64)
    tracker.update(0, _observations(centers, all_ids, seed=1, points=points))

    assignments = []
    started = time.perf_counter()
    for frame in range(1, frames + 1):
        start = ((frame - 1) * observations_per_frame) % active_tracks
        selected = (start + np.arange(observations_per_frame)) % active_tracks
        moving = centers[selected].copy()
        moving[:, 1] += np.float32(frame * 0.01)
        current = _observations(
            moving,
            np.arange(1, observations_per_frame + 1, dtype=np.int64),
            seed=frame + 1,
            points=points,
        )
        result = tracker.update(frame, current)
        assignments.extend(
            (item.entity_id, item.track_id, item.affinity, item.is_birth)
            for item in result
        )
    elapsed = time.perf_counter() - started
    support = tracker.support(minimum_observation_frames=1)
    return elapsed, assignments, support[:2]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--active-tracks", type=int, default=240)
    parser.add_argument("--observations", type=int, default=48)
    parser.add_argument("--points", type=int, default=256)
    parser.add_argument("--frames", type=int, default=12)
    args = parser.parse_args()
    if not 100 <= args.active_tracks <= 300:
        parser.error("--active-tracks must be in [100, 300]")
    if not 0 < args.observations <= args.active_tracks:
        parser.error("--observations must be in [1, active-tracks]")

    transient = _run(
        _TransientGeometryTracker,
        active_tracks=args.active_tracks,
        observations_per_frame=args.observations,
        points=args.points,
        frames=args.frames,
    )
    cached = _run(
        CausalOutdoorInstanceTracker,
        active_tracks=args.active_tracks,
        observations_per_frame=args.observations,
        points=args.points,
        frames=args.frames,
    )
    if transient[1] != cached[1]:
        raise RuntimeError("cached tracker changed assignments or affinity values")
    np.testing.assert_array_equal(transient[2][0], cached[2][0])
    np.testing.assert_array_equal(transient[2][1], cached[2][1])
    print(
        json.dumps(
            {
                "active_tracks": args.active_tracks,
                "observations_per_frame": args.observations,
                "points_per_observation": args.points,
                "timed_frames": args.frames,
                "transient_geometry_seconds": transient[0],
                "persistent_geometry_seconds": cached[0],
                "speedup": transient[0] / cached[0],
                "assignments_exact": True,
                "support_exact": True,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
