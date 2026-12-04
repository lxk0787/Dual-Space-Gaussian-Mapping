#!/usr/bin/env python3
"""Validate a completed locked GMMap-structure Replica run."""

import argparse
import json
from pathlib import Path


LOCKED = {
    "--gmmap_lock_threshold": "0.25",
    "--gmmap_max_mahalanobis_squared": "4.0",
    "--gmmap_min_gaussian_length": "0.08",
    "--entity_geometry_source": "gmmap_structure",
}


def command_value(command, flag):
    if flag not in command:
        return None
    index = command.index(flag)
    if index + 1 == len(command) or command[index + 1].startswith("--"):
        return True
    return command[index + 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--fusion-policy",
        choices=("union", "adaptive", "confidence_gated", "cropformer", "intersection"),
        default="union",
        help="frozen CropFormer/GMMap fusion policy expected in this run",
    )
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=2000)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument(
        "--online-track-version",
        choices=("none", "v1", "v2", "v1_anchor"),
        default="none",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    root = Path(args.run_dir).resolve()
    failures = []
    launcher = json.loads((root / "launcher.resolved.json").read_text())
    command = launcher["mapping"]
    locked = dict(LOCKED)
    locked["--gmmap_entity_fusion"] = args.fusion_policy
    for flag, expected in locked.items():
        observed = command_value(command, flag)
        if observed != expected:
            failures.append("{}={} (expected {})".format(flag, observed, expected))
    for forbidden in ("--use_temp_geometrics", "--save_temp_geometrics"):
        if forbidden in command:
            failures.append("forbidden OVI depth-segmentation flag: {}".format(forbidden))
    if "--gmmap_boundary_adaptive" not in command:
        failures.append("missing boundary-adaptive GMMap geometry")
    if args.online_track_version != "none":
        online_locked = {
            "--gmmap_online_track_stabilization": True,
            "--gmmap_online_track_min_positive_frames": "5",
            "--gmmap_merge_observations": "0",
            "--gmmap_conflict_anchor_max_target_ratio": "0.5",
        }
        for flag, expected in online_locked.items():
            observed = command_value(command, flag)
            # v1 was completed before the conflict-anchor default was made an
            # explicit CLI field; the resolved runtime default is still 0.5.
            if flag == "--gmmap_conflict_anchor_max_target_ratio" and observed is None:
                continue
            if observed != expected:
                failures.append("{}={} (expected {})".format(flag, observed, expected))
        raw_flag = "--gmmap_online_track_raw_boundary_constraints"
        if args.online_track_version == "v2" and raw_flag not in command:
            failures.append("missing raw CropFormer boundary constraints")
        if args.online_track_version in ("v1", "v1_anchor") and raw_flag in command:
            failures.append("v1 unexpectedly enables raw boundary constraints")
        if args.online_track_version == "v1_anchor":
            anchor_locked = {
                "--gmmap_spatial_anchors": True,
                "--gmmap_spatial_anchor_voxel_m": "0.06",
                "--gmmap_spatial_anchor_support_sigma": "2.0",
                "--gmmap_spatial_anchor_min_decode_observations": "2",
                "--gmmap_spatial_anchor_max_total": "32768",
            }
            for flag, expected in anchor_locked.items():
                observed = command_value(command, flag)
                if observed != expected:
                    failures.append(
                        "{}={} (expected {})".format(flag, observed, expected)
                    )

    expected_ids = list(range(args.start, args.end, args.step))
    artifacts = {}
    for relative, suffix in (
        ("predictions", ".npy"),
        ("gmmap_structure", ".png"),
        ("fused_entities", ".png"),
    ):
        observed = sorted(int(path.stem) for path in (root / relative).glob("*" + suffix))
        artifacts[relative] = len(observed)
        if observed != expected_ids:
            missing = sorted(set(expected_ids) - set(observed))
            extra = sorted(set(observed) - set(expected_ids))
            failures.append("{} frame IDs mismatch; missing={}, extra={}".format(relative, missing, extra))
    for relative in (
        "performance.json",
        "scene_metrics.json",
        "serialized_map/map.gmmap",
        "serialized_map/object_table.npz",
        "postprocessed/instance_map_gt.ply",
        "postprocessed/semantic_map_gt.ply",
        "timing_per_frame.csv",
        "memory_per_frame.csv",
    ):
        if not (root / relative).is_file():
            failures.append("missing artifact: {}".format(relative))
    if (root / "performance.json").is_file():
        performance = json.loads((root / "performance.json").read_text())
        if performance.get("entity_geometry_source") != "gmmap_structure":
            failures.append("performance geometry source is not gmmap_structure")
        if performance.get("entity_fusion_policy") != args.fusion_policy:
            failures.append(
                "performance fusion policy is not {}".format(args.fusion_policy)
            )
        if performance.get("completed_frames") != len(expected_ids):
            failures.append("performance completed_frames mismatch")
    result = {
        "schema_version": 1,
        "run_dir": str(root),
        "status": "success" if not failures else "failed",
        "locked_configuration": locked,
        "online_track_version": args.online_track_version,
        "ovi_depth_cache_consumed": False,
        "expected_frames": len(expected_ids),
        "artifact_counts": artifacts,
        "failures": failures,
    }
    output = Path(args.output).resolve() if args.output else root / "validation.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if failures:
        raise SystemExit("run validation failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
