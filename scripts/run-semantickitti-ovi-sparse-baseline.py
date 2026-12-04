#!/usr/bin/env python3
"""Run released OVI on the prepared sensor-only SemanticKITTI08 cache.

This is intentionally a thin, reproducible launcher: all mapping and entity
association remains in OVI's pinned ``panoptic_mapping_.py`` implementation.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OVI = ROOT / "third_party" / "OVI-MAP"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--cropformer-cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    a = p.parse_args()
    manifest = a.cache_root / "seq08" / "ovi_adapter_manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    if not (a.cropformer_cache / "cropformer_manifest.json").is_file():
        raise FileNotFoundError(a.cropformer_cache / "cropformer_manifest.json")
    env = os.environ.copy()
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    paths = [str(ROOT / "src"), str(OVI), str(OVI / "scripts"),
             str(OVI / "mapping_ros_ws" / "devel" / "lib")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    command = [sys.executable, str(OVI / "scripts" / "panoptic_mapping_.py"),
        "--dataset", "scannet_nyu", "--task", "Nyu40", "--scene_num", "seq08",
        "--data_folder", str(a.cache_root.resolve()), "--result_folder", str(a.output.resolve()),
        "--start", "0", "--end", "100", "--step", "1", "--data_association", "2",
        "--inst_association", "4", "--seg_graph_confidence", "3", "--use_temp_panoptics",
        "--temp_panoptics_folder", str(a.cropformer_cache.resolve()), "--num_threads", "6",
        "--map_backend", "ovi_tsdf", "--entity_geometry_source", "cropformer_sparse_depth",
        "--depth_scale", "100", "--raycast_max_depth_m", "80", "--tsdf_max_ray_length_m", "80",
        "--tsdf_voxel_size_m", "0.2", "--visible_area_threshold_pixels", "256",
        "--view_bbox_voxel_m", "0.2", "--vlm_name", "siglip-l-16-384", "--deterministic"]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, env=env, check=True)


if __name__ == "__main__":
    main()
