#!/usr/bin/env python3
"""Export native-resolution sensor-only GT input (no networks / GT labels)."""
import argparse
from pathlib import Path
from gmmapro.outdoor.semantic_kitti import SemanticKittiDatasetConfig
from gmmapro.outdoor.findanything_gt_input import export_gt_input

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, default=Path("/data/external/OKVIS2-X"))
    parser.add_argument("--sequence", type=int, default=8)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument("--max-depth-m", type=float, default=80.)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--depth-cache", type=Path, help="Explicit frozen stereo-depth-cache-v1 directory")
    args = parser.parse_args()
    result = export_gt_input(SemanticKittiDatasetConfig(root=args.dataset_root, sequence=args.sequence,
        start=args.start, end=args.end, step=args.step, max_depth_m=args.max_depth_m,
        depth_source="cache" if args.depth_cache else "lidar", depth_cache=args.depth_cache), args.output,
        camera_template=args.upstream/"config/replica/okvis2.yaml",
        mapping_template=args.upstream/"config/vbr/se2-driving.yaml", seed=args.seed)
    print(f"Exported {result['selected_frame_count']} sensor-only frames to {args.output}")
