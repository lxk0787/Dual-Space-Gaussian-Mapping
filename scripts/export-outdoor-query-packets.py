#!/usr/bin/env python3
"""Freeze native GT query packets independently of any method prediction."""
import argparse
import json
from pathlib import Path

import numpy as np

from gmmapro.evaluation.outdoor_queries import kitti360_packet, semantickitti_packet
from gmmapro.outdoor.kitti360 import Kitti360Dataset, Kitti360DatasetConfig
from gmmapro.outdoor.semantic_kitti import SemanticKittiDataset, SemanticKittiDatasetConfig
from gmmapro.outdoor.findanything_gt_input import record


def main(args):
    if args.output.exists(): raise FileExistsError(args.output)
    frames=tuple(int(x) for x in args.frames.split(","))
    if not frames or tuple(sorted(set(frames)))!=frames or frames[0]<0:
        raise ValueError("explicit sorted unique frame IDs required")
    args.output.mkdir(parents=True)
    manifest=dict(schema="outdoor-native-query-packets-v1",status="running",frames=[],failures=[],
        requested_frames=list(frames), dataset=args.dataset,sequence=args.sequence,
        query_policy="sensor-only visibility; GT static filter evaluator-only",
        depth_visibility_tolerance_m=.5, code=[record(__file__),
            record(Path(__file__).parents[1]/"src/gmmapro/evaluation/outdoor_queries.py")])
    try:
        if args.dataset=="kitti360":
            dataset=Kitti360Dataset(Kitti360DatasetConfig(args.dataset_root, sequence=args.sequence,
                start=frames[0],end=frames[-1]+1,step=1,require_images=False))
            cache={}
            export=lambda frame:kitti360_packet(dataset,frame,window_cache=cache)
        else:
            dataset=SemanticKittiDataset(SemanticKittiDatasetConfig(args.dataset_root,sequence=args.sequence,
                start=frames[0],end=frames[-1]+1,step=1,require_images=False))
            export=lambda frame:semantickitti_packet(dataset,frame)
        for frame in frames:
            try:
                packet,metadata=export(frame)
                path=args.output/f"{frame:06d}.npz";np.savez_compressed(path,**packet)
                manifest["frames"].append(dict(frame_id=frame,packet=record(path),provenance=metadata))
                print(f"{args.dataset} {frame}: {metadata['observed_points']}/{metadata['input_points']} observable queries",flush=True)
            except Exception as error:
                manifest["failures"].append(dict(frame_id=frame,type=type(error).__name__,message=str(error)))
        manifest["status"]="partial_failure" if manifest["failures"] else "complete"
    except Exception as error:
        manifest["status"]="failed";manifest["failures"].append(dict(type=type(error).__name__,message=str(error)));raise
    finally:
        (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    if manifest["failures"]:raise RuntimeError("query export failures retained in manifest")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",choices=("kitti360","semantickitti"),required=True)
    parser.add_argument("--dataset-root",type=Path,required=True)
    parser.add_argument("--sequence",type=int,required=True)
    parser.add_argument("--frames",required=True)
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args())
