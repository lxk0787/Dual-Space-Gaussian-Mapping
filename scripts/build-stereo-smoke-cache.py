#!/usr/bin/env python3
"""Build exactly two sensor-only stereo frames for native integration smoke."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import cv2
import numpy as np

from gmmapro.outdoor.findanything_gt_input import record
from gmmapro.outdoor.semantic_kitti import read_calibration
from gmmapro.outdoor.stereo_rectification import StereoPairRectification
from gmmapro.outdoor.stereo_smoke import StereoSmokeConfig, stereo_smoke_depth


def main(args):
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    sequence_dir=args.dataset_root/"dataset/sequences/08"
    if not sequence_dir.is_dir():
        sequence_dir=args.dataset_root/"sequences/08"
    calibration_path=sequence_dir/"calib.txt"
    config=StereoSmokeConfig()
    manifest={"schema":"stereo-depth-cache-v1","status":"running","sequence":8,"camera":2,
        "selected_frames":[0,1],"frames":[],"failures":[],"gt_semantics_instances_accessed":False,
        "benchmark_metrics_valid":False,"depth_quantity":"camera_z_metres",
        "scope":"exactly two frames, classical stereo sensor-contract smoke; not FindAnything paper input",
        "started_utc":datetime.now(timezone.utc).isoformat(),
        "config":asdict(config),"script":record(__file__),
        "module":record(Path(__file__).resolve().parents[1]/"src/gmmapro/outdoor/stereo_smoke.py"),
        "depth_module":record(Path(__file__).resolve().parents[1]/"src/gmmapro/outdoor/stereo_depth.py"),
        "rectification_module":record(Path(__file__).resolve().parents[1]/"src/gmmapro/outdoor/stereo_rectification.py"),
        "opencv_version":cv2.__version__,"opencv_threads":1,"numpy_version":np.__version__}
    args.output.mkdir(parents=True)
    cv2.setNumThreads(1)
    (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    try:
        manifest["calibration"]=record(calibration_path)
        projections=read_calibration(calibration_path)
        rectification=None
        for frame in (0,1):
            left_path=sequence_dir/f"image_2/{frame:06d}.png"
            right_path=args.right_dir/f"{frame:06d}.png"
            inputs={"left_image":record(left_path),"right_image":record(right_path)}
            left,right=cv2.imread(str(left_path)),cv2.imread(str(right_path))
            if left is None or right is None:
                raise ValueError("unreadable stereo input")
            if "image_size" in manifest and manifest["image_size"]!=list(left.shape[:2]):
                raise ValueError("image size changes across frames")
            manifest["image_size"]=list(left.shape[:2])
            start=time.perf_counter()
            if rectification is None:
                rectification=StereoPairRectification.from_projection(
                    projections["P2"],projections["P3"],left.shape[:2])
                manifest["rectification"]=rectification.manifest()
                manifest["stereo_calibration"]=asdict(rectification.calibration)
            rect_left,rect_right=rectification.images(left,right)
            # Do not prematurely discard original-z <= 10 m just because
            # rotation changes its rectified z slightly. Final gate is native z.
            rect_config=replace(config,max_depth_m=float(config.max_depth_m*
                np.max(rectification.native_ray_rectified_z)))
            rect_depth,statistics=stereo_smoke_depth(rect_left,rect_right,
                rectification.calibration,rect_config)
            depth=rectification.restore_depth(rect_depth,max_depth_m=config.max_depth_m)
            statistics.update(rectified_valid_fraction=statistics['valid_fraction'],
                valid_fraction=float(np.isfinite(depth).mean()),
                valid_pixels=int(np.isfinite(depth).sum()),native_max_depth_m=config.max_depth_m)
            elapsed=time.perf_counter()-start
            if not np.isfinite(depth).any():
                raise ValueError("all-invalid stereo depth; not a usable smoke")
            output=args.output/f"{frame:06d}.npy"
            np.save(output,depth,allow_pickle=False)
            if record(left_path)!=inputs["left_image"] or record(right_path)!=inputs["right_image"]:
                raise ValueError("stereo source changed during computation")
            manifest["frames"].append(dict(frame_id=frame,depth=record(output),
                elapsed_s=elapsed,statistics=statistics,**inputs))
        if record(calibration_path)!=manifest["calibration"]:
            raise ValueError("calibration changed during computation")
        manifest["status"]="complete"
    except Exception as error:
        manifest.update(status="failed",failures=[{"type":type(error).__name__,"message":str(error)}])
        raise
    finally:
        manifest["finished_utc"]=datetime.now(timezone.utc).isoformat()
        (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"status":manifest["status"],"valid_fractions":[
        row["statistics"]["valid_fraction"] for row in manifest["frames"]]}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root",type=Path,default=Path("/data/datasets/semantic_kitti"))
    parser.add_argument("--right-dir",type=Path,default=Path("/runs/findanything-stereo-preflight/right"))
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args())
