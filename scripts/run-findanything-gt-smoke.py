#!/usr/bin/env python3
"""Run and retain a bounded native FindAnything GT-input development prefix."""
from __future__ import annotations
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from gmmapro.outdoor.findanything_gt_input import record

MODELS = {
    "esam-model.pt": "428d6c0409fffa6f9b5ce713ca635d22b2f4800817c1e4daed323d5c2e38735e",
    "vl-vision-model.pt": "fbd6423f00f9389a3c9ada9d5b49205ac935afcc6a32230d2c061f057e3907fa",
}


def gpu_uuid(query_output, requested):
    rows=list(csv.reader(query_output.splitlines(),skipinitialspace=True))
    matches=[row for row in rows[1:] if int(row[0])==requested]
    if len(matches)!=1 or not matches[0][1].startswith("GPU-"):
        raise ValueError("cannot resolve requested nvidia-smi GPU index to UUID")
    return matches[0][1]


def git(path, *args):
    return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()


def geometry_contract_input(info):
    """Test the same calibration on two actual inputs, without truncating run."""
    if len(info["frames"]) < 2: raise ValueError("geometry contract needs two observations")
    return dict(info, frames=info["frames"][:2], selected_frame_count=2,
                diagnostic_only="two-frame CPU contract; native runtime consumes the complete original input")


def validate_runtime_scope(expected_frames, allow_full_sequence=False, registered_scene=None):
    if registered_scene == 'kitti360_0000' and expected_frames == 955 and allow_full_sequence:
        return
    if not (2 <= expected_frames <= 200 or allow_full_sequence and expected_frames == 4071):
        raise ValueError('bounded prefix or explicitly authorized full sequence-08 required')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--binary", type=Path, default=Path("/data/build/OKVIS2-X-findanything/findanything_gt_rgbd"))
    p.add_argument("--upstream", type=Path, default=Path("/data/external/OKVIS2-X"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--expected-frames", type=int, default=2,
                   help="explicit length gate; default retains the two-frame smoke contract")
    p.add_argument("--network-input",choices=("native","canonical-640x480"),default="native")
    p.add_argument('--allow-full-sequence', action='store_true')
    p.add_argument('--registered-scene', choices=('kitti360_0000',))
    p.add_argument('--stage-timeout-s', type=int, default=600)
    args=p.parse_args()
    validate_runtime_scope(args.expected_frames, args.allow_full_sequence, args.registered_scene)
    if args.stage_timeout_s < 1: raise ValueError('positive stage timeout required')
    if args.output.exists(): raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    manifest={"schema":"findanything-native-gt-smoke-v1", "status":"running", "failures":[],
        "started_utc":datetime.now(timezone.utc).isoformat(), "commands":[],
        "baseline_metrics_valid":False,
        "scope":"Sensor-only GT-input integration, not SLAM or an accuracy table",
        "full_sequence_authorized":args.allow_full_sequence,
        "stage_timeout_s":args.stage_timeout_s,
        "expected_frames":args.expected_frames,"network_input":args.network_input}
    try:
        info=json.loads((args.input/"input.json").read_text())
        if info["status"]!="complete" or len(info["frames"])!=args.expected_frames or info["gt_semantics_instances_accessed"]:
            raise ValueError("complete sensor-only input with exactly the requested frame count required")
        if args.registered_scene == 'kitti360_0000':
            ref = json.loads(Path('/runs/kitti360-v22-public9/seq0000/seed-0/manifest.json').read_text())
            if (info.get('dataset') != 'KITTI-360' or info['sequence'] != 0 or
                    [row['frame_id'] for row in info['frames']] != ref['selected_frames']):
                raise ValueError('registered KITTI360 full source mismatch')
        elif args.expected_frames > 200 and (info['sequence'] != 8 or
                [row['frame_id'] for row in info['frames']] != list(range(4071))):
            raise ValueError('full-sequence authorization is restricted to contiguous public sequence-08')
        for item in [*info["sources"], info["camera_config"],info["mapping_config"],
                     *[frame[field] for frame in info["frames"] for field in ("rgb", "depth")],
                     *[frame[field] for frame in info["frames"]
                       for field in ("lidar", "sensor_depth", "sensor_rgb") if field in frame]]:
            if record(item["path"])["sha256"]!=item["sha256"]: raise ValueError("source hash changed: "+item["path"])
        if git(args.upstream, "diff", "--ignore-submodules", "--stat") or git(args.upstream,"diff","--cached","--stat"):
            raise RuntimeError("commit reviewed upstream source before runtime")
        model_info={name:record(args.binary.parent/name) for name in MODELS}
        if any(model_info[name]["sha256"]!=digest for name,digest in MODELS.items()):
            raise ValueError("official model hash mismatch")
        gpu_state=subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu","--format=csv"],text=True)
        manifest.update(input=record(args.input/"input.json"), executable=record(args.binary), models=model_info,
            upstream_commit=git(args.upstream,"rev-parse","HEAD"),
            upstream_branch=git(args.upstream,"branch","--show-current"),
            integration_commit=git(Path(__file__).resolve().parents[1],"rev-parse","HEAD"),
            runner=record(__file__), gpu_state=gpu_state, gpu=args.gpu,
            environment={"CUDA_DEVICE_ORDER":"PCI_BUS_ID",
                         "CUDA_VISIBLE_DEVICES":gpu_uuid(gpu_state,args.gpu),"OMP_NUM_THREADS":str(args.threads),
                         "OPENBLAS_NUM_THREADS":"1"})
        env=os.environ.copy(); env.update(manifest["environment"])
        cmd=[str(args.binary),str(args.input/"camera.yaml"),str(args.input/"mapping.yaml"),
             str(args.input/"input.json"),str(args.output/"native")]
        contract_path=args.output/"geometry_contract_input.json"
        contract_path.write_text(json.dumps(geometry_contract_input(info),indent=2)+"\n")
        manifest["geometry_contract_input"]=record(contract_path)
        for name, suffix in (("validate",["--validate-inputs"]),("geometry_contract",["--geometry-contract-test"]),("native",[])):
            command=cmd+suffix
            if args.network_input=="canonical-640x480": command.append("--canonical-network-640x480")
            if name=="geometry_contract": command[3]=str(contract_path)
            stage={"name":name,"argv":command,"started_utc":datetime.now(timezone.utc).isoformat()}
            manifest["commands"].append(stage)
            (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
            start=time.monotonic()
            with (args.output/f"{name}.log").open("w") as log:
                process=subprocess.run(command, stdout=log,stderr=subprocess.STDOUT,env=env,timeout=args.stage_timeout_s)
            stage.update(returncode=process.returncode,wall_s=time.monotonic()-start,
                         log=record(args.output/f"{name}.log"))
            if process.returncode: raise RuntimeError(f"{name} returned {process.returncode}; see saved log")
        completion=json.loads((args.output/"native/completion.json").read_text())
        if completion["status"]!="complete" or completion["selected_frames"]!=args.expected_frames:
            raise ValueError("native completion mismatch")
        manifest.update(status="complete",completion=completion,
            artifacts=[record(path) for path in sorted((args.output/"native").iterdir()) if path.is_file()])
    except Exception as error:
        manifest.update(status="failed",failures=[{"type":type(error).__name__,"message":str(error)}])
        raise
    finally:
        manifest["finished_utc"]=datetime.now(timezone.utc).isoformat()
        (args.output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(f"Native {args.expected_frames}-frame integration completed: {args.output}")


if __name__=="__main__": main()
