#!/usr/bin/env python3
"""Finite, low-polling full-scene lane; never chooses algorithms from scores."""
import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def commands(candidate, scenes, gpu, output_root):
    from gmmapro.outdoor.unified_candidate import BASES
    if candidate not in BASES:
        raise ValueError("unknown frozen candidate")
    caches = {
        "kitti360": "/runs/outdoor-unified-20260915/proposals-kitti360-r2",
        "semantickitti": "/runs/deadline-20260912-outdoor-dev/fastsam-s-full/seq08",
        "Downtown": "/runs/outdoor-unified-20260915/proposals-tartanground",
        "Gascola": "/runs/outdoor-common-environments-v1/proposals-Gascola",
        "SeasonalForestAutumn": "/runs/outdoor-common-environments-v1/proposals-SeasonalForestAutumn",
    }
    result = []
    for scene in scenes:
        if scene not in caches:
            raise ValueError("scene outside registered development/transfer set")
        output = output_root / ("full-" + candidate + "-" + scene)
        if output.exists():
            raise FileExistsError(output)
        if not (Path(caches[scene]) / "manifest.json").is_file():
            raise FileNotFoundError(caches[scene])
        if scene in ("Gascola", "SeasonalForestAutumn"):
            cmd = [sys.executable, str(ROOT / "scripts/run-tartanground-unified-extra.py"),
                   "--suite", str(ROOT / "configs/benchmark/outdoor_common_environments_v1.json"),
                   "--scene", scene]
        else:
            cmd = [sys.executable, str(ROOT / "scripts/run-outdoor-unified-candidate.py"),
                   "--dataset", "tartanground" if scene == "Downtown" else scene]
        cmd += ["--candidate", candidate, "--gpu", str(gpu), "--proposals", caches[scene], "--output", str(output)]
        result.append(dict(scene=scene, command=cmd, output=str(output), status="pending"))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", required=True)
    p.add_argument("--scenes", required=True)
    p.add_argument("--gpu", required=True, type=int)
    p.add_argument("--output-root", required=True, type=Path)
    p.add_argument("--deadline-utc", required=True, help="ISO-8601 absolute deadline with timezone")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--wait-lane-manifest", type=Path, help="Start only after this existing lane stops using its GPU")
    a = p.parse_args()
    deadline = dt.datetime.fromisoformat(a.deadline_utc)
    if deadline.tzinfo is None:
        raise ValueError("deadline requires timezone")
    jobs = commands(a.candidate, a.scenes.split(","), a.gpu, a.output_root)
    if a.dry_run:
        print(json.dumps(jobs, indent=2)); return
    if deadline.timestamp() <= time.time():
        raise ValueError("deadline is in the past")
    a.output_root.mkdir(parents=True, exist_ok=True)
    manifest = a.output_root / f"lane-{a.candidate}-gpu{a.gpu}.json"
    if manifest.exists():
        raise FileExistsError(manifest)
    state = dict(status="running", jobs=jobs, deadline_utc=deadline.isoformat(), gpu=a.gpu,
                 started_unix=time.time(), pid=os.getpid(), failures=[])
    if a.wait_lane_manifest is not None:
        state["predecessor_lane"] = str(a.wait_lane_manifest.resolve())
    def save():
        temporary = manifest.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n")
        temporary.replace(manifest)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OPENBLAS_NUM_THREADS="1",
               OMP_NUM_THREADS="4", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    if a.candidate == "U9":
        # Upstream SAN needs legacy Transformer APIs. Do not mutate the
        # environment of concurrent NACLIP/OVI/reference jobs.
        env["PYTHONPATH"] = "/data/env-overlays/san-20260919:" + env["PYTHONPATH"]
        env["WANDB_MODE"] = "disabled"
    save()
    for job in jobs:
        proc = None
        try:
            while True:
                if time.time() >= deadline.timestamp() - 300:
                    raise TimeoutError("no new launch in final five minutes")
                if a.wait_lane_manifest is not None:
                    predecessor = json.loads(a.wait_lane_manifest.read_text())
                    if predecessor["gpu"] != a.gpu:
                        raise ValueError("predecessor lane must use this same explicit GPU")
                    if predecessor["status"] not in ("complete", "completed_with_failures", "interrupted"):
                        job.update(status="waiting_predecessor"); save(); time.sleep(30); continue
                snapshot = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,memory.free,utilization.gpu",
                            "--format=csv,noheader,nounits"], text=True)
                row = next(r for r in csv.reader(snapshot.splitlines(), skipinitialspace=True) if int(r[0]) == a.gpu)
                if "4090" not in row[1]:
                    raise ValueError("frozen native CUDA build requires compatible RTX4090")
                if int(row[2]) >= 12000 and int(row[3]) <= 40:
                    break
                job.update(status="waiting_gpu"); save(); time.sleep(30)
            job.update(status="running", gpu_snapshot=snapshot, started_unix=time.time()); save()
            log = a.output_root / (a.candidate + "-" + job["scene"] + ".log")
            with log.open("x") as stream:
                proc = subprocess.Popen(job["command"], cwd=ROOT, env=env,
                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                job.update(pid=proc.pid, log=str(log)); save()
                while proc.poll() is None:
                    if time.time() >= deadline.timestamp():
                        raise TimeoutError("absolute deadline reached")
                    time.sleep(30)
                job.update(returncode=proc.returncode, wall_s=time.time()-job["started_unix"])
                if proc.returncode:
                    raise RuntimeError("run failed; retained log " + str(log))
            result = json.loads((Path(job["output"]) / "unified_status.json").read_text())
            if result["status"] != "complete":
                raise RuntimeError("run exited without complete evaluation")
            job["status"] = "complete"
        except BaseException as exc:
            if proc is not None and proc.poll() is None:
                # Only this exact newly-created process group, never other jobs.
                os.killpg(proc.pid, signal.SIGTERM)
                try: proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL); proc.wait()
            job.update(status="failed", failure=dict(type=type(exc).__name__, message=str(exc)))
            state["failures"].append(dict(scene=job["scene"], **job["failure"]))
            if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                state["status"] = "interrupted"; save(); raise
        finally:
            save()
    state.update(status="complete" if not state["failures"] else "completed_with_failures", finished_unix=time.time())
    save()
    print(json.dumps(state, indent=2))
    return 1 if state["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
