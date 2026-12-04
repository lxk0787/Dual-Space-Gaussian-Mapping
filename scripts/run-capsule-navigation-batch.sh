#!/usr/bin/env bash
# CPU only: frozen parameters, all endpoints, bounded search, atomic per-task output.
set -euo pipefail
cd /root/gmmappro
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src
nav_python=/data/external/navigation_benchmarks/splatplan-env/bin/python
nav_runs=${1:?provide an unused /runs output root}
nav_proposals=${2:?provide an unused /runs proposal root}
nav_report=${3:?provide report output folder}
mkdir -p "$nav_runs" "$nav_proposals"
nav_pids=()
for nav_scene in office0 room0; do
  "$nav_python" scripts/run-capsule-navigation.py --scene "$nav_scene" --runs-root "$nav_runs" --official-bezier > "$nav_runs/$nav_scene.log" 2>&1 &
  nav_pids+=("$!")
done
for nav_pid in "${nav_pids[@]}"; do wait "$nav_pid"; done
python scripts/audit-capsule-mesh.py --runs-root "$nav_runs" > "$nav_runs/mesh.log" 2>&1
nav_pids=()
for nav_scene in kitti360-0000 semantickitti-0008; do
  "$nav_python" scripts/run-capsule-navigation.py --scene "$nav_scene" --runs-root "$nav_runs" --official-bezier > "$nav_runs/$nav_scene.log" 2>&1 &
  nav_pids+=("$!")
done
"$nav_python" scripts/run-native-free-proposals.py --scene kitti360-0000 --runs-root "$nav_proposals" > "$nav_proposals/kitti360-0000.log" 2>&1 &
nav_pids+=("$!")
nav_failed=0
for nav_pid in "${nav_pids[@]}"; do
  if ! wait "$nav_pid"; then nav_failed=1; fi
done
if [ "$nav_failed" -ne 0 ]; then
  echo 'At least one process failed; preserve logs and do not generate a complete report.' >&2
  exit 1
fi
python scripts/report-capsule-navigation.py --runs-root "$nav_runs" --proposal-root "$nav_proposals" --out "$nav_report"
