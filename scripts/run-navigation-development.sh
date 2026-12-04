#!/usr/bin/env bash
# Frozen-map CPU development; no GPU allocation, no source-map mutation.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="src:third_party/GMMap/build-cpu/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES=""
task_root="${1:-/runs/navigation-v3-20261010}"
mkdir -p "$task_root"
run_scene() {
  local scene="$1"
  mkdir -p "$task_root/$scene"
  if [[ ! -f "$task_root/$scene/geometry.npz" && -f "/runs/navigation-v1-20261010/$scene/geometry.npz" ]]; then
    cp "/runs/navigation-v1-20261010/$scene/geometry.npz" "$task_root/$scene/geometry.npz"
    cp "/runs/navigation-v1-20261010/$scene/assets.json" "$task_root/$scene/assets.json"
  fi
  python scripts/run-ellipsoid-navigation.py --scene "$scene" --root "$task_root" > "$task_root/$scene/navigation.log" 2>&1
  python scripts/run-ellipsoid-retrieval.py --scene "$scene" --root "$task_root" > "$task_root/$scene/retrieval.log" 2>&1
}
run_scene office0 & task_a=$!
run_scene room0 & task_b=$!
wait "$task_a";wait "$task_b"
run_scene kitti360-0000 & task_a=$!
run_scene semantickitti-0008 & task_b=$!
wait "$task_a";wait "$task_b"
