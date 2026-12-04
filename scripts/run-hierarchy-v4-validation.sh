#!/usr/bin/env bash
# Deterministic CPU validation only; no network/model/GPU work or threshold changes.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:third_party/OVI-MAP:third_party/OVI-MAP/scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=
run_root="${1:?Provide a new validation run directory}"
mkdir -p "$run_root"
pytest -q tests third_party/OVI-MAP/scripts/tests --junitxml="$run_root/tests.xml" > "$run_root/tests.log" 2>&1
ctest --test-dir third_party/GMMap/build-cpu --output-on-failure --output-junit "$run_root/ctest.xml" > "$run_root/ctest.log" 2>&1
for trial in 2 3 4; do
  if (( trial % 2 == 0 )); then engines=(reference current); else engines=(current reference); fi
  for scene in office0 kitti360-0000; do
    for engine in "${engines[@]}"; do
      output="$run_root/$scene-$engine-$trial"
      args=(--scene "$scene" --engine "$engine" --output "$output")
      if [[ "$scene" == kitti360-0000 && "$engine" == current && "$trial" == 2 ]]; then args+=(--decode); fi
      python scripts/validate-hierarchy-v4-publication.py "${args[@]}" > "$output.log" 2>&1
    done
  done
done
python scripts/validate-hierarchy-v3-indoor.py --output "$run_root/office0-final-parity" > "$run_root/office0-final-parity.log" 2>&1
