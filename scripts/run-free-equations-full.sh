#!/usr/bin/env bash
set -euo pipefail
cd /root/gmmappro
gpu_id="${1:?Pass one explicitly checked compatible GPU UUID}"
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
solver_python=/data/external/navigation_benchmarks/splatplan-env/bin/python
"$solver_python" -m pytest -q tests/test_navigation_free_conic.py tests/test_navigation_free_metric_qp.py tests/test_navigation_trajectory_metrics.py
"$solver_python" scripts/run-free-equations-navigation.py --root /runs/navigation-free-equations-full-v1 --metric-weight .001 --gpus "$gpu_id"
if [[ ! -f /runs/navigation-free-equations-timing-v1/timing.json ]]; then
  CUDA_VISIBLE_DEVICES="$gpu_id" "$solver_python" scripts/time-free-equations-navigation.py --gpu "$gpu_id"
fi
CUDA_VISIBLE_DEVICES='' python scripts/report-free-equations-navigation.py
CUDA_VISIBLE_DEVICES='' python scripts/validate-free-equations-navigation.py
