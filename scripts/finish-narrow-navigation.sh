#!/usr/bin/env bash
# Idempotent report/test stage; algorithms and frozen run config are untouched.
set -euo pipefail
cd /root/gmmappro
run_root=/runs/navigation-narrow-v1/full
while [[ ! -f "$run_root/complete.json" ]]; do sleep 30; done
while [[ ! -f "$run_root/baseline_refresh_complete.json" ]]; do sleep 30; done
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python scripts/report-narrow-navigation.py --root "$run_root"
pytest -q > /runs/navigation-narrow-final-pytest.log 2>&1
ctest --test-dir third_party/GMMap/build-cpu --output-on-failure > /runs/navigation-narrow-final-ctest.log 2>&1
