#!/usr/bin/env bash
set -euo pipefail
cd /root/gmmappro
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
nav_python=/data/external/navigation_benchmarks/splatplan-env/bin/python
while [[ ! -f /runs/navigation-ground-full-v1/complete.json ]]; do sleep 20; done
"$nav_python" scripts/report-ground-splat.py
"$nav_python" scripts/validate-ground-splat-release.py
