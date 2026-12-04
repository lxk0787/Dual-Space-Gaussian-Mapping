#!/usr/bin/env bash
set -euo pipefail
cd /root/gmmappro
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
nav_python=/data/external/navigation_benchmarks/splatplan-env/bin/python
while [[ ! -f /runs/navigation-sphere023-full-v1/complete.json ]]; do sleep 20; done
"$nav_python" scripts/audit-sphere023-field.py
"$nav_python" scripts/report-sphere023-navigation.py
python -m pytest -q > /runs/navigation-sphere023-release-pytest.log 2>&1
ctest --test-dir third_party/GMMap/build-cpu --output-on-failure > /runs/navigation-sphere023-release-ctest.log 2>&1
