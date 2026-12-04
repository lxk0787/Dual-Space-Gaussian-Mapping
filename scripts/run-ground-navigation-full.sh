#!/usr/bin/env bash
set -euo pipefail
cd /root/gmmappro
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
nav_python=/data/external/navigation_benchmarks/splatplan-env/bin/python
nav_devices="${1:?Pass a checked low-load GPU UUID}"
if [[ -n "${2-}" ]]; then nav_devices="$nav_devices,$2"; fi
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
"$nav_python" scripts/prepare-ground-navigation.py
if [[ ! -f /runs/navigation-ground-field-v1/build_complete.json ]]; then
 CUDA_VISIBLE_DEVICES='' "$nav_python" scripts/prepare-navigation-indoor-field.py \
  --source /runs/navigation-ground-assets-v3/inputs --root /runs/navigation-ground-field-v1 \
  --scenes all --views 360 --workers 4
fi
if [[ ! -f /runs/navigation-ground-full-v1/complete.json ]]; then
 "$nav_python" scripts/run-ground-splat.py --gpus "$nav_devices" --workers 12
fi
"$nav_python" scripts/report-ground-splat.py
"$nav_python" scripts/validate-ground-splat-release.py
