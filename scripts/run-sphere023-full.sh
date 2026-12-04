#!/usr/bin/env bash
set -euo pipefail
cd /root/gmmappro
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
nav_python=/data/external/navigation_benchmarks/splatplan-env/bin/python
nav_gpu="${1:?Pass the UUID of a checked low-load GPU}"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
"$nav_python" scripts/prepare-sphere023-assets.py
CUDA_VISIBLE_DEVICES='' "$nav_python" scripts/prepare-navigation-indoor-field.py \
 --source /runs/navigation-sphere023-assets-v1/inputs --root /runs/navigation-sphere023-field-v1 \
 --reuse-root /runs/navigation-indoor-field-v1 --scenes all --workers 4
if [[ ! -f /runs/navigation-sphere023-full-v1/complete.json ]]; then
 "$nav_python" scripts/run-sphere023-navigation.py --gpu "$nav_gpu" --workers 16
fi
"$nav_python" scripts/audit-sphere023-field.py
"$nav_python" scripts/report-sphere023-navigation.py
