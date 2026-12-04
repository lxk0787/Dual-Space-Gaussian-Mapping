#!/usr/bin/env bash
# CPU-only; existing validated predictions are resumed, never overwritten.
set -euo pipefail
cd /root/gmmappro
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
pytest -q tests/test_navigation_rrt_uncapped.py tests/test_navigation_contact_native.py tests/test_navigation_free_metric_qp.py
python scripts/run-ground-rrt-uncapped.py \
  --root /runs/navigation-ground-rrt-uncapped-smoke-v1 \
  --scenes easy_01_offset_doors,medium_03_pillar_gates,hard_05_warehouse,hard_09_two_storey_switchback \
  --seeds 0 --tasks 1 --workers 4
python scripts/audit-ground-rrt-native.py
python scripts/run-ground-rrt-native-uncapped.py --workers 32
python scripts/report-ground-rrt-uncapped.py \
  --root /runs/navigation-ground-rrt-native-uncapped-v1
python scripts/validate-ground-rrt-uncapped.py
ctest --test-dir third_party/GMMap/build-cpu --output-on-failure
