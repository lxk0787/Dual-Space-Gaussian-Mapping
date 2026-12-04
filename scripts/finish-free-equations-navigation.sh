#!/usr/bin/env bash
# Complete the already-frozen run, then timing, rich report and validation.
set -euo pipefail
cd /root/gmmappro
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while [[ ! -f /runs/navigation-free-equations-full-v1/complete.json ]]; do sleep 30; done
python - <<'PY'
import json
from pathlib import Path
x=json.loads(Path('/runs/navigation-free-equations-full-v1/complete.json').read_text())
assert not x['failed_workers'] and x['finished_workers']==x['expected_workers'],x
PY
gpu_id=GPU-8b49ca6f-40a3-575d-53f1-061a867ddf46
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
if [[ ! -f /runs/navigation-free-equations-timing-v1/timing.json ]]; then
  CUDA_VISIBLE_DEVICES="$gpu_id" /data/external/navigation_benchmarks/splatplan-env/bin/python scripts/time-free-equations-navigation.py --gpu "$gpu_id"
fi
CUDA_VISIBLE_DEVICES='' python scripts/report-free-equations-navigation.py
CUDA_VISIBLE_DEVICES='' python scripts/validate-free-equations-navigation.py
