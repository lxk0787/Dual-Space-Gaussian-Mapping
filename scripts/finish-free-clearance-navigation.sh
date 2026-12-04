#!/usr/bin/env bash
# Finish frozen full run, matched-device timing and immutable rich publication.
set -euo pipefail
cd /root/gmmappro
gpu_id="${1:?Pass explicitly checked compatible GPU UUID}"
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
solver_python=/data/external/navigation_benchmarks/splatplan-env/bin/python
while [[ ! -f /runs/navigation-free-clearance-full-v2/complete.json ]]; do sleep 30; done
python - <<'PY'
import json
from pathlib import Path
x=json.loads(Path('/runs/navigation-free-clearance-full-v2/complete.json').read_text())
assert not x['failed_workers'] and x['finished_workers']==x['expected_workers']==90,x
PY
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
if [[ ! -f /runs/navigation-free-clearance-timing-v2/timing.json ]]; then
  CUDA_VISIBLE_DEVICES="$gpu_id" "$solver_python" scripts/time-free-clearance-navigation.py --gpu "$gpu_id"
fi
CUDA_VISIBLE_DEVICES='' python scripts/report-free-clearance-navigation.py
