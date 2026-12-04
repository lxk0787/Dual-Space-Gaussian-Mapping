#!/usr/bin/env bash
# Freeze once, run all methods, preserve failures, then report; no score tuning.
set -euo pipefail
cd /root/gmmappro
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
input_root=/runs/ego-navigation-inputs-v1/scenes
scenes=EGO_forest_seed1,EGO_forest_seed2,EGO_forest_seed3
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader
python scripts/run-certified-free-comparison.py \
  --root /runs/ego-navigation-baselines-v1 --input-root "$input_root" --scenes "$scenes" \
  --methods splat,sfc3,sfc4,rrtstar,native_free_seed,native_free_constraints --workers 8 \
  > /runs/ego-navigation-baselines-v1.log 2>&1 &
base_pid=$!
python scripts/run-certified-free-gridfix.py \
  --root /runs/ego-navigation-gridfix-v1 --input-root "$input_root" --scenes "$scenes" --workers 9 \
  > /runs/ego-navigation-gridfix-v1.log 2>&1 &
fix_pid=$!
python scripts/run-foci-gmmap-benchmark.py --root /runs/ego-navigation-foci-v1 \
  --input-root "$input_root" --scenes "$scenes" --gpus 3,0 \
  > /runs/ego-navigation-foci-v1.log 2>&1 &
foci_pid=$!
result=0
wait "$base_pid" || result=1
wait "$fix_pid" || result=1
wait "$foci_pid" || result=1
if [ "$result" != 0 ]; then
  echo 'Incomplete workers: preserve all logs and inspect; no complete report published.'
  exit "$result"
fi
python scripts/report-foci-navigation-full.py --cohort ego \
  --foci-root /runs/ego-navigation-foci-v1 --baseline-root /runs/ego-navigation-baselines-v1 \
  --fix-root /runs/ego-navigation-gridfix-v1 --out /runs/ego-navigation-full-v1/report
python scripts/report-ego-navigation-details.py --report /runs/ego-navigation-full-v1/report
python scripts/render-certified-navigation-gallery.py --report /runs/ego-navigation-full-v1/report \
  --out /runs/ego-navigation-full-v1/report/visual_gallery
