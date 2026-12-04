#!/usr/bin/env bash
# Report-only: no expensive map building, GPU jobs, or planner reruns.
set -euo pipefail
cd /root/gmmappro
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
report_dir=${1:-reports/latest/navigation_official_ompl18_20261023}
python scripts/report-foci-navigation-full.py --cohort ompl --out "$report_dir"
python scripts/audit-navigation-official-scenes.py --report "$report_dir"
python scripts/render-certified-navigation-gallery.py \
  --report "$report_dir" --out "$report_dir/visual_gallery" \
  --reuse-gallery /runs/foci-gmmap-full-v1/report/visual_gallery
