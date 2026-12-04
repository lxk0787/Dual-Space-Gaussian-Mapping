#!/usr/bin/env bash
# Report/figure-only refresh from complete frozen runs, no planning or GPU.
set -euo pipefail
cd /root/gmmappro
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
report_dir=${1:-reports/latest/navigation_ego_extra_20261023}
python scripts/report-foci-navigation-full.py --cohort ego \
  --foci-root /runs/ego-navigation-foci-v1 --baseline-root /runs/ego-navigation-baselines-v1 \
  --fix-root /runs/ego-navigation-gridfix-v1 --out "$report_dir"
python scripts/report-ego-navigation-details.py --report "$report_dir"
python scripts/render-certified-navigation-gallery.py --report "$report_dir" --out "$report_dir/visual_gallery" \
  --reuse-gallery /runs/ego-navigation-full-v1/report/visual_gallery
