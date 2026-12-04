#!/usr/bin/env bash
set -euo pipefail
cd /root/gmmappro
control_root=/runs/navigation-narrow-v1/splat-no-free-control
while [[ ! -f "$control_root/complete.json" ]]; do sleep 30; done
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
report_dir=reports/latest/navigation_narrow_complete_20261027
previous_report=/runs/navigation-narrow-v1/report-five-methods
# Preserve the validated five-method intermediate report before publishing six.
if [[ -f "$report_dir/complete.json" && ! -e "$previous_report" ]]; then
    mv "$report_dir" "$previous_report"
fi
python scripts/report-narrow-navigation.py --control-root "$control_root"
pytest -q > /runs/navigation-narrow-final-pytest.log 2>&1
ctest --test-dir third_party/GMMap/build-cpu --output-on-failure > /runs/navigation-narrow-final-ctest.log 2>&1
