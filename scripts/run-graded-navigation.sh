#!/usr/bin/env bash
set -euo pipefail
cd /root/gmmappro
root=/runs/navigation-graded-v1
solver=/data/external/navigation_benchmarks/splatplan-env/bin/python
export PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$root"
"$solver" scripts/prepare-graded-navigation.py --root "$root" --workers 4 > "$root/prepare.log" 2>&1
"$solver" scripts/audit-narrow-navigation-inputs.py --root "$root" > "$root/input_audit.log" 2>&1
python -m pytest -q > "$root/pytest.log" 2>&1
"$solver" -m pytest -q tests/test_navigation_graded_benchmark.py tests/test_navigation_official_so3.py > "$root/solver-tests.log" 2>&1
ctest --test-dir third_party/GMMap/build-cpu --output-on-failure > "$root/ctest.log" 2>&1
bash scripts/capture-run-manifest.sh "$root/environment" > "$root/manifest_capture.log" 2>&1
"$solver" scripts/run-narrow-navigation.py --root "$root/full" --inputs "$root/inputs" --workers 24 > "$root/full.log" 2>&1
"$solver" scripts/run-narrow-navigation.py --root "$root/control" --inputs "$root/inputs" --workers 24 \
  --methods free_witness_splat --disable-native-free > "$root/control.log" 2>&1
python scripts/report-graded-navigation.py --root "$root" > "$root/report.log" 2>&1
