#!/usr/bin/env bash
set -euo pipefail
cd /root/gmmappro
root=/runs/navigation-graded-sigma1-v1
source_root=/runs/navigation-graded-v1
solver=/data/external/navigation_benchmarks/splatplan-env/bin/python
export PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$root"
for name in inputs scene_catalog.json prepare_complete.json input_audit.json; do
  if [ ! -e "$root/$name" ]; then ln -s "$source_root/$name" "$root/$name"; fi
done
python scripts/audit-graded-sigma.py --inputs "$root/inputs" --sigma 1 --out "$root/sigma_feasibility.json" > "$root/sigma_feasibility.log" 2>&1
python scripts/diagnose-graded-navigation-inputs.py --root "$root" --sigma 1 > "$root/map_support_diagnostics.log" 2>&1
python -m pytest -q > "$root/pytest.log" 2>&1
"$solver" -m pytest -q tests/test_navigation_graded_benchmark.py tests/test_navigation_official_so3.py > "$root/solver-tests.log" 2>&1
ctest --test-dir third_party/GMMap/build-cpu --output-on-failure > "$root/ctest.log" 2>&1
bash scripts/capture-run-manifest.sh "$root/environment" > "$root/manifest_capture.log" 2>&1
"$solver" scripts/run-narrow-navigation.py --root "$root/full" --inputs "$root/inputs" --occupied-sigma 1 --workers 24 > "$root/full.log" 2>&1
"$solver" scripts/run-narrow-navigation.py --root "$root/control" --inputs "$root/inputs" --occupied-sigma 1 --workers 24 --methods free_witness_splat --disable-native-free > "$root/control.log" 2>&1
python scripts/report-graded-navigation.py --root "$root" --out reports/latest/navigation_graded_sigma1_20261028 > "$root/report.log" 2>&1
