#!/usr/bin/env bash
# One recoverable command; no threshold/model/input edits or new downloads.
set -euo pipefail
cd /root/gmmappro
nav_python=/data/external/navigation_benchmarks/splatplan-env/bin/python
nav_root=/runs/navigation-matched-complete-v2-20261106
nav_output=/runs/navigation-matched-report-20261106
nav_release=/root/gmmappro/reports/latest/navigation_matched_complete_20261106
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$nav_root"
if [[ -f "$nav_release/validation.json" ]]; then
  "$nav_python" -c '
import hashlib,json,pathlib
p=pathlib.Path("/root/gmmappro/reports/latest/navigation_matched_complete_20261106")
for name in ("validation.json","supplement_validation.json"):
    if not (p/name).exists(): continue
    d=json.loads((p/name).read_text())
    assert d["valid"]
    for file,digest in d["artifacts"].items():
        assert hashlib.sha256((p/file).read_bytes()).hexdigest()==digest,file
print("Existing validated release preserved; no GPU run or timing/resource overwrite.")
'
  exit 0
fi
if [[ ! -f "$nav_root/complete.json" ]]; then
  : "${NAV_MATCHED_GPUS:?Set two explicitly checked low-load GPU UUIDs}"
  nvidia-smi --query-gpu=index,uuid,name,memory.used,utilization.gpu --format=csv > "$nav_root/launch-gpus.csv"
  "$nav_python" scripts/run-navigation-matched-complete.py --root "$nav_root" \
    --gpu-pairs "$NAV_MATCHED_GPUS" --cores 12,78 > "$nav_root/planning.log" 2>&1
else
  "$nav_python" -c 'import json; d=json.load(open("/runs/navigation-matched-complete-v2-20261106/complete.json")); assert d["queries"]==4500 and d["scenes"]==30'
fi
if [[ ! -f "$nav_root/evaluation_complete.json" ]]; then
  CUDA_VISIBLE_DEVICES='' "$nav_python" scripts/evaluate-navigation-matched-complete.py \
    --root "$nav_root" --workers 6 > "$nav_root/evaluation.log" 2>&1
fi
CUDA_VISIBLE_DEVICES='' "$nav_python" scripts/evaluate-navigation-matched-complete.py \
  --root "$nav_root" --mode report --output "$nav_output" > "$nav_root/report.log" 2>&1
CUDA_VISIBLE_DEVICES='' "$nav_python" -c '
import hashlib,json,pathlib
p=pathlib.Path("/runs/navigation-matched-report-20261106")
v=json.loads((p/"validation.json").read_text())
assert v["valid"] and v["records"]==4500 and v["rrt_exact_agreements"]==900
for name,digest in v["artifacts"].items():
    assert hashlib.sha256((p/name).read_bytes()).hexdigest()==digest,name
print("All4500 records and900 exact CPU/CUDA RRT path pairs validated")
'
if [[ ! -e "$nav_release" ]]; then
  cp -a "$nav_output" "$nav_release"
fi
printf '%s\n' 'DONE: fresh matched navigation complete and validated; ready for review/commit.'
