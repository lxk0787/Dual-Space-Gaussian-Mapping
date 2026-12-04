#!/usr/bin/env bash
# All scenes fixed before execution. Existing baseline results are read by
# the report, never rewritten. Each driver has immutable configs and resume.
set -euo pipefail
cd /root/gmmappro
export PYTHONPATH=src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
input_root=/runs/foci-gmmap-inputs-v1/scenes
new_scenes=Replica_office0,Replica_office1,Replica_office2,Replica_office3,Replica_office4,Replica_room0,Replica_room1,Replica_room2,FOCI_Stonehenge_proxy
python scripts/run-certified-free-comparison.py \
  --root /runs/foci-new-baselines-v1 --input-root "$input_root" --scenes "$new_scenes" \
  --methods splat,sfc3,sfc4,rrtstar,native_free_seed,native_free_constraints --workers 10 \
  > /runs/foci-new-baselines-v1.log 2>&1 &
base_pid=$!
python scripts/run-certified-free-gridfix.py \
  --root /runs/foci-new-gridfix-v1 --input-root "$input_root" --scenes "$new_scenes" --workers 6 \
  > /runs/foci-new-gridfix-v1.log 2>&1 &
fix_pid=$!
python scripts/run-foci-gmmap-benchmark.py --root /runs/foci-gmmap-full-v1 --gpus 3,0 \
  > /runs/foci-gmmap-full-v1.log 2>&1 &
foci_pid=$!
result=0
wait "$base_pid" || result=1
wait "$fix_pid" || result=1
wait "$foci_pid" || result=1
exit "$result"
