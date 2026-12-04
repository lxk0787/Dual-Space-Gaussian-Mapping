#!/usr/bin/env bash
set -euo pipefail
dataset=${1:?dataset required}
gpu=${2:?physical GPU required}
run_root=/runs/outdoor-daaam-sam3-20260922
case "$dataset" in
  kitti360) reference=/runs/outdoor-unified-20260915/proposals-kitti360-r2 ;;
  semantickitti) reference=/runs/deadline-20260912-outdoor-dev/fastsam-s-full/seq08 ;;
  tartanground) reference=/runs/outdoor-unified-20260915/proposals-tartanground ;;
  *) exit 2 ;;
esac
nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH=src:/data/external/sam3 \
 /data/envs/sam3/bin/python scripts/generate-outdoor-sam3-proposals.py \
 --reference-cache "$reference" --dataset "$dataset" --gpu "$gpu" \
 --output "$run_root/sam3-full-$dataset" \
 > "$run_root/logs/sam3-full-$dataset.log" 2>&1
PYTHONPATH=src /opt/conda/envs/gmmappro/bin/python scripts/run-outdoor-unified-candidate.py \
 --candidate U7 --dataset "$dataset" --gpu "$gpu" \
 --proposals "$run_root/sam3-full-$dataset" \
 --output "$run_root/u7-sam3-full-$dataset" \
 --proposal-frontend-config configs/benchmark/outdoor_u7_sam3_frontend_v1.json \
 > "$run_root/logs/u7-sam3-full-$dataset.log" 2>&1
