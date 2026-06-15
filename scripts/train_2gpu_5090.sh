#!/usr/bin/env bash
# Train detail variants across BOTH 5090s in parallel (60 epochs — loss plateaus
# by ~ep60). GPU0: full(C4) then C2(fast, no Mamba). GPU1: C3 concurrently.
# Each model gets a full GPU -> ~1.9h wall-clock for the two Mamba models.
set -uo pipefail
PY=/data/anhvv/envs/mri5090/bin/python
cd /data/anhvv/ai_nlp_rs
LOG=experiment/logs/train_5090; mkdir -p "$LOG"
EP=60

( export CUDA_VISIBLE_DEVICES=0
  echo "===== GPU0: TRAIN full (C4) ====="
  $PY -u experiment/train.py --variant full    --name detail_full --epochs $EP --batch 4 --device cuda
  echo "===== GPU0: TRAIN c2_sobel (C2) ====="
  $PY -u experiment/train.py --variant c2_sobel --name detail_c2   --epochs $EP --batch 8 --device cuda
  echo "GPU0_DONE"
) > "$LOG/gpu0.log" 2>&1 &
PID0=$!

( export CUDA_VISIBLE_DEVICES=1
  echo "===== GPU1: TRAIN c3_sobel_mamba (C3) ====="
  $PY -u experiment/train.py --variant c3_sobel_mamba --name detail_c3 --epochs $EP --batch 4 --device cuda
  echo "GPU1_DONE"
) > "$LOG/gpu1.log" 2>&1 &
PID1=$!

wait $PID0 $PID1
echo "ALL_TRAIN_2GPU_DONE"
