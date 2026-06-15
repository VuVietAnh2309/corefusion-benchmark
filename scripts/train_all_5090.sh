#!/usr/bin/env bash
# Retrain the detail-net variants on the 5090 (GPU 1) under env mri5090.
# fp32, batch 4 (safe ~14GB w/ checkpointed parallel-scan Mamba), 100 epochs.
# Order: full (C4, most important) -> C3 -> C2 (no Mamba, fast).
set -eo pipefail
PY=/data/anhvv/envs/mri5090/bin/python
cd /data/anhvv/ai_nlp_rs
export CUDA_VISIBLE_DEVICES=0   # card 0 is the free one now
LOG=experiment/logs/train_5090
mkdir -p "$LOG"

echo "===== TRAIN full (C4) ====="
$PY -u experiment/train.py --variant full           --name detail_full --epochs 100 --batch 4 --device cuda 2>&1 | tee "$LOG/full.log"

echo "===== TRAIN c3_sobel_mamba (C3) ====="
$PY -u experiment/train.py --variant c3_sobel_mamba  --name detail_c3   --epochs 100 --batch 4 --device cuda 2>&1 | tee "$LOG/c3.log"

echo "===== TRAIN c2_sobel (C2) ====="
$PY -u experiment/train.py --variant c2_sobel        --name detail_c2   --epochs 100 --batch 8 --device cuda 2>&1 | tee "$LOG/c2.log"

echo "ALL_TRAIN_DONE"
