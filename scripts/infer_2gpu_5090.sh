#!/usr/bin/env bash
# Regenerate all ProposedFusion results across BOTH 5090s, but only ONE job per
# GPU at a time (max 1 CUDA context/card -> gentle on the cards). Two sequential
# streams run in parallel: GPU0 and GPU1. RIME/COA are CPU-bound; the detail-net
# forward is a tiny GPU op.
set -uo pipefail
PY=/data/anhvv/envs/mri5090/bin/python
cd /data/anhvv/ai_nlp_rs
LOG=experiment/logs/infer_5090; mkdir -p "$LOG"
FULL=experiment/checkpoints/detail_full_best.pth
C2=experiment/checkpoints/detail_c2_best.pth
C3=experiment/checkpoints/detail_c3_best.pth

# Clear stale (pre-fix) results
rm -f experiment/results/CT-MRI/Proposed_RIME/*.png \
      experiment/results/CT-MRI/Proposed_COA/*.png \
      experiment/results/PET-MRI/Proposed_RIME/*.png \
      experiment/results/SPECT-MRI/Proposed_RIME/*.png \
      experiment/results/CT-MRI/Proposed_C2_sobel/*.png \
      experiment/results/CT-MRI/Proposed_C3_sobel_mamba/*.png \
      experiment/results/CT-MRI/Proposed_RIME_nodl/*.png 2>/dev/null || true

# ── GPU 0 stream ──────────────────────────────────────────────────────────────
( export CUDA_VISIBLE_DEVICES=0
  echo "[GPU0 start] rime_ct";    $PY -u experiment/infer.py --algo rime --dataset CT-MRI    --variant full --ckpt $FULL                 > "$LOG/rime_ct.log" 2>&1 && echo "[GPU0 done] rime_ct"
  echo "[GPU0 start] rime_spect"; $PY -u experiment/infer.py --algo rime --dataset SPECT-MRI --variant full --ckpt $FULL                 > "$LOG/rime_spect.log" 2>&1 && echo "[GPU0 done] rime_spect"
  echo "[GPU0 start] c2_ct";      $PY -u experiment/infer.py --algo rime --dataset CT-MRI --variant c2_sobel --ckpt $C2 --tag C2_sobel    > "$LOG/c2_ct.log" 2>&1 && echo "[GPU0 done] c2_ct"
  echo "[GPU0 start] c1_ct";      $PY -u experiment/infer.py --algo rime --dataset CT-MRI --no-dl --tag RIME_nodl                         > "$LOG/c1_ct.log" 2>&1 && echo "[GPU0 done] c1_ct"
  echo "GPU0_INFER_DONE"
) > "$LOG/stream0.log" 2>&1 &
P0=$!

# ── GPU 1 stream ──────────────────────────────────────────────────────────────
( export CUDA_VISIBLE_DEVICES=1
  echo "[GPU1 start] rime_pet";  $PY -u experiment/infer.py --algo rime --dataset PET-MRI --variant full --ckpt $FULL                    > "$LOG/rime_pet.log" 2>&1 && echo "[GPU1 done] rime_pet"
  echo "[GPU1 start] coa_ct";    $PY -u experiment/infer.py --algo coa  --dataset CT-MRI  --variant full --ckpt $FULL                    > "$LOG/coa_ct.log" 2>&1 && echo "[GPU1 done] coa_ct"
  echo "[GPU1 start] c3_ct";     $PY -u experiment/infer.py --algo rime --dataset CT-MRI --variant c3_sobel_mamba --ckpt $C3 --tag C3_sobel_mamba > "$LOG/c3_ct.log" 2>&1 && echo "[GPU1 done] c3_ct"
  echo "GPU1_INFER_DONE"
) > "$LOG/stream1.log" 2>&1 &
P1=$!

wait $P0 $P1
echo "INFER_2GPU_DONE"
