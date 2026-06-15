#!/usr/bin/env bash
# Run all ProposedFusion inference jobs on GPU 1 (env mri5090) after training.
# RIME/COA base fusion is CPU-bound (~38-80s/img); the detail-net forward is a
# tiny GPU op. We run the 4 full-model jobs concurrently (32 cores available),
# then the 2 CT-MRI ablation jobs. Clears stale partial results first so eval
# never mixes old/new images.
set -uo pipefail
PY=/data/anhvv/envs/mri5090/bin/python
cd /data/anhvv/ai_nlp_rs
export CUDA_VISIBLE_DEVICES=0   # card 0 is free; card 1 busy with another job
LOG=experiment/logs/infer_5090; mkdir -p "$LOG"
FULL=experiment/checkpoints/detail_full_best.pth
C2=experiment/checkpoints/detail_c2_best.pth
C3=experiment/checkpoints/detail_c3_best.pth

# Clear stale / partial result dirs (keep nothing old)
rm -f experiment/results/CT-MRI/Proposed_RIME/*.png \
      experiment/results/CT-MRI/Proposed_COA/*.png \
      experiment/results/PET-MRI/Proposed_RIME/*.png \
      experiment/results/SPECT-MRI/Proposed_RIME/*.png \
      experiment/results/CT-MRI/Proposed_C2_sobel/*.png \
      experiment/results/CT-MRI/Proposed_C3_sobel_mamba/*.png 2>/dev/null || true

run () {  # $1 = infer.py args, $2 = log/label
  echo "[start] $2"
  if $PY -u experiment/infer.py $1 > "$LOG/$2.log" 2>&1; then
    echo "[done]  $2 ($(ls experiment/results/*/Proposed_*/ 2>/dev/null | wc -l) imgs total)"
  else
    echo "[FAIL]  $2 — see $LOG/$2.log"
  fi
}

echo "===== full-model jobs (RIME x3 + COA), concurrent ====="
run "--algo rime --dataset CT-MRI    --variant full --ckpt $FULL" rime_ct    &
run "--algo rime --dataset PET-MRI   --variant full --ckpt $FULL" rime_pet   &
run "--algo rime --dataset SPECT-MRI --variant full --ckpt $FULL" rime_spect &
run "--algo coa  --dataset CT-MRI    --variant full --ckpt $FULL" coa_ct     &
wait

echo "===== RQ3 ablations (CT-MRI, RIME base): C2, C3 ====="
run "--algo rime --dataset CT-MRI --variant c2_sobel       --ckpt $C2 --tag C2_sobel"       c2_ct &
run "--algo rime --dataset CT-MRI --variant c3_sobel_mamba --ckpt $C3 --tag C3_sobel_mamba" c3_ct &
wait

echo "INFER_ALL_DONE"
