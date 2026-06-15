#!/usr/bin/env bash
# Sequential inference (1 job at a time) on GPU 0 — gentlest on the card
# (max 1 CUDA context). RIME/COA base fusion is CPU-bound; detail-net forward
# is a tiny GPU op. Each job re-processes all 24 pairs of its dataset.
set -uo pipefail
PY=/data/anhvv/envs/mri5090/bin/python
cd /data/anhvv/ai_nlp_rs
export CUDA_VISIBLE_DEVICES=0
LOG=experiment/logs/infer_5090; mkdir -p "$LOG"
FULL=experiment/checkpoints/detail_full_best.pth
C2=experiment/checkpoints/detail_c2_best.pth
C3=experiment/checkpoints/detail_c3_best.pth

# Clear stale (pre-fix) results so eval never mixes old/new images
rm -f experiment/results/CT-MRI/Proposed_RIME/*.png \
      experiment/results/CT-MRI/Proposed_COA/*.png \
      experiment/results/PET-MRI/Proposed_RIME/*.png \
      experiment/results/SPECT-MRI/Proposed_RIME/*.png \
      experiment/results/CT-MRI/Proposed_C2_sobel/*.png \
      experiment/results/CT-MRI/Proposed_C3_sobel_mamba/*.png \
      experiment/results/CT-MRI/Proposed_RIME_nodl/*.png 2>/dev/null || true

run () {  # $1 = infer.py args, $2 = label
  echo "[start $(date +%H:%M)] $2"
  if $PY -u experiment/infer.py $1 > "$LOG/$2.log" 2>&1; then
    echo "[done  $(date +%H:%M)] $2  ($(ls experiment/results/*/Proposed_*/ 2>/dev/null | wc -l) imgs total)"
  else
    echo "[FAIL  $(date +%H:%M)] $2 — see $LOG/$2.log"
  fi
}

run "--algo rime --dataset CT-MRI    --variant full --ckpt $FULL" rime_ct
run "--algo rime --dataset PET-MRI   --variant full --ckpt $FULL" rime_pet
run "--algo rime --dataset SPECT-MRI --variant full --ckpt $FULL" rime_spect
run "--algo coa  --dataset CT-MRI    --variant full --ckpt $FULL" coa_ct
run "--algo rime --dataset CT-MRI --variant c2_sobel       --ckpt $C2 --tag C2_sobel"       c2_ct
run "--algo rime --dataset CT-MRI --variant c3_sobel_mamba --ckpt $C3 --tag C3_sobel_mamba" c3_ct
run "--algo rime --dataset CT-MRI --no-dl --tag RIME_nodl"                                  c1_ct
echo "INFER_SEQ_DONE"
