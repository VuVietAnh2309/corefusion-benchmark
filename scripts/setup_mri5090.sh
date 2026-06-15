#!/usr/bin/env bash
# Build a Blackwell-capable (RTX 5090, sm_120) conda env for the fusion pipeline.
# Env sống ở /data; Python 3.11 + torch cu128 + deps cho pipeline.
set -e
CONDA=/home/anhvv/miniconda3/bin/conda
ENV_PREFIX=/data/anhvv/envs/mri5090

echo "[1/3] Creating env at $ENV_PREFIX (python 3.11) ..."
$CONDA create -p "$ENV_PREFIX" python=3.11 -y

echo "[2/3] Installing torch (cu128, Blackwell) ..."
$CONDA run -p "$ENV_PREFIX" pip install --no-input \
    torch --index-url https://download.pytorch.org/whl/cu128

echo "[3/3] Installing pipeline deps ..."
$CONDA run -p "$ENV_PREFIX" pip install --no-input \
    numpy opencv-python-headless scikit-image scipy einops tensorboard

echo "DONE_SETUP_MRI5090"
