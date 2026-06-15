"""
FusionDataset — loads (A, B) image pairs for training/testing.

Handles:
  - CT-MRI  : A=CT (gray), B=MRI (gray)
  - PET-MRI : A=PET (RGB pseudocolor → luminance), B=MRI (gray)
  - SPECT-MRI: A=SPECT (RGB pseudocolor → luminance), B=MRI (gray)

Output: dict with keys "A", "B" — float32 tensors (1, H, W) in [0, 1].
"""

import os
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset

from experiment.config import DATASETS, TRAIN, MLGF
from experiment.decomp.mlgf import MLGFDecomposer

# Shared MLGF decomposer — the detail net is trained on the SAME small-scale (SS)
# component the pipeline produces at inference, so train/inference domains match.
_DECOMP = MLGFDecomposer(r_large=MLGF["r_large"], r_medium=MLGF["r_medium"], eps=MLGF["eps"])


def _load_gray(path: str, size: int = None) -> np.ndarray:
    """Load image as float32 grayscale in [0, 1]."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img.astype(np.float32) / 255.0


def _random_crop(a, b, patch):
    H, W = a.shape
    if H <= patch or W <= patch:
        a = cv2.resize(a, (patch + 4, patch + 4))
        b = cv2.resize(b, (patch + 4, patch + 4))
        H, W = a.shape
    top  = random.randint(0, H - patch)
    left = random.randint(0, W - patch)
    return a[top:top+patch, left:left+patch], b[top:top+patch, left:left+patch]


def _augment(a, b):
    """Random flip."""
    if random.random() < 0.5:
        a, b = np.fliplr(a).copy(), np.fliplr(b).copy()
    if random.random() < 0.5:
        a, b = np.flipud(a).copy(), np.flipud(b).copy()
    return a, b


class ModalityPairDataset(Dataset):
    """Dataset for one modality pair (e.g., CT-MRI)."""

    def __init__(
        self,
        dir_A: str,
        dir_B: str,
        patch_size: int = 128,
        augment: bool = True,
        exts: tuple = (".png", ".jpg", ".bmp"),
    ):
        self.dir_A  = dir_A
        self.dir_B  = dir_B
        self.patch  = patch_size
        self.augment = augment

        names_A = sorted(f for f in os.listdir(dir_A) if os.path.splitext(f)[1].lower() in exts)
        names_B = sorted(f for f in os.listdir(dir_B) if os.path.splitext(f)[1].lower() in exts)

        # Match by filename stem
        stems_A = {os.path.splitext(n)[0]: n for n in names_A}
        stems_B = {os.path.splitext(n)[0]: n for n in names_B}
        common  = sorted(stems_A.keys() & stems_B.keys())

        self.pairs = [(os.path.join(dir_A, stems_A[s]),
                       os.path.join(dir_B, stems_B[s])) for s in common]

        if not self.pairs:
            raise RuntimeError(f"No matching pairs in {dir_A} and {dir_B}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        path_A, path_B = self.pairs[idx]
        a = _load_gray(path_A)
        b = _load_gray(path_B)

        # MLGF small-scale component, computed on the FULL image (matches the
        # inference pipeline exactly) then cropped together with a/b.
        (_, _, ssa), (_, _, ssb) = _DECOMP.decompose_pair(a, b)
        ssa = ssa.astype(np.float32)
        ssb = ssb.astype(np.float32)

        if self.patch:
            H, W = a.shape
            if H <= self.patch or W <= self.patch:
                sz = self.patch + 4
                a, b = cv2.resize(a, (sz, sz)), cv2.resize(b, (sz, sz))
                ssa, ssb = cv2.resize(ssa, (sz, sz)), cv2.resize(ssb, (sz, sz))
                H, W = sz, sz
            top  = random.randint(0, H - self.patch)
            left = random.randint(0, W - self.patch)
            sl = (slice(top, top + self.patch), slice(left, left + self.patch))
            a, b, ssa, ssb = a[sl], b[sl], ssa[sl], ssb[sl]

        if self.augment:
            if random.random() < 0.5:
                a, b, ssa, ssb = (np.fliplr(x).copy() for x in (a, b, ssa, ssb))
            if random.random() < 0.5:
                a, b, ssa, ssb = (np.flipud(x).copy() for x in (a, b, ssa, ssb))

        return {
            "A":    torch.from_numpy(a).unsqueeze(0),
            "B":    torch.from_numpy(b).unsqueeze(0),
            "SS_A": torch.from_numpy(ssa).unsqueeze(0),
            "SS_B": torch.from_numpy(ssb).unsqueeze(0),
            "path_A": path_A, "path_B": path_B,
        }


def build_train_loader(cfg: dict = None) -> DataLoader:
    """Build combined DataLoader for all training modalities."""
    c = cfg or TRAIN
    dsets = []
    for name in c["datasets"]:
        paths = DATASETS[name]["train"]
        dsets.append(ModalityPairDataset(
            paths["A"], paths["B"],
            patch_size=c["patch_size"],
            augment=True,
        ))
    combined = ConcatDataset(dsets)
    return DataLoader(
        combined,
        batch_size=c["batch_size"],
        shuffle=True,
        num_workers=c["num_workers"],
        pin_memory=True,
        drop_last=True,
    )


def build_test_loader(modality: str = "CT-MRI") -> DataLoader:
    """Build test DataLoader (no crop, no augment)."""
    paths = DATASETS[modality]["test"]
    dset = ModalityPairDataset(paths["A"], paths["B"], patch_size=None, augment=False)
    return DataLoader(dset, batch_size=1, shuffle=False, num_workers=2)
