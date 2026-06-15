"""
EXPERIMENT (Hướng B): attribution of weak metrics to the BASE (BG) fusion rule.

Keep LS = max-abs and SS = CNN-Mamba net FIXED; vary ONLY the BG fusion rule
across a spectrum from soft-blend (current) -> contrast/saliency-preserving.
Measure the standard 8 metrics (+CC) on CT-MRI (24 pairs) with metric_std so the
numbers are directly comparable to the result tables.

Goal: confirm that SD/EN/MI/VIF rise (and Qabf stays) when the BASE stops
averaging — i.e. the weakness lives in the BASE, not the Mamba.

Run:  CUDA_VISIBLE_DEVICES=0 /data/anhvv/envs/mri5090/bin/python experiment/exp_base.py
"""
import os, sys
import numpy as np
import cv2
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)

import metric_std as M
from experiment.config import MLGF as MLGF_CFG, MH, DATASETS
from experiment.decomp.mlgf import MLGFDecomposer, to_uint8
from experiment.detail.network import build_net
from experiment.base.rime import fuse_with_rime
from experiment.eval_std import _viff, _cc

DS = "CT-MRI"
A_DIR = DATASETS[DS]["test"]["A"]
B_DIR = DATASETS[DS]["test"]["B"]
CKPT = os.path.join(ROOT, "experiment/checkpoints/detail_full_best.pth")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

decomp = MLGFDecomposer(r_large=MLGF_CFG["r_large"], r_medium=MLGF_CFG["r_medium"], eps=MLGF_CFG["eps"])

net = build_net()
net.to(DEV).eval()
state = torch.load(CKPT, map_location=DEV)
net.load_state_dict(state.get("model", state))


def gray_float(p):
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.astype(np.float64) / 255.0


@torch.no_grad()
def ss_net(SS_A, SS_B):
    def tt(a):
        t = np.clip(a.astype(np.float32) * 0.5 + 0.5, 0.0, 1.0)
        return torch.from_numpy(t).unsqueeze(0).unsqueeze(0).to(DEV)
    out = net(tt(SS_A), tt(SS_B)).squeeze().cpu().numpy().astype(np.float64)
    return (out - 0.5) * 2.0


def maxabs(a, b):
    return np.where(np.abs(a) >= np.abs(b), a, b)


def local_var(img, r=8):
    """Local variance (windowed) of a source image = saliency / activity map."""
    mean = cv2.boxFilter(img, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    mean2 = cv2.boxFilter(img * img, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    return np.clip(mean2 - mean * mean, 0, None)


# ── BG fusion rules ───────────────────────────────────────────────────────────
def bg_mean(BG_A, BG_B, A, B):
    return 0.5 * (BG_A + BG_B)


def bg_rime(BG_A, BG_B, A, B):
    fk = dict(w_en=MH["w_en"], w_ssim=MH["w_ssim"], w_mi=MH["w_mi"], w_qabf=MH["w_qabf"])
    return fuse_with_rime(BG_A, BG_B, n_pop=MH["population"], max_iter=MH["max_iter"],
                          block_size=MH["block_size"], smooth_sigma=MH["smooth_sigma"],
                          fitness_kwargs=fk)


def _sal_blend(BG_A, BG_B, A, B, tau):
    sa = local_var(A) ** tau
    sb = local_var(B) ** tau
    w = sa / (sa + sb + 1e-9)
    return w * BG_A + (1.0 - w) * BG_B


def bg_sal1(BG_A, BG_B, A, B):  return _sal_blend(BG_A, BG_B, A, B, 1.0)
def bg_sal2(BG_A, BG_B, A, B):  return _sal_blend(BG_A, BG_B, A, B, 2.0)
def bg_sal4(BG_A, BG_B, A, B):  return _sal_blend(BG_A, BG_B, A, B, 4.0)


def bg_salhard(BG_A, BG_B, A, B):
    w = (local_var(A) >= local_var(B)).astype(np.float64)
    return w * BG_A + (1.0 - w) * BG_B


def bg_max(BG_A, BG_B, A, B):
    return np.maximum(BG_A, BG_B)


def bg_maxdev(BG_A, BG_B, A, B):
    """Pick the base pixel with larger deviation from the global mean (preserves
    contrast in BOTH bright and dark directions, no bright-bias)."""
    mA, mB = BG_A.mean(), BG_B.mean()
    return np.where(np.abs(BG_A - mA) >= np.abs(BG_B - mB), BG_A, BG_B)


RULES = [
    ("mean (blend)", bg_mean),
    ("rime (current)", bg_rime),
    ("sal_t1", bg_sal1),
    ("sal_t2", bg_sal2),
    ("sal_t4", bg_sal4),
    ("sal_hard", bg_salhard),
    ("max", bg_max),
    ("maxdev", bg_maxdev),
]

METRICS = ["EN", "SD", "SF", "AG", "MI", "VIF", "Qabf", "SSIM", "CC"]


def measure(A8, B8, F8):
    a, b, f = A8.astype(np.float64), B8.astype(np.float64), F8.astype(np.float64)
    return {
        "EN": M.entropy(f), "SD": M.variance(f), "SF": M.spatial_frequency(f),
        "AG": M.average_gradient(f), "MI": M.mutual_information(a, b, f),
        "VIF": _viff(a, f) + _viff(b, f), "Qabf": M.qg_petrovic(a, b, f),
        "SSIM": M.ssim(a, b, f), "CC": _cc(a, b, f),
    }


def main():
    files = sorted(f for f in os.listdir(A_DIR) if f.lower().endswith((".png", ".jpg", ".bmp")))
    files = [f for f in files if os.path.isfile(os.path.join(B_DIR, f))]
    print(f"{DS}: {len(files)} pairs\n", flush=True)

    acc = {name: {m: [] for m in METRICS} for name, _ in RULES}
    for i, fn in enumerate(files):
        A = gray_float(os.path.join(A_DIR, fn))
        B = gray_float(os.path.join(B_DIR, fn))
        (BG_A, LS_A, SS_A), (BG_B, LS_B, SS_B) = decomp.decompose_pair(A, B)
        LS_F = maxabs(LS_A, LS_B)
        SS_F = ss_net(SS_A, SS_B)
        A8 = to_uint8(A); B8 = to_uint8(B)
        for name, fn_bg in RULES:
            BG_F = fn_bg(BG_A, BG_B, A, B)
            F8 = to_uint8(BG_F + LS_F + SS_F)
            for k, v in measure(A8, B8, F8).items():
                acc[name][k].append(float(v))
        print(f"  [{i+1}/{len(files)}] {fn} done", flush=True)

    hdr = "BG rule".ljust(16) + "".join(m.rjust(8) for m in METRICS)
    print("\n" + hdr)
    print("-" * len(hdr))
    rows = {}
    for name, _ in RULES:
        means = {m: float(np.mean(acc[name][m])) for m in METRICS}
        rows[name] = means
        line = name.ljust(16) + "".join(f"{means[m]:8.3f}" for m in METRICS)
        print(line)
    print("\nEXP_BASE_DONE", flush=True)

    import json
    json.dump(rows, open(os.path.join(ROOT, "experiment/results/exp_base.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
