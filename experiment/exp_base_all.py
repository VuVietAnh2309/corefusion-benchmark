"""
EXPERIMENT (Huong B) — validate contrast-preserving BG rules on ALL 3 datasets.
LS=max-abs, SS=Mamba net FIXED; vary only BG. Grayscale (matches pipeline output
+ eval_std). Skips rime in-harness (real rime numbers already in rq4_metrics.json).

Run: CUDA_VISIBLE_DEVICES=0 /data/anhvv/envs/mri5090/bin/python experiment/exp_base_all.py
"""
import os, sys, json
import numpy as np
import cv2
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)

import metric_std as M
from experiment.config import MLGF as MLGF_CFG, DATASETS
from experiment.decomp.mlgf import MLGFDecomposer, to_uint8
from experiment.detail.network import build_net
from experiment.eval_std import _viff, _cc

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
decomp = MLGFDecomposer(r_large=MLGF_CFG["r_large"], r_medium=MLGF_CFG["r_medium"], eps=MLGF_CFG["eps"])
net = build_net(); net.to(DEV).eval()
state = torch.load(os.path.join(ROOT, "experiment/checkpoints/detail_full_best.pth"), map_location=DEV)
net.load_state_dict(state.get("model", state))


def gray_float(p):
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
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
    mean = cv2.boxFilter(img, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    mean2 = cv2.boxFilter(img * img, -1, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)
    return np.clip(mean2 - mean * mean, 0, None)


def _sal_blend(BG_A, BG_B, A, B, tau):
    sa = local_var(A) ** tau; sb = local_var(B) ** tau
    w = sa / (sa + sb + 1e-9)
    return w * BG_A + (1.0 - w) * BG_B


RULES = {
    "mean":     lambda gA, gB, A, B: 0.5 * (gA + gB),
    "sal_t2":   lambda gA, gB, A, B: _sal_blend(gA, gB, A, B, 2.0),
    "sal_t4":   lambda gA, gB, A, B: _sal_blend(gA, gB, A, B, 4.0),
    "sal_hard": lambda gA, gB, A, B: (local_var(A) >= local_var(B)).astype(np.float64) * gA
                                     + (local_var(A) < local_var(B)).astype(np.float64) * gB,
    "max":      lambda gA, gB, A, B: np.maximum(gA, gB),
}
METRICS = ["EN", "SD", "SF", "AG", "MI", "VIF", "Qabf", "SSIM", "CC"]


def measure(A8, B8, F8):
    a, b, f = A8.astype(np.float64), B8.astype(np.float64), F8.astype(np.float64)
    return {"EN": M.entropy(f), "SD": M.variance(f), "SF": M.spatial_frequency(f),
            "AG": M.average_gradient(f), "MI": M.mutual_information(a, b, f),
            "VIF": _viff(a, f) + _viff(b, f), "Qabf": M.qg_petrovic(a, b, f),
            "SSIM": M.ssim(a, b, f), "CC": _cc(a, b, f)}


def main():
    allres = {}
    for ds in ["CT-MRI", "PET-MRI", "SPECT-MRI"]:
        A_DIR = DATASETS[ds]["test"]["A"]; B_DIR = DATASETS[ds]["test"]["B"]
        files = sorted(f for f in os.listdir(A_DIR) if f.lower().endswith((".png", ".jpg", ".bmp")))
        files = [f for f in files if os.path.isfile(os.path.join(B_DIR, f))]
        acc = {r: {m: [] for m in METRICS} for r in RULES}
        for i, fn in enumerate(files):
            A = gray_float(os.path.join(A_DIR, fn)); B = gray_float(os.path.join(B_DIR, fn))
            if A is None or B is None or A.shape != B.shape:
                continue
            (BG_A, LS_A, SS_A), (BG_B, LS_B, SS_B) = decomp.decompose_pair(A, B)
            LS_F = maxabs(LS_A, LS_B); SS_F = ss_net(SS_A, SS_B)
            A8 = to_uint8(A); B8 = to_uint8(B)
            for r, fbg in RULES.items():
                F8 = to_uint8(fbg(BG_A, BG_B, A, B) + LS_F + SS_F)
                for k, v in measure(A8, B8, F8).items():
                    acc[r][k].append(float(v))
        allres[ds] = {r: {m: float(np.mean(acc[r][m])) for m in METRICS} for r in RULES}
        print(f"[{ds}] done ({len(files)} pairs)", flush=True)
    json.dump(allres, open(os.path.join(ROOT, "experiment/results/exp_base_all.json"), "w"), indent=2)
    print("EXP_BASE_ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
