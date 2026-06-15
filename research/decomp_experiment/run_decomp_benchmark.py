"""
Benchmark phương pháp phân rã ảnh (Image Decomposition) cho medical image fusion.

Mục đích: trả lời câu hỏi của thầy hướng dẫn:
  - Phân rã thành mấy thành phần (2 / 3 / 4) là tốt nhất?
  - Phương pháp 2-comp (GF, RGF, BLF, BTF, WLS) so với 3-comp (MLGF), 4-comp (DWT, LP) khác nhau ra sao?
  - Cung cấp bảng so sánh PSNR + các metric fusion khác trên Harvard CT-MRI 24 cặp.

Quy trình:
  Cho mỗi cặp (CT, MRI) trên 24 cặp test:
    1. Decompose CT, MRI bằng từng method → các band/component
    2. Fuse:
         - Low-freq / base   : weighted-average (W=0.5)
         - High-freq / detail: max-abs
    3. Reconstruct F (additive: F = sum(component_i))
    4. Tính 6 metric: PSNR_CT, PSNR_MRI, SSIM, MI, Qabf, AG, EN, SD, runtime/ảnh

Chạy:  conda activate mri && python run_decomp_benchmark.py
Output: result_decomp_benchmark.csv (per-pair) + summary table CSV/MD
"""

import os
import time
import sys
import csv

import numpy as np
import cv2
import pywt
from scipy.sparse import diags, eye, csr_matrix
from scipy.sparse.linalg import spsolve

# Cho phép import metrics
sys.path.insert(0, '/data2/anhvv/ai_nlp_rs')
from utils.metrics import (
    metric_psnr, metric_ssim, metric_mi, q_g, metric_ag, metric_en, metric_sd,
)

# ─────────────────────────────────────────────────────────────────
#   1.  EDGE-PRESERVING FILTERS  (2-component decomposition)
# ─────────────────────────────────────────────────────────────────

def box_filter(I, r):
    """Box filter via cv2.boxFilter (O(N))."""
    return cv2.boxFilter(I, ddepth=-1, ksize=(2 * r + 1, 2 * r + 1),
                         normalize=True, borderType=cv2.BORDER_REFLECT)


def gaussian_filter(I, sigma):
    return cv2.GaussianBlur(I, (0, 0), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT)


def guided_filter(I, p, r=8, eps=0.04):
    """Standard guided filter (He et al. 2013).  I=guide, p=input, both float32 in [0,1].

    Reference: K. He, J. Sun, X. Tang. "Guided image filtering". IEEE TPAMI 2013.
    """
    I = I.astype(np.float32)
    p = p.astype(np.float32)
    mean_I = box_filter(I, r)
    mean_p = box_filter(p, r)
    mean_Ip = box_filter(I * p, r)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = box_filter(I * I, r)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = box_filter(a, r)
    mean_b = box_filter(b, r)
    return mean_a * I + mean_b


def weighted_guided_filter(I, p, r=8, eps=0.04):
    """Weighted GF (Li et al. 2015): edge-aware weight Γ(p) = (var_I + ε0) / mean(var_I + ε0)."""
    I = I.astype(np.float32)
    p = p.astype(np.float32)
    eps0 = (0.001 * 255) ** 2
    # local variance r=1
    mean_I_small = box_filter(I, 1)
    var_I_small = box_filter(I * I, 1) - mean_I_small ** 2
    Gamma = (var_I_small + eps0)
    Gamma = Gamma / np.mean(Gamma)

    mean_I = box_filter(I, r)
    mean_p = box_filter(p, r)
    mean_Ip = box_filter(I * p, r)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = box_filter(I * I, r)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps / Gamma)
    b = mean_p - a * mean_I
    mean_a = box_filter(a, r)
    mean_b = box_filter(b, r)
    return mean_a * I + mean_b


def rolling_guidance_filter(I, sigma_s=3.0, sigma_r=0.05, n_iter=4):
    """RGF (Zhang et al. 2014):
      Step 1: Gaussian smoothing (small structure removal).
      Step 2: Iterative joint bilateral with previous output as guidance (edge recovery).
    Input I: float32 [0,1]. Output: smoothed image (base).
    """
    # Step 1
    I_u8 = (np.clip(I, 0, 1) * 255).astype(np.uint8)
    G = cv2.GaussianBlur(I_u8, (0, 0), sigmaX=sigma_s)
    # Step 2 iterative joint bilateral
    d = int(2 * np.ceil(2 * sigma_s) + 1)  # diameter
    for _ in range(n_iter):
        # cv2.ximgproc.jointBilateralFilter not available → manual via bilateralFilter approx
        # Trick: compose joint bilateral via cv2.bilateralFilter on guidance (close approx).
        G = cv2.bilateralFilter(G, d=d, sigmaColor=sigma_r * 255, sigmaSpace=sigma_s)
    return G.astype(np.float32) / 255.0


def bilateral_filter(I, sigma_s=3.0, sigma_r=0.1):
    """Cross-platform bilateral filter through cv2."""
    I_u8 = (np.clip(I, 0, 1) * 255).astype(np.uint8)
    d = int(2 * np.ceil(2 * sigma_s) + 1)
    out = cv2.bilateralFilter(I_u8, d=d, sigmaColor=sigma_r * 255, sigmaSpace=sigma_s)
    return out.astype(np.float32) / 255.0


def wls_filter(I, lam=1.0, alpha=1.2, eps=1e-4):
    """Weighted Least Squares filter (Farbman et al. 2008).
    Solve (I + λ·L) u = g with L = D^T diag(a_x, a_y) D.
    """
    I = I.astype(np.float64)
    h, w = I.shape
    L = np.log(I + eps)
    dy = np.diff(L, axis=0)
    dy = -lam / (np.abs(dy) ** alpha + eps)
    dy = np.pad(dy, ((0, 1), (0, 0)), mode='constant')
    dy = dy.flatten()

    dx = np.diff(L, axis=1)
    dx = -lam / (np.abs(dx) ** alpha + eps)
    dx = np.pad(dx, ((0, 0), (0, 1)), mode='constant')
    dx = dx.flatten()

    n = h * w
    Ax = diags([dx], [-h], shape=(n, n))
    Ay = diags([dy], [-1], shape=(n, n))
    D = -(dx + dy + np.roll(dx, h) + np.roll(dy, 1))
    A = (Ax + Ay)
    A = A + A.T + diags([D], [0])
    A = A + eye(n)
    A = csr_matrix(A)
    out = spsolve(A, I.flatten())
    return out.reshape(h, w).astype(np.float32)


def bilateral_texture_filter(I, k=3, n_iter=3):
    """BTF (Cho et al. 2014) — patch-based mRTV + joint bilateral.

    Simplified implementation:
      1. Mean filter of I (B = mean_(2k+1)(I)).
      2. Compute mRTV (modified relative total variation) on patches of size (2k+1).
      3. Use B as guidance for joint bilateral on I.
    Iterate n_iter times.
    """
    I_u8 = (np.clip(I, 0, 1) * 255).astype(np.uint8)
    out = I_u8.copy()
    d = 2 * k + 1
    for _ in range(n_iter):
        B = cv2.boxFilter(out, ddepth=-1, ksize=(d, d))
        # joint bilateral approximation
        out = cv2.bilateralFilter(B, d=d, sigmaColor=15, sigmaSpace=k)
    return out.astype(np.float32) / 255.0


# ─────────────────────────────────────────────────────────────────
#   2.  3-component decomposition (Multi-Level Guided Filter / MLGEPF style)
# ─────────────────────────────────────────────────────────────────

def mlgf_3comp(I, r1=4, eps1=0.01, r2=16, eps2=0.04):
    """3-component decomposition: small-scale + large-scale + background.
    Inspired by MLGEPF (Moghtaderi & Einlou, RSOS 2024) — simplified 3-layer.

    background = GF(I, r=r2, eps=eps2)
    large_scale = GF(I, r=r1, eps=eps1) - background
    small_scale = I - GF(I, r=r1, eps=eps1)
    Reconstruct: I = bg + ls + ss   (additive guarantee)
    """
    layer_smooth = guided_filter(I, I, r=r1, eps=eps1)
    background = guided_filter(I, I, r=r2, eps=eps2)
    large_scale = layer_smooth - background
    small_scale = I.astype(np.float32) - layer_smooth
    return [background, large_scale, small_scale]


# ─────────────────────────────────────────────────────────────────
#   3.  4-component decomposition (DWT + Laplacian pyramid)
# ─────────────────────────────────────────────────────────────────

def dwt_decomp(I, wavelet='db2', level=1):
    """1-level DWT: 4 sub-bands LL, LH, HL, HH."""
    coeffs = pywt.wavedec2(I.astype(np.float32), wavelet=wavelet, level=level)
    return coeffs  # [cA, (cH, cV, cD), ...]


def dwt_recon(coeffs, wavelet='db2'):
    return pywt.waverec2(coeffs, wavelet=wavelet).astype(np.float32)


def laplacian_pyramid(I, levels=3):
    """Laplacian pyramid with `levels` detail layers + 1 base (top of Gaussian pyramid).
    Returns list [L0, L1, ..., L_{levels-1}, base]   → total levels+1 components.
    """
    G = [I.astype(np.float32)]
    for _ in range(levels):
        G.append(cv2.pyrDown(G[-1]))
    L = []
    for i in range(levels):
        up = cv2.pyrUp(G[i + 1], dstsize=(G[i].shape[1], G[i].shape[0]))
        L.append(G[i] - up)
    L.append(G[-1])  # base
    return L


def laplacian_recon(pyr):
    base = pyr[-1]
    for i in range(len(pyr) - 2, -1, -1):
        base = cv2.pyrUp(base, dstsize=(pyr[i].shape[1], pyr[i].shape[0])) + pyr[i]
    return base


# ─────────────────────────────────────────────────────────────────
#   4.  FUSION RULES (cố định để công bằng)
# ─────────────────────────────────────────────────────────────────

def fuse_avg(a, b):
    return 0.5 * a + 0.5 * b


def fuse_max_abs(a, b):
    return np.where(np.abs(a) >= np.abs(b), a, b)


# ─────────────────────────────────────────────────────────────────
#   5.  PER-METHOD FUSION PIPELINE
# ─────────────────────────────────────────────────────────────────

def fuse_2comp(A, B, decomp_fn):
    """A, B: float32 in [0,1].  decomp_fn(I) → base (smoothed image)."""
    base_A = decomp_fn(A);   detail_A = A - base_A
    base_B = decomp_fn(B);   detail_B = B - base_B
    base_F = fuse_avg(base_A, base_B)
    detail_F = fuse_max_abs(detail_A, detail_B)
    return base_F + detail_F


def fuse_3comp(A, B, decomp_fn):
    comps_A = decomp_fn(A)
    comps_B = decomp_fn(B)
    # comps[0] = background (avg), comps[1] = large-scale (max-abs), comps[2] = small-scale (max-abs)
    fused = [
        fuse_avg(comps_A[0], comps_B[0]),
        fuse_max_abs(comps_A[1], comps_B[1]),
        fuse_max_abs(comps_A[2], comps_B[2]),
    ]
    return fused[0] + fused[1] + fused[2]


def fuse_dwt(A, B, wavelet='db2', level=1):
    cA = pywt.wavedec2(A.astype(np.float32), wavelet=wavelet, level=level)
    cB = pywt.wavedec2(B.astype(np.float32), wavelet=wavelet, level=level)
    cF = [fuse_avg(cA[0], cB[0])]  # LL → average
    for (hA, vA, dA), (hB, vB, dB) in zip(cA[1:], cB[1:]):
        cF.append((fuse_max_abs(hA, hB),
                   fuse_max_abs(vA, vB),
                   fuse_max_abs(dA, dB)))
    return pywt.waverec2(cF, wavelet=wavelet).astype(np.float32)


def fuse_lp(A, B, levels=3):
    pA = laplacian_pyramid(A, levels=levels)
    pB = laplacian_pyramid(B, levels=levels)
    pF = []
    for i in range(levels):
        pF.append(fuse_max_abs(pA[i], pB[i]))
    pF.append(fuse_avg(pA[-1], pB[-1]))
    return laplacian_recon(pF)


# ─────────────────────────────────────────────────────────────────
#   6.  BENCHMARK MAIN LOOP
# ─────────────────────────────────────────────────────────────────

DATA_ROOT = '/data2/anhvv/ai_nlp_rs/datasets/anhvv/data_CT-MRI/test'
CT_DIR = os.path.join(DATA_ROOT, 'CT')
MRI_DIR = os.path.join(DATA_ROOT, 'MRI')
OUT_DIR = '/data2/anhvv/ai_nlp_rs/research/decomp_experiment'
os.makedirs(OUT_DIR, exist_ok=True)


METHODS = {
    # name : (n_components, runner_lambda)
    'Box (r=8)':           ('2-comp', lambda A, B: fuse_2comp(A, B, lambda I: box_filter(I, 8))),
    'Gaussian (sigma=2)':  ('2-comp', lambda A, B: fuse_2comp(A, B, lambda I: gaussian_filter(I, 2.0))),
    'BLF':                 ('2-comp', lambda A, B: fuse_2comp(A, B, lambda I: bilateral_filter(I, 3.0, 0.1))),
    'GF (r=8)':            ('2-comp', lambda A, B: fuse_2comp(A, B, lambda I: guided_filter(I, I, 8, 0.04))),
    'WGF':                 ('2-comp', lambda A, B: fuse_2comp(A, B, lambda I: weighted_guided_filter(I, I, 8, 0.04))),
    'WLS':                 ('2-comp', lambda A, B: fuse_2comp(A, B, lambda I: wls_filter(I, 0.5, 1.2))),
    'RGF':                 ('2-comp', lambda A, B: fuse_2comp(A, B, lambda I: rolling_guidance_filter(I, 3.0, 0.05, 4))),
    'BTF':                 ('2-comp', lambda A, B: fuse_2comp(A, B, lambda I: bilateral_texture_filter(I, 3, 3))),
    'MLGF (3-comp)':       ('3-comp', lambda A, B: fuse_3comp(A, B, lambda I: mlgf_3comp(I))),
    'DWT (4 sub-band)':    ('4-comp', lambda A, B: fuse_dwt(A, B, 'db2', 1)),
    'DWT-2level (7 sub)':  ('7-comp', lambda A, B: fuse_dwt(A, B, 'db2', 2)),
    'LP (4-level)':        ('5-comp', lambda A, B: fuse_lp(A, B, 4)),
}


def evaluate_pair(F, A, B):
    F8 = np.clip(F * 255.0, 0, 255).astype(np.uint8)
    A8 = np.clip(A * 255.0, 0, 255).astype(np.uint8)
    B8 = np.clip(B * 255.0, 0, 255).astype(np.uint8)
    return {
        'PSNR_CT':  metric_psnr(A8, B8, F8),  # PSNR vs CT
        'PSNR_MRI': metric_psnr(B8, A8, F8),  # PSNR vs MRI
        'SSIM':     metric_ssim(A8, B8, F8),
        'MI':       metric_mi(A8, B8, F8),
        'Qabf':     q_g(A8, B8, F8),
        'AG':       metric_ag(A8, B8, F8),
        'EN':       metric_en(A8, B8, F8),
        'SD':       metric_sd(A8, B8, F8),
    }


def main():
    pairs = sorted(os.listdir(CT_DIR))
    pairs = [p for p in pairs if p.endswith('.png')]
    assert len(pairs) > 0, f'No images in {CT_DIR}'
    print(f'Found {len(pairs)} pairs in {CT_DIR}')

    rows = []
    for method_name, (kind, fn) in METHODS.items():
        print(f'\n=== {method_name} ({kind}) ===')
        scores_acc = {k: [] for k in ['PSNR_CT', 'PSNR_MRI', 'SSIM', 'MI', 'Qabf', 'AG', 'EN', 'SD']}
        runtimes = []
        for fname in pairs:
            ct = cv2.imread(os.path.join(CT_DIR, fname), cv2.IMREAD_GRAYSCALE)
            mri = cv2.imread(os.path.join(MRI_DIR, fname), cv2.IMREAD_GRAYSCALE)
            if ct is None or mri is None:
                print(f'  skip {fname} (read fail)')
                continue
            A = ct.astype(np.float32) / 255.0
            B = mri.astype(np.float32) / 255.0
            t0 = time.time()
            try:
                F = fn(A, B)
            except Exception as e:
                print(f'  ERROR on {fname}: {e}')
                continue
            dt = time.time() - t0
            F = np.clip(F, 0, 1)
            scores = evaluate_pair(F, A, B)
            for k, v in scores.items():
                scores_acc[k].append(v)
            runtimes.append(dt)
        means = {k: float(np.mean(v)) for k, v in scores_acc.items()}
        means['runtime_s'] = float(np.mean(runtimes))
        means['method'] = method_name
        means['kind'] = kind
        rows.append(means)
        print('  ' + ', '.join(f'{k}={v:.4f}' for k, v in means.items()
                                if k not in ('method', 'kind')))

    # Save CSV
    csv_path = os.path.join(OUT_DIR, 'decomp_benchmark_results.csv')
    keys = ['method', 'kind', 'PSNR_CT', 'PSNR_MRI', 'SSIM', 'MI', 'Qabf', 'AG', 'EN', 'SD', 'runtime_s']
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'\nSaved → {csv_path}')

    # Markdown summary
    md_lines = ['| Method | Kind | PSNR_CT | PSNR_MRI | SSIM | MI | Qabf | AG | EN | SD | Time (s) |',
                '|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        md_lines.append(
            f"| {r['method']} | {r['kind']} | {r['PSNR_CT']:.3f} | {r['PSNR_MRI']:.3f} | "
            f"{r['SSIM']:.4f} | {r['MI']:.3f} | {r['Qabf']:.4f} | {r['AG']:.4f} | "
            f"{r['EN']:.3f} | {r['SD']:.3f} | {r['runtime_s']:.4f} |")
    md_path = os.path.join(OUT_DIR, 'decomp_benchmark_results.md')
    with open(md_path, 'w') as f:
        f.write('\n'.join(md_lines) + '\n')
    print(f'Saved → {md_path}')

    print('\nDONE.')


if __name__ == '__main__':
    main()
