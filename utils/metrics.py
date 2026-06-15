"""
Image Fusion Metrics — Consolidated Implementation
====================================================
15 official metrics chốt với thầy hướng dẫn (2026-03-31).
Aligned 1:1 with reference: https://github.com/house3173/Image_Fusion_Metrics

Metrics (all higher-is-better, group):
  Info Theory   : EN, MI, FMI
  Fidelity      : CC, SCD, VIF, VIFF
  Edge/Freq     : Qabf, SF, AG
  Struct Sim    : SSIM, MSSIM
  Statistics    : SD, MLI
  Ref Quality   : PSNR

Usage:
  from utils.metrics import evaluate_all, OFFICIAL_METRICS
  evaluate_all(source1_dir, source2_dir, fused_dir, OFFICIAL_METRICS, color_space='gray')

Or directly:
  from utils.metrics import metric_mi, metric_ssim, ...
  score = metric_mi(A, B, F)
"""

import os
import math
import argparse
import warnings

import cv2
import numpy as np
from scipy.signal import convolve2d

warnings.filterwarnings('ignore')


# ════════════════════════════════════════════════════════════════
#  Helper functions (shared between metrics)
# ════════════════════════════════════════════════════════════════

def _preprocess_uint8(img):
    """MATLAB-style preprocess: round, clip to [0,255], cast uint8."""
    img = np.round(img)
    img = np.clip(img, 0, 255)
    return img.astype(np.uint8)


def _gaussian_kernel(size=11, sigma=1.5):
    """2-D Gaussian kernel matching MATLAB's fspecial('gaussian', size, sigma)."""
    ax = np.arange(-(size // 2), size // 2 + 1)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    return kernel / np.sum(kernel)


def _luminance(img):
    """Return luminance channel (grayscale or L* from RGB)."""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 3 and img.shape[2] == 3:
        from skimage import color
        img_u8 = np.clip(img, 0, 255).astype(np.uint8)
        lab = color.rgb2lab(img_u8)
        return lab[:, :, 0]
    return img.squeeze()


# ════════════════════════════════════════════════════════════════
#  1. Information Theory: EN, MI, FMI
# ════════════════════════════════════════════════════════════════

def _entropy(img, gray_level=256):
    """Shannon entropy using log2 on preprocessed uint8 image."""
    img = _preprocess_uint8(img).astype(np.int32)
    hist = np.bincount(img.ravel(), minlength=gray_level).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def _joint_entropy(img1, img2, gray_level=256):
    """Joint entropy H(A, B) using log2 on preprocessed uint8 images."""
    a = _preprocess_uint8(img1).astype(np.int32)
    b = _preprocess_uint8(img2).astype(np.int32)
    joint = np.zeros((gray_level, gray_level), dtype=np.float64)
    np.add.at(joint, (a.ravel(), b.ravel()), 1)
    p = joint / joint.sum()
    p = p[p > 0]
    return -np.sum(p * np.log2(p))


def metric_en(A, B, F):
    """EN: Entropy of the fused image (log2, gray_level=256)."""
    return float(_entropy(F))


def metric_mi(A, B, F):
    """MI: Mutual Information.

    MI = [H(A) + H(F) - H(A,F)] + [H(B) + H(F) - H(B,F)]  (log2, gray_level=256).
    """
    HA = _entropy(A)
    HB = _entropy(B)
    HF = _entropy(F)
    HFA = _joint_entropy(F, A)
    HFB = _joint_entropy(F, B)
    return float((HA + HF - HFA) + (HB + HF - HFB))


def metric_fmi(A, B, F):
    """FMI: Feature Mutual Information (gradient-based).

    Custom gradient-based implementation (repo reference does not expose FMI).
    """
    def _grad(img):
        img = img.astype(np.float64)
        gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
        return np.sqrt(gx ** 2 + gy ** 2)

    def _nmi(a, b, bins=256):
        a_f, b_f = a.ravel(), b.ravel()
        a_min, a_max = a_f.min(), a_f.max()
        b_min, b_max = b_f.min(), b_f.max()
        if a_max - a_min < 1e-10:
            a_q = np.zeros_like(a_f, dtype=np.int32)
        else:
            a_q = ((a_f - a_min) / (a_max - a_min) * (bins - 1)).astype(np.int32)
        if b_max - b_min < 1e-10:
            b_q = np.zeros_like(b_f, dtype=np.int32)
        else:
            b_q = ((b_f - b_min) / (b_max - b_min) * (bins - 1)).astype(np.int32)

        hab = np.zeros((bins, bins), dtype=np.float64)
        np.add.at(hab, (a_q, b_q), 1)
        pxy = hab / hab.sum()
        px, py = pxy.sum(axis=1), pxy.sum(axis=0)
        hx = -np.sum(px[px > 0] * np.log2(px[px > 0]))
        hy = -np.sum(py[py > 0] * np.log2(py[py > 0]))
        nzs = pxy > 0
        mi = np.sum(pxy[nzs] * np.log2(pxy[nzs] / (px[:, None] * py[None, :])[nzs] + 1e-15))
        return mi / (max(hx, hy) + 1e-10)

    g1, g2, gf = _grad(A), _grad(B), _grad(F)
    return float((_nmi(g1, gf) + _nmi(g2, gf)) / 2.0)


# ════════════════════════════════════════════════════════════════
#  2. Fidelity: CC, SCD, VIF, VIFF
# ════════════════════════════════════════════════════════════════

def metric_cc(A, B, F):
    """CC: Correlation Coefficient — mean of corr(A,F) and corr(B,F)."""
    A = A.astype(np.float64)
    B = B.astype(np.float64)
    F = F.astype(np.float64)
    rAF = np.sum((A - np.mean(A)) * (F - np.mean(F))) / np.sqrt(
        np.sum((A - np.mean(A)) ** 2) * np.sum((F - np.mean(F)) ** 2))
    rBF = np.sum((B - np.mean(B)) * (F - np.mean(F))) / np.sqrt(
        np.sum((B - np.mean(B)) ** 2) * np.sum((F - np.mean(F)) ** 2))
    return float(np.mean([rAF, rBF]))


def metric_scd(A, B, F):
    """SCD: Sum of Correlations of Differences."""
    def _corr2(a, b):
        a = a - np.mean(a)
        b = b - np.mean(b)
        return np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b))

    A = A.astype(np.float64)
    B = B.astype(np.float64)
    F = F.astype(np.float64)
    return float(_corr2(F - B, A) + _corr2(F - A, B))


def _vif_pair(ref, dist):
    """Per-pair VIF (Sheikh & Bovik 2006), direct port of MATLAB vifp_mscale.m.

    Used internally by both metric_vif (sum) and as a building block.
    """
    ref = ref.astype(np.float64)
    dist = dist.astype(np.float64)
    sigma_nsq = 2.0
    EPS = 1e-10
    num = 0.0
    den = 0.0

    for scale in range(1, 5):
        N = 2 ** (4 - scale + 1) + 1
        win = _gaussian_kernel(N, N / 5.0)

        if scale > 1:
            ref = convolve2d(ref, win, mode='valid')[::2, ::2]
            dist = convolve2d(dist, win, mode='valid')[::2, ::2]

        mu1 = convolve2d(ref, win, mode='valid')
        mu2 = convolve2d(dist, win, mode='valid')
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        sigma1_sq = convolve2d(ref * ref, win, mode='valid') - mu1_sq
        sigma2_sq = convolve2d(dist * dist, win, mode='valid') - mu2_sq
        sigma12 = convolve2d(ref * dist, win, mode='valid') - mu1_mu2
        sigma1_sq = np.maximum(sigma1_sq, 0)
        sigma2_sq = np.maximum(sigma2_sq, 0)

        g = sigma12 / (sigma1_sq + EPS)
        sv_sq = sigma2_sq - g * sigma12

        g[sigma1_sq < EPS] = 0
        sv_sq[sigma1_sq < EPS] = sigma2_sq[sigma1_sq < EPS]
        sigma1_sq[sigma1_sq < EPS] = 0
        g[sigma2_sq < EPS] = 0
        sv_sq[sigma2_sq < EPS] = 0
        sv_sq[g < 0] = sigma2_sq[g < 0]
        g[g < 0] = 0
        sv_sq[sv_sq <= EPS] = EPS

        num += np.sum(np.log10(1 + g ** 2 * sigma1_sq / (sv_sq + sigma_nsq)))
        den += np.sum(np.log10(1 + sigma1_sq / sigma_nsq))

    return float(num / (den + EPS))


def metric_vif(A, B, F):
    """VIF: Visual Information Fidelity — sum of VIF(A,F) + VIF(B,F)."""
    return _vif_pair(A, F) + _vif_pair(B, F)


def _com_vid_vind_g(ref, dist, sq):
    """Per-scale VID / VIND / gain maps for VIFF (Sheikh & Bovik 2006)."""
    r = ref.copy()
    d = dist.copy()
    num_list, den_list, g_list = [], [], []

    for scale in range(1, 5):
        n = 2 ** (4 - scale + 1) + 1
        win = _gaussian_kernel(n, n / 5.0)

        if scale > 1:
            r = convolve2d(r, win, mode='valid')[::2, ::2]
            d = convolve2d(d, win, mode='valid')[::2, ::2]

        mu1 = convolve2d(r, win, mode='valid')
        mu2 = convolve2d(d, win, mode='valid')
        mu1_sq, mu2_sq, mu1mu2 = mu1 ** 2, mu2 ** 2, mu1 * mu2

        sigma1_sq = convolve2d(r * r, win, mode='valid') - mu1_sq
        sigma2_sq = convolve2d(d * d, win, mode='valid') - mu2_sq
        sigma12 = convolve2d(r * d, win, mode='valid') - mu1mu2
        sigma1_sq = np.maximum(sigma1_sq, 0.0)
        sigma2_sq = np.maximum(sigma2_sq, 0.0)

        eps = 1e-10
        g = sigma12 / (sigma1_sq + eps)
        sv_sq = sigma2_sq - g * sigma12

        g[sigma1_sq < eps] = 0.0
        sv_sq[sigma1_sq < eps] = sigma2_sq[sigma1_sq < eps]
        sigma1_sq[sigma1_sq < eps] = 0.0
        g[sigma2_sq < eps] = 0.0
        sv_sq[sigma2_sq < eps] = 0.0
        sv_sq[g < 0] = sigma2_sq[g < 0]
        g[g < 0] = 0.0
        sv_sq = np.maximum(sv_sq, eps)

        vid = np.log10(1.0 + g ** 2 * sigma1_sq / (sv_sq + sq))
        vind = np.log10(1.0 + sigma1_sq / sq)

        num_list.append(vid)
        den_list.append(vind)
        g_list.append(g)

    return num_list, den_list, g_list


def metric_viff(A, B, F):
    """VIFF: Visual Information Fidelity for Fusion.

    Selects source with smaller local gradient magnitude per scale (weaker = more
    complementary), weighted combination across 4 scales with p = [1, 0, 0.15, 1]/2.15.
    """
    sq = 0.005 * 255.0 * 255.0
    p = np.array([1.0, 0.0, 0.15, 1.0]) / 2.15

    ix1 = _luminance(A)
    ix2 = _luminance(B)
    ixf = _luminance(F)

    t1_n, t1_d, t1_g = _com_vid_vind_g(ix1, ixf, sq)
    t2_n, t2_d, t2_g = _com_vid_vind_g(ix2, ixf, sq)

    f_scales = np.zeros(4)
    c = 1e-7
    for i in range(4):
        use_src1 = t1_g[i] < t2_g[i]
        m_z12 = np.where(use_src1, t1_n[i], t2_n[i])
        m_m12 = np.where(use_src1, t1_d[i], t2_d[i])
        f_scales[i] = np.sum(m_z12 + c) / np.sum(m_m12 + c)

    return float(np.dot(f_scales, p))


# ════════════════════════════════════════════════════════════════
#  3. Edge/Frequency: Qabf, SF, AG
# ════════════════════════════════════════════════════════════════

def q_g(A, B, F):
    """Qabf: Xydeas & Petrovic edge preservation metric.

    Sigmoid thresholds: Tg=0.9994, kg=-15, Dg=0.5, Ta=0.9879, ka=-22, Da=0.8.
    """
    Tg, kg, Dg = 0.9994, -15, 0.5
    Ta, ka, Da = 0.9879, -22, 0.8

    # Sobel operators (Prewitt-like)
    h1 = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=np.float32)
    h3 = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)

    def _convolution(k, data):
        k = np.flip(k)
        data = np.pad(data, ((1, 1), (1, 1)), 'constant', constant_values=0)
        return convolve2d(data, k, mode='valid')

    def _strength_orient(img):
        SAx = _convolution(h3, img)
        SAy = _convolution(h1, img)
        g = np.sqrt(SAx ** 2 + SAy ** 2)
        a = np.zeros_like(img, dtype=np.float64)
        zero_mask = SAx == 0
        a[~zero_mask] = np.arctan(SAy[~zero_mask] / SAx[~zero_mask])
        a[zero_mask] = np.pi / 2
        return g, a

    def _q_pair(aA, gA, aF, gF):
        mask = (gA > gF)
        GAF = np.where(mask, gF / gA, np.where(gA == gF, gF, gA / gF))
        AAF = 1 - np.abs(aA - aF) / (np.pi / 2)
        QgAF = Tg / (1 + np.exp(kg * (GAF - Dg)))
        QaAF = Ta / (1 + np.exp(ka * (AAF - Da)))
        return QgAF * QaAF

    gA, aA = _strength_orient(A.astype(np.float32))
    gB, aB = _strength_orient(B.astype(np.float32))
    gF, aF = _strength_orient(F.astype(np.float32))

    QAF = _q_pair(aA, gA, aF, gF)
    QBF = _q_pair(aB, gB, aF, gF)

    deno = np.sum(gA + gB)
    nume = np.sum(QAF * gA + QBF * gB)
    return float(nume / deno)


def metric_sf(A, B, F):
    """SF: Spatial Frequency (normalized /255)."""
    image = F.astype(np.float64)
    RF = np.diff(image, axis=0)
    RF1 = np.sqrt(np.mean(RF ** 2))
    CF = np.diff(image, axis=1)
    CF1 = np.sqrt(np.mean(CF ** 2))
    return float(np.sqrt(RF1 ** 2 + CF1 ** 2) / 255.0)


def metric_ag(A, B, F):
    """AG: Average Gradient (forward difference, normalized /255)."""
    image = F.astype(np.float32)
    dx = image[:, 1:] - image[:, :-1]
    dy = image[1:, :] - image[:-1, :]
    dx = dx[:-1, :]
    dy = dy[:, :-1]
    grad = np.sqrt(dx ** 2 + dy ** 2)
    return float(np.mean(grad) / 255.0)


# ════════════════════════════════════════════════════════════════
#  4. Structural Similarity: SSIM, MSSIM
# ════════════════════════════════════════════════════════════════

def _ssim_index(img1, img2, window, K=(0.01, 0.03), L=255):
    """MATLAB-style SSIM index with valid convolution."""
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    K1, K2 = K
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    mu1 = convolve2d(img1, window, mode='valid')
    mu2 = convolve2d(img2, window, mode='valid')
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = convolve2d(img1 * img1, window, mode='valid') - mu1_sq
    sigma2_sq = convolve2d(img2 * img2, window, mode='valid') - mu2_sq
    sigma12 = convolve2d(img1 * img2, window, mode='valid') - mu1_mu2

    if C1 > 0 and C2 > 0:
        numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
        denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        ssim_map = numerator / denominator
    else:
        numerator1 = 2 * mu1_mu2 + C1
        numerator2 = 2 * sigma12 + C2
        denominator1 = mu1_sq + mu2_sq + C1
        denominator2 = sigma1_sq + sigma2_sq + C2
        ssim_map = np.ones(mu1.shape)
        index = (denominator1 * denominator2) > 0
        ssim_map[index] = (numerator1[index] * numerator2[index]) / \
                          (denominator1[index] * denominator2[index])
        index = (denominator1 != 0) & (denominator2 == 0)
        ssim_map[index] = numerator1[index] / denominator1[index]

    return np.mean(ssim_map)


def metric_ssim(A, B, F):
    """SSIM: (SSIM(A,F) + SSIM(B,F)) / 2 with 11x11 Gaussian window (σ=1.5)."""
    window = _gaussian_kernel(11, 1.5)
    s1 = _ssim_index(A.astype(np.float32), F.astype(np.float32), window)
    s2 = _ssim_index(B.astype(np.float32), F.astype(np.float32), window)
    return float((s1 + s2) / 2)


def _ssim_components(img1, img2, window, K=(0.01, 0.03), L=255):
    """Compute (l, cs) SSIM components for MS-SSIM."""
    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    K1, K2 = K
    C1 = (K1 * L) ** 2
    C2 = (K2 * L) ** 2

    mu1 = convolve2d(img1, window, mode='valid')
    mu2 = convolve2d(img2, window, mode='valid')
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = convolve2d(img1 * img1, window, mode='valid') - mu1_sq
    sigma2_sq = convolve2d(img2 * img2, window, mode='valid') - mu2_sq
    sigma12 = convolve2d(img1 * img2, window, mode='valid') - mu1_mu2

    l = (2 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)
    cs = (2 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)
    return l, cs


def _ms_ssim_single(img1, img2, levels=5, window_size=11, sigma=1.5, L=255):
    """Multi-scale SSIM for a single pair."""
    weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    window = _gaussian_kernel(window_size, sigma)
    mssim, mcs = [], []

    for _ in range(levels):
        l, cs = _ssim_components(img1, img2, window, L=L)
        mssim.append(np.mean(l))
        mcs.append(np.mean(cs))
        # Downsample: 2x2 average then stride-2 subsample
        kernel = np.ones((2, 2)) / 4.0
        img1 = convolve2d(img1, kernel, mode='valid')[::2, ::2]
        img2 = convolve2d(img2, kernel, mode='valid')[::2, ::2]

    mssim = np.array(mssim)
    mcs = np.array(mcs)
    return np.prod(mcs[:-1] ** np.array(weights[:-1])) * (mssim[-1] ** weights[-1])


def metric_ms_ssim(A, B, F):
    """MS-SSIM: average of MS-SSIM(A,F) and MS-SSIM(B,F)."""
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    F = F.astype(np.float32)
    return float((_ms_ssim_single(A, F) + _ms_ssim_single(B, F)) / 2)


# ════════════════════════════════════════════════════════════════
#  5. Statistics: SD, MLI
# ════════════════════════════════════════════════════════════════

def metric_sd(A, B, F):
    """SD: Standard Deviation (normalized /255)."""
    f = F.astype(np.float64)
    m, n = f.shape
    u = np.mean(f)
    SD = np.sqrt(np.sum((f - u) ** 2) / (m * n))
    return float(SD / 255.0)


def metric_mli(A, B, F):
    """MLI: Mean Luminance Intensity (normalized /255)."""
    return float(np.mean(F) / 255.0)


# ════════════════════════════════════════════════════════════════
#  6. Reference Quality: PSNR
# ════════════════════════════════════════════════════════════════

def metric_psnr(A, B, F):
    """PSNR: Peak Signal-to-Noise Ratio between source A (source1) and fused F.

    Matches reference: uses only source1 (ir/modality1), not averaged.
    """
    img1 = A.astype(np.float64)
    imgf = F.astype(np.float64)
    mse = np.mean((img1 - imgf) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10 * np.log10(255 ** 2 / mse))


# ════════════════════════════════════════════════════════════════
#  Metric Groups
# ════════════════════════════════════════════════════════════════

OFFICIAL_METRICS = [
    # Information Theory
    ('EN',    'Info Theory',  metric_en),
    ('MI',    'Info Theory',  metric_mi),
    ('FMI',   'Info Theory',  metric_fmi),
    # Fidelity
    ('CC',    'Fidelity',     metric_cc),
    ('SCD',   'Fidelity',     metric_scd),
    ('VIF',   'Fidelity',     metric_vif),
    ('VIFF',  'Fidelity',     metric_viff),
    # Edge/Frequency
    ('Qabf',  'Edge/Freq',    q_g),
    ('SF',    'Edge/Freq',    metric_sf),
    ('AG',    'Edge/Freq',    metric_ag),
    # Structural Similarity
    ('SSIM',  'Struct Sim',   metric_ssim),
    ('MSSIM', 'Struct Sim',   metric_ms_ssim),
    # Statistics
    ('SD',    'Statistics',   metric_sd),
    ('MLI',   'Statistics',   metric_mli),
    # Reference Quality
    ('PSNR',  'Ref Quality',  metric_psnr),
]

# Aliases for backward compatibility — all groups resolve to the 15 official metrics
BENCHMARK_METRICS = OFFICIAL_METRICS
ALL_METRICS = OFFICIAL_METRICS
FUSIONMAMBA_METRICS = OFFICIAL_METRICS
LIU2012_METRICS = OFFICIAL_METRICS
BASIC_METRICS = OFFICIAL_METRICS


# ════════════════════════════════════════════════════════════════
#  Evaluate functions
# ════════════════════════════════════════════════════════════════

def _rgb_to_ycbcr(img):
    """Convert BGR (OpenCV) to YCbCr. Returns (Y, Cb, Cr) as float64 arrays."""
    if len(img.shape) == 2:
        return img.astype(np.float64), None, None
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    Y = ycrcb[:, :, 0].astype(np.float64)
    Cr = ycrcb[:, :, 1].astype(np.float64)
    Cb = ycrcb[:, :, 2].astype(np.float64)
    return Y, Cb, Cr


def evaluate_pair(src1_path, src2_path, fused_path, metrics_list=None, color_space='gray'):
    """Evaluate a single image pair (src1, src2 → fused).

    color_space: 'gray' (default) evaluates on grayscale;
                 'ycbcr' evaluates on Y channel + reports Cb/Cr.
    """
    A_raw = cv2.imread(src1_path, cv2.IMREAD_UNCHANGED)
    B_raw = cv2.imread(src2_path, cv2.IMREAD_UNCHANGED)
    F_raw = cv2.imread(fused_path, cv2.IMREAD_UNCHANGED)

    if A_raw is None or B_raw is None or F_raw is None:
        return None

    # Resize sources to match fused
    h, w = F_raw.shape[:2]
    A_raw = cv2.resize(A_raw, (w, h))
    B_raw = cv2.resize(B_raw, (w, h))

    if metrics_list is None:
        metrics_list = OFFICIAL_METRICS

    if color_space == 'ycbcr':
        A_Y, A_Cb, A_Cr = _rgb_to_ycbcr(A_raw)
        B_Y, B_Cb, B_Cr = _rgb_to_ycbcr(B_raw)
        F_Y, F_Cb, F_Cr = _rgb_to_ycbcr(F_raw)
        all_have_color = (A_Cb is not None) and (B_Cb is not None) and (F_Cb is not None)

        results = {}
        for name, _group, func in metrics_list:
            try:
                results[name] = func(
                    A_Y.astype(np.uint8), B_Y.astype(np.uint8), F_Y.astype(np.uint8))
            except Exception as e:
                print(f"    Warning: {name} (Y) failed: {e}")
                results[name] = float('nan')

            if all_have_color:
                try:
                    results[name + '_Cb'] = func(
                        A_Cb.astype(np.uint8), B_Cb.astype(np.uint8), F_Cb.astype(np.uint8))
                    results[name + '_Cr'] = func(
                        A_Cr.astype(np.uint8), B_Cr.astype(np.uint8), F_Cr.astype(np.uint8))
                except Exception as e:
                    print(f"    Warning: {name} (Cb/Cr) failed: {e}")
                    results[name + '_Cb'] = float('nan')
                    results[name + '_Cr'] = float('nan')
        return results

    # Grayscale mode
    A = cv2.cvtColor(A_raw, cv2.COLOR_BGR2GRAY) if len(A_raw.shape) == 3 else A_raw
    B = cv2.cvtColor(B_raw, cv2.COLOR_BGR2GRAY) if len(B_raw.shape) == 3 else B_raw
    F = cv2.cvtColor(F_raw, cv2.COLOR_BGR2GRAY) if len(F_raw.shape) == 3 else F_raw

    results = {}
    for name, _group, func in metrics_list:
        try:
            results[name] = func(A, B, F)
        except Exception as e:
            print(f"    Warning: {name} failed: {e}")
            results[name] = float('nan')
    return results


def evaluate_all(source1_dir, source2_dir, fused_dir, metrics_list=None, color_space='gray'):
    """Evaluate all fused images in a directory against matching source pairs."""
    if metrics_list is None:
        metrics_list = OFFICIAL_METRICS

    valid_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')
    fused_files = sorted([f for f in os.listdir(fused_dir) if f.lower().endswith(valid_ext)])

    if not fused_files:
        print(f"No images found in {fused_dir}")
        return None

    metric_names = [m[0] for m in metrics_list]
    all_results = []

    first_img = cv2.imread(os.path.join(fused_dir, fused_files[0]), cv2.IMREAD_UNCHANGED)
    has_color = (color_space == 'ycbcr') and (first_img is not None) and (len(first_img.shape) == 3)

    display_names = [n + '(Y)' for n in metric_names] if has_color else metric_names
    col_w = max(8, max(len(n) for n in display_names) + 1)
    header = f"{'Image':<18}" + "".join(f" {n:>{col_w}}" for n in display_names)
    cs_label = "YCbCr (Y channel)" if has_color else "Grayscale"
    print(f"\nEvaluating {len(fused_files)} images | Color space: {cs_label}\n")
    print(header)
    print("-" * len(header))

    for fname in fused_files:
        src1_path = os.path.join(source1_dir, fname)
        src2_path = os.path.join(source2_dir, fname)
        fused_path = os.path.join(fused_dir, fname)

        # Try alternate extensions if exact match not found
        for sp, sd in [(src1_path, source1_dir), (src2_path, source2_dir)]:
            if not os.path.exists(sp):
                base = os.path.splitext(fname)[0]
                for ext in valid_ext:
                    cand = os.path.join(sd, base + ext)
                    if os.path.exists(cand):
                        if sd == source1_dir:
                            src1_path = cand
                        else:
                            src2_path = cand
                        break

        if not os.path.exists(src1_path) or not os.path.exists(src2_path):
            print(f"  {fname:<18} SKIPPED (source not found)")
            continue

        result = evaluate_pair(src1_path, src2_path, fused_path, metrics_list, color_space)
        if result:
            all_results.append(result)
            row = f"  {fname:<18}" + "".join(f" {result[n]:>{col_w}.4f}" for n in metric_names)
            print(row)

    if not all_results:
        return None

    print("-" * len(header))
    avg_y = {k: np.nanmean([r[k] for r in all_results]) for k in metric_names}
    row = f"  {'AVERAGE':<18}" + "".join(f" {avg_y[n]:>{col_w}.4f}" for n in metric_names)
    print(row)

    # Summary by group
    print(f"\n{'=' * 60}")
    print(f"  Summary ({len(all_results)} images) — Y channel (Structure)")
    print(f"{'=' * 60}")
    current_group = ""
    for name, group, _ in metrics_list:
        if group != current_group:
            current_group = group
            print(f"\n  [{group}]")
        print(f"    {name:<12} {avg_y[name]:>10.4f}")
    print(f"{'=' * 60}")

    # Optional Cb/Cr summary
    if has_color:
        avg_cb = {k: np.nanmean([r.get(k + '_Cb', float('nan')) for r in all_results]) for k in metric_names}
        avg_cr = {k: np.nanmean([r.get(k + '_Cr', float('nan')) for r in all_results]) for k in metric_names}
        print(f"\n{'=' * 60}")
        print(f"  Color Preservation — Cb / Cr channels")
        print(f"{'=' * 60}")
        print(f"  {'Metric':<12} {'Cb':>10} {'Cr':>10} {'Avg(Cb,Cr)':>12}")
        print(f"  {'-' * 46}")
        for name in metric_names:
            cb_val = avg_cb[name]
            cr_val = avg_cr[name]
            print(f"  {name:<12} {cb_val:>10.4f} {cr_val:>10.4f} {(cb_val + cr_val) / 2.0:>12.4f}")
        print(f"{'=' * 60}")

    return avg_y


# ════════════════════════════════════════════════════════════════
#  CLI
# ════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Image Fusion Benchmark Metrics')
    parser.add_argument('--dataset', type=str, default=None,
                        choices=['CT-MRI', 'PET-MRI', 'SPECT-MRI'])
    parser.add_argument('--fused_dir', type=str, default=None)
    parser.add_argument('--source1_dir', type=str, default=None)
    parser.add_argument('--source2_dir', type=str, default=None)
    parser.add_argument('--color', type=str, default='gray', choices=['gray', 'ycbcr'])
    args = parser.parse_args()

    DATA_ROOT = '/data2/anhvv/ai_nlp_rs/datasets/anhvv'
    if args.dataset:
        modality = args.dataset.split('-')[0]
        args.fused_dir = args.fused_dir or f'./outputs/{args.dataset}'
        args.source1_dir = args.source1_dir or f'{DATA_ROOT}/data_{args.dataset}/test/{modality}'
        args.source2_dir = args.source2_dir or f'{DATA_ROOT}/data_{args.dataset}/test/MRI'

    if not args.fused_dir or not args.source1_dir or not args.source2_dir:
        parser.error("Specify --dataset or all three dirs")

    print(f"Fused:   {args.fused_dir}")
    print(f"Source1: {args.source1_dir}")
    print(f"Source2: {args.source2_dir}")
    print(f"Color:   {args.color}")

    evaluate_all(args.source1_dir, args.source2_dir, args.fused_dir, OFFICIAL_METRICS, args.color)
