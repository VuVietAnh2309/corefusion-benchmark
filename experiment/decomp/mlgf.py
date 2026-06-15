"""
Multilevel Guided Filter (MLGF) — 3-component decomposition.

Phân rã ảnh thành 3 thành phần cộng tính:
    img = BG + LS + SS
where:
    BG  (Background)   — tần số rất thấp, độ tương phản nền tổng thể
    LS  (Large-Scale)  — cấu trúc giải phẫu lớn, cạnh mềm
    SS  (Small-Scale)  — chi tiết mịn, cạnh sắc nét, texture

Reference: MLGEPF — Moghtaderi & Einlou, Royal Society Open Science 2024.
Complexity: O(N) per level (guided filter via box filter approximation).
"""

import numpy as np
import cv2


# ── Low-level guided filter (O(N)) ───────────────────────────────────────────

def _box(I, r):
    """Integral-image box filter — O(N) regardless of radius."""
    return cv2.boxFilter(
        I.astype(np.float64), ddepth=-1,
        ksize=(2 * r + 1, 2 * r + 1),
        normalize=True, borderType=cv2.BORDER_REFLECT,
    )


def guided_filter(guide, src, r: int, eps: float) -> np.ndarray:
    """
    Standard guided filter (He et al., TPAMI 2013).
    guide, src: float64 in [0, 1].
    Returns filtered image same shape as src.
    """
    guide = guide.astype(np.float64)
    src   = src.astype(np.float64)

    mean_g  = _box(guide,      r)
    mean_s  = _box(src,        r)
    mean_gs = _box(guide * src, r)
    mean_gg = _box(guide * guide, r)

    cov_gs = mean_gs - mean_g * mean_s
    var_g  = mean_gg - mean_g * mean_g

    a = cov_gs / (var_g + eps)
    b = mean_s - a * mean_g

    mean_a = _box(a, r)
    mean_b = _box(b, r)

    return mean_a * guide + mean_b


# ── 3-component MLGF decomposition ───────────────────────────────────────────

class MLGFDecomposer:
    """
    Decomposes a grayscale image into (BG, LS, SS) using two guided filter levels.

    Parameters
    ----------
    r_large  : guided filter radius for BG  (captures global contrast)
    r_medium : guided filter radius for BG+LS (captures anatomical structure)
    eps      : regularisation parameter
    """

    def __init__(self, r_large: int = 16, r_medium: int = 8, eps: float = 0.01):
        self.r_large  = r_large
        self.r_medium = r_medium
        self.eps      = eps

    def decompose(self, img: np.ndarray):
        """
        Parameters
        ----------
        img : np.ndarray  uint8 [0,255] or float [0,1], shape (H,W)

        Returns
        -------
        BG, LS, SS : float64 arrays, each shape (H,W)
            Satisfies:  img_float = BG + LS + SS  (exact)
        """
        if img.dtype == np.uint8:
            img_f = img.astype(np.float64) / 255.0
        else:
            img_f = img.astype(np.float64)
            if img_f.max() > 1.0:
                img_f = img_f / 255.0

        # Level 1: very smooth → BG
        BG = guided_filter(img_f, img_f, self.r_large, self.eps)

        # Level 2: medium smooth → BG + LS
        BG_LS = guided_filter(img_f, img_f, self.r_medium, self.eps)

        LS = BG_LS - BG           # large-scale details (edges, anatomy)
        SS = img_f - BG_LS        # small-scale details (fine texture, thin edges)

        return BG, LS, SS

    def reconstruct(self, BG, LS, SS) -> np.ndarray:
        """Additive reconstruction — no inverse transform needed."""
        return BG + LS + SS

    def decompose_pair(self, imgA: np.ndarray, imgB: np.ndarray):
        """Decompose a pair (A=CT/PET/SPECT, B=MRI) in one call."""
        BG_A, LS_A, SS_A = self.decompose(imgA)
        BG_B, LS_B, SS_B = self.decompose(imgB)
        return (BG_A, LS_A, SS_A), (BG_B, LS_B, SS_B)


# ── Convenience functions ─────────────────────────────────────────────────────

def decompose(img: np.ndarray, r_large=16, r_medium=8, eps=0.01):
    """Functional interface to MLGFDecomposer.decompose()."""
    return MLGFDecomposer(r_large, r_medium, eps).decompose(img)


def to_uint8(arr: np.ndarray) -> np.ndarray:
    """Clip float [0,1] → uint8 [0,255]."""
    return np.clip(arr * 255.0, 0, 255).astype(np.uint8)
