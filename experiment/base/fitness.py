"""
Fitness function for meta-heuristic base-layer fusion.

f(W) = w_en·EN(F) + w_ssim·SSIM(F) + w_mi·MI(F) + w_qabf·Qabf(F)

All metrics are in [0, 1] after normalisation so weights are comparable.
"""

import os
import sys
import numpy as np
import cv2

# project root = .../ai_nlp_rs  (this file lives at experiment/base/fitness.py)
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _ROOT)
from utils.metrics import metric_en, metric_mi, q_g


def _fuse(W: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return W * A + (1.0 - W) * B


def _fast_ssim(A8: np.ndarray, F8: np.ndarray, win: int = 7) -> float:
    """
    Fast SSIM using box filter — ~0.5ms vs 118ms for scipy version.
    Returns mean SSIM in [0,1].
    """
    A = A8.astype(np.float32)
    F = F8.astype(np.float32)
    C1, C2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def box(x):
        return cv2.boxFilter(x, -1, (win, win), borderType=cv2.BORDER_REFLECT)

    muA  = box(A);  muF  = box(F)
    muA2 = muA**2;  muF2 = muF**2;  muAF = muA * muF
    sigA = box(A*A) - muA2
    sigF = box(F*F) - muF2
    sigAF= box(A*F) - muAF

    num = (2*muAF + C1) * (2*sigAF + C2)
    den = (muA2 + muF2 + C1) * (sigA + sigF + C2)
    return float((num / (den + 1e-8)).mean())


def compute_fitness(
    W: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    w_en:   float = 0.25,
    w_ssim: float = 0.35,
    w_mi:   float = 0.25,
    w_qabf: float = 0.15,
) -> float:
    """
    Fast fitness function — uses box-filter SSIM (~0.5ms vs 118ms).
    W, A, B: float64 [0,1] arrays shape (H,W).
    Returns scalar fitness (higher = better).
    """
    F = _fuse(W, A, B)
    F8 = np.clip(F * 255, 0, 255).astype(np.uint8)
    A8 = np.clip(A * 255, 0, 255).astype(np.uint8)
    B8 = np.clip(B * 255, 0, 255).astype(np.uint8)

    en   = np.clip(metric_en(A8, B8, F8) / 8.0, 0.0, 1.0)
    ssim = 0.5 * (_fast_ssim(A8, F8) + _fast_ssim(B8, F8))
    mi   = np.clip(metric_mi(A8, B8, F8) / 4.0, 0.0, 1.0)
    qabf = q_g(A8, B8, F8)

    return w_en * en + w_ssim * ssim + w_mi * mi + w_qabf * qabf


class FitnessEvaluator:
    """Stateful evaluator — caches source images and weights."""

    def __init__(self, A, B, w_en=0.25, w_ssim=0.35, w_mi=0.25, w_qabf=0.15):
        self.A = A.astype(np.float64)
        self.B = B.astype(np.float64)
        self.kwargs = dict(w_en=w_en, w_ssim=w_ssim, w_mi=w_mi, w_qabf=w_qabf)
        self.n_eval = 0

    def __call__(self, W: np.ndarray) -> float:
        self.n_eval += 1
        return compute_fitness(W, self.A, self.B, **self.kwargs)
