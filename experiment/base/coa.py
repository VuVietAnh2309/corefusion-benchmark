"""
Coati Optimization Algorithm (COA) — Dehghani et al. 2023.

Applied to medical image fusion (base layer) by:
    Dinh et al., "XDoG-COA", BSPC 2024.

Two-phase bio-inspired optimizer:
    Phase 1 (Exploration) — Coati chasing iguana: global search
    Phase 2 (Exploitation) — Coati evading predator: local refinement

Search space: block-wise weight map W ∈ [0,1]^(n_blocks_h × n_blocks_w)
After optimization W is upsampled + Gaussian-smoothed to full image size.
"""

import math
import numpy as np
import cv2
from typing import Callable, Tuple


class COA:
    """
    Coati Optimization Algorithm.

    Parameters
    ----------
    n_pop    : population size
    max_iter : maximum iterations
    dim      : search space dimensionality (= n_blocks_h * n_blocks_w)
    lb, ub   : lower/upper bounds (scalar or array)
    """

    def __init__(
        self,
        n_pop: int = 20,
        max_iter: int = 80,
        dim: int = 256,       # 16×16 blocks
        lb: float = 0.0,
        ub: float = 1.0,
        seed: int = 42,
    ):
        self.n_pop    = n_pop
        self.max_iter = max_iter
        self.dim      = dim
        self.lb       = lb
        self.ub       = ub
        self.rng      = np.random.default_rng(seed)

    # ── core ──────────────────────────────────────────────────────────────────

    def optimise(self, fitness_fn: Callable[[np.ndarray], float]) -> Tuple[np.ndarray, float]:
        """
        Run COA and return (best_position, best_fitness).

        fitness_fn: takes 1-D array ∈ [lb,ub]^dim, returns scalar (higher = better).
        """
        lb, ub = self.lb, self.ub
        n, d   = self.n_pop, self.dim

        # Initialise population
        X = self.rng.uniform(lb, ub, (n, d))
        F = np.array([fitness_fn(x) for x in X])

        best_idx  = np.argmax(F)
        best_pos  = X[best_idx].copy()
        best_fit  = F[best_idx]

        for t in range(1, self.max_iter + 1):
            r = t / self.max_iter   # progress ratio

            # ── Phase 1: Exploration — chasing iguana ─────────────────────────
            # Iguana position = random from population weighted by fitness rank
            ranks  = np.argsort(np.argsort(F))          # rank 0..n-1
            probs  = (ranks + 1) / ((n * (n + 1)) / 2)  # linear rank selection
            ig_idx = self.rng.choice(n, p=probs)
            iguana = X[ig_idx].copy()

            X_new = np.empty_like(X)
            for i in range(n):
                # If iguana is on ground (first half of iter): direct chase
                # If iguana climbs tree (second half): leap attack
                if t <= self.max_iter // 2:
                    step = self.rng.random(d) * (iguana - 2 * X[i])
                else:
                    step = self.rng.random(d) * (iguana - X[i])
                X_new[i] = np.clip(X[i] + step, lb, ub)

            # Accept if better
            F_new = np.array([fitness_fn(x) for x in X_new])
            improve = F_new > F
            X[improve] = X_new[improve]
            F[improve] = F_new[improve]

            # ── Phase 2: Exploitation — evading predator ──────────────────────
            X_new2 = np.empty_like(X)
            for i in range(n):
                # Levy-inspired random walk around best
                levy = self._levy(d)
                X_new2[i] = np.clip(
                    best_pos + (1 - 2 * self.rng.random(d)) * levy * (ub - lb) * (1 - r),
                    lb, ub,
                )

            F_new2 = np.array([fitness_fn(x) for x in X_new2])
            improve2 = F_new2 > F
            X[improve2] = X_new2[improve2]
            F[improve2] = F_new2[improve2]

            # Update global best
            cur_best = np.argmax(F)
            if F[cur_best] > best_fit:
                best_fit = F[cur_best]
                best_pos = X[cur_best].copy()

        return best_pos, best_fit

    def _levy(self, d: int, beta: float = 1.5) -> np.ndarray:
        """Lévy flight step (Mantegna's algorithm)."""
        num   = math.gamma(1 + beta) * np.sin(np.pi * beta / 2)
        denom = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
        sigma = (num / denom) ** (1 / beta)
        u = self.rng.normal(0, sigma, d)
        v = self.rng.normal(0, 1, d)
        return u / (np.abs(v) ** (1 / beta))


# ── Block-wise weight map ─────────────────────────────────────────────────────

def blockwise_to_weightmap(
    flat_w: np.ndarray,
    img_h: int,
    img_w: int,
    block_size: int = 16,
    smooth_sigma: float = 8.0,
) -> np.ndarray:
    """
    Convert flat optimised block weights → smooth full-resolution weight map.

    flat_w : 1-D array of length n_blocks_h * n_blocks_w, values ∈ [0,1]
    Returns  float64 array shape (img_h, img_w) ∈ [0,1]
    """
    n_h = img_h // block_size
    n_w = img_w // block_size
    block_map = flat_w[: n_h * n_w].reshape(n_h, n_w).astype(np.float32)

    # Upsample to full resolution
    W_full = cv2.resize(block_map, (img_w, img_h), interpolation=cv2.INTER_LINEAR)

    # Gaussian smoothing to eliminate block artifacts
    if smooth_sigma > 0:
        ksize = int(6 * smooth_sigma) | 1   # odd kernel
        W_full = cv2.GaussianBlur(W_full, (ksize, ksize), smooth_sigma)

    return np.clip(W_full, 0.0, 1.0).astype(np.float64)


def fuse_with_coa(
    A: np.ndarray,
    B: np.ndarray,
    n_pop: int = 20,
    max_iter: int = 80,
    block_size: int = 16,
    smooth_sigma: float = 8.0,
    fitness_kwargs: dict = None,
    seed: int = 42,
) -> np.ndarray:
    """
    End-to-end: fuse two components (A, B) using COA.

    A, B : float64 [0,1] arrays of shape (H,W)
    Returns fused component F float64 [0,1] shape (H,W).
    """
    from experiment.base.fitness import FitnessEvaluator

    H, W = A.shape
    n_h  = H // block_size
    n_w  = W // block_size
    dim  = n_h * n_w

    ev = FitnessEvaluator(A, B, **(fitness_kwargs or {}))

    def fn(flat_w):
        W_map = blockwise_to_weightmap(flat_w, H, W, block_size, smooth_sigma)
        return ev(W_map)

    optimizer = COA(n_pop=n_pop, max_iter=max_iter, dim=dim, seed=seed)
    best_w, _ = optimizer.optimise(fn)

    W_map = blockwise_to_weightmap(best_w, H, W, block_size, smooth_sigma)
    return W_map * A + (1.0 - W_map) * B
