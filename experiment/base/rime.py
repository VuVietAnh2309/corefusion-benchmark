"""
RIME Ice Optimization Algorithm — Su et al. 2023.
"RIME: A physics-inspired optimization", Neurocomputing 2023.

First application to Medical Image Fusion (novelty contribution of this thesis).

Two phases inspired by rime-ice formation:
    Soft-rime phase  — global exploration (soft ice branches spread widely)
    Hard-rime phase  — local exploitation (hard ice grows toward best solution)
"""

import numpy as np
import cv2
from typing import Callable, Tuple


class RIME:
    """
    RIME Optimization Algorithm.

    Parameters
    ----------
    n_pop    : population size
    max_iter : maximum iterations
    dim      : dimensionality of search space
    lb, ub   : bounds
    w        : rime factor (controls soft→hard transition rate)
    """

    def __init__(
        self,
        n_pop: int = 20,
        max_iter: int = 80,
        dim: int = 256,
        lb: float = 0.0,
        ub: float = 1.0,
        w: float = 5.0,     # rime factor
        seed: int = 42,
    ):
        self.n_pop    = n_pop
        self.max_iter = max_iter
        self.dim      = dim
        self.lb       = lb
        self.ub       = ub
        self.w        = w
        self.rng      = np.random.default_rng(seed)

    def optimise(self, fitness_fn: Callable[[np.ndarray], float]) -> Tuple[np.ndarray, float]:
        """
        Run RIME optimisation. Returns (best_position, best_fitness).
        Maximisation (higher fitness = better).
        """
        lb, ub = self.lb, self.ub
        n, d   = self.n_pop, self.dim

        X = self.rng.uniform(lb, ub, (n, d))
        F = np.array([fitness_fn(x) for x in X])

        best_idx = np.argmax(F)
        best_pos = X[best_idx].copy()
        best_fit = F[best_idx]

        for t in range(1, self.max_iter + 1):
            r = t / self.max_iter

            # Normalised fitness for rime-growth probability
            f_min, f_max = F.min(), F.max()
            if f_max > f_min:
                F_norm = (F - f_min) / (f_max - f_min)
            else:
                F_norm = np.ones(n) * 0.5

            # ── Soft-rime phase: global exploration ───────────────────────────
            E = (self.w / self.max_iter) * np.sqrt(t)   # rime strength grows with t
            rand = self.rng.random((n, d))
            X_soft = np.clip(
                X + rand * E * (best_pos - X),
                lb, ub,
            )

            # ── Hard-rime phase: local puncturing toward best ─────────────────
            # Each dimension is "punctured" with probability proportional to
            # normalised fitness (better individuals puncture more)
            X_hard = X_soft.copy()
            for i in range(n):
                mask = self.rng.random(d) < F_norm[i]
                X_hard[i, mask] = best_pos[mask]

            # Evaluate and greedy select
            F_new = np.array([fitness_fn(x) for x in X_hard])
            improve = F_new > F
            X[improve] = X_hard[improve]
            F[improve] = F_new[improve]

            # Update global best
            cur_best = np.argmax(F)
            if F[cur_best] > best_fit:
                best_fit = F[cur_best]
                best_pos = X[cur_best].copy()

        return best_pos, best_fit


def fuse_with_rime(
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
    End-to-end: fuse two components (A, B) using RIME.

    A, B : float64 [0,1] arrays of shape (H,W)
    Returns fused component F float64 [0,1] shape (H,W).
    """
    from experiment.base.fitness import FitnessEvaluator
    from experiment.base.coa import blockwise_to_weightmap

    H, W = A.shape
    n_h  = H // block_size
    n_w  = W // block_size
    dim  = n_h * n_w

    ev = FitnessEvaluator(A, B, **(fitness_kwargs or {}))

    def fn(flat_w):
        W_map = blockwise_to_weightmap(flat_w, H, W, block_size, smooth_sigma)
        return ev(W_map)

    optimizer = RIME(n_pop=n_pop, max_iter=max_iter, dim=dim, seed=seed)
    best_w, _ = optimizer.optimise(fn)

    W_map = blockwise_to_weightmap(best_w, H, W, block_size, smooth_sigma)
    return W_map * A + (1.0 - W_map) * B
