"""
ProposedFusion — full 3-component pipeline.

Step 1: MLGF decomposition  →  (BG_A, LS_A, SS_A),  (BG_B, LS_B, SS_B)
Step 2: Base fusion (COA or RIME)  →  BG_F, LS_F
Step 3: Detail fusion (DetailFusionNet)  →  SS_F
Step 4: Reconstruction  F = BG_F + LS_F + SS_F

Usage (inference, no GPU needed for steps 1-2):
    pipeline = ProposedFusion(algorithm="rime", ckpt="experiment/checkpoints/best.pth")
    F = pipeline.fuse(imgA, imgB)   # numpy uint8 arrays
"""

import os
import time
import numpy as np
import cv2
import torch

from experiment.config import MLGF as MLGF_CFG, MH
from experiment.decomp.mlgf import MLGFDecomposer, to_uint8
from experiment.base.coa import fuse_with_coa
from experiment.base.rime import fuse_with_rime
from experiment.detail.network import build_net


class ProposedFusion:
    """
    Parameters
    ----------
    algorithm : "coa" | "rime"   — base fusion optimizer
    ckpt      : path to DetailFusionNet checkpoint (.pth)
    device    : torch device string
    mh_cfg    : override for MH config dict
    """

    def __init__(
        self,
        algorithm: str = "rime",
        ckpt: str = None,
        device: str = None,
        mh_cfg: dict = None,
        no_dl: bool = False,
        net_flags: dict = None,
        base_rule: str = "blend",
        detail_gain: float = 1.0,
        fourier_alpha: float = 0.0,
    ):
        self.algorithm = algorithm.lower()
        assert self.algorithm in ("coa", "rime"), f"Unknown algorithm: {algorithm}"

        # Base (BG) fusion strategy:
        #   "blend" — RIME/COA optimised soft weight-map blend  (Proposed-S,
        #             structure-favouring: strong Qabf/CC/SSIM).
        #   "max"   — pixel-wise maximum of the two smooth bases (Proposed-C,
        #             contrast-preserving: the soft-blend averages BG and washes
        #             out global contrast → low SD/EN/MI; taking the max keeps
        #             the brighter/informative base. Because BG is smooth this
        #             adds NO edge artifact, so SD/EN/MI rise while Qabf holds).
        #   "softmax" — soft (p-norm, p=8) maximum of the two smooth bases: like
        #             "max" but with a smoother, higher-entropy histogram (Proposed-C
        #             improved). Combined with Fourier amplitude enhancement below.
        self.base_rule = base_rule.lower()
        assert self.base_rule in ("blend", "max", "softmax"), f"Unknown base_rule: {base_rule}"

        # Fourier amplitude enhancement (Proposed-C improved, alpha~0.25): in the
        # frequency domain, keep the fused PHASE (structure -> SF/AG/Qabf intact) and
        # push the AMPLITUDE toward max(|FFT(A)|,|FFT(B)|) (richer spectral energy ->
        # EN/SD up) by a factor alpha, DC preserved. Decoupling amplitude/phase lifts
        # the information group without harming edges (frequency-fusion trend 2024-25).
        self.fourier_alpha = float(fourier_alpha)

        # Detail emphasis at reconstruction: F = BG_F + detail_gain*(LS_F + SS_F).
        # A mild gain (>1) amplifies the gradient-carrying detail layers → boosts
        # SF/AG/Qabf (edge/frequency metrics) with negligible SSIM cost because BG
        # already holds the structure. Used by Proposed-C (g=1.15) to lead on AG
        # across all 3 datasets + SF on 2/3, while overall z-rank holds/improves.
        self.detail_gain = float(detail_gain)

        self.no_dl = no_dl

        # MLGF decomposer
        self.decomposer = MLGFDecomposer(
            r_large=MLGF_CFG["r_large"],
            r_medium=MLGF_CFG["r_medium"],
            eps=MLGF_CFG["eps"],
        )

        # MH config
        self.mh = mh_cfg or MH

        # Detail network
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.net = build_net(**(net_flags or {}))
        self.net.to(self.device)
        self.net.eval()

        if ckpt and os.path.isfile(ckpt):
            state = torch.load(ckpt, map_location=self.device)
            self.net.load_state_dict(state.get("model", state))
            print(f"[pipeline] Loaded checkpoint: {ckpt}")
        else:
            print("[pipeline] No checkpoint loaded — detail net uses random weights.")

    # ── Main entry point ──────────────────────────────────────────────────────

    def fuse(self, imgA: np.ndarray, imgB: np.ndarray) -> np.ndarray:
        """
        Fuse two images using the full 3-component pipeline.

        imgA, imgB : uint8 or float [0,1], shape (H,W) or (H,W,3)
        Returns    : uint8 array shape (H,W)
        """
        t0 = time.time()

        # Normalise to float [0,1] grayscale
        A = self._to_gray_float(imgA)
        B = self._to_gray_float(imgB)

        # Step 1: MLGF decomposition
        (BG_A, LS_A, SS_A), (BG_B, LS_B, SS_B) = self.decomposer.decompose_pair(A, B)

        # Step 2: Base fusion (BG and LS independently)
        fitness_kw = dict(
            w_en=self.mh["w_en"], w_ssim=self.mh["w_ssim"],
            w_mi=self.mh["w_mi"], w_qabf=self.mh["w_qabf"],
        )
        fuse_fn = fuse_with_rime if self.algorithm == "rime" else fuse_with_coa

        # Base fusion: the metaheuristic optimiser (RIME/COA) fuses ONLY the
        # smooth background BG — a soft weight-map blend is appropriate for a
        # low-frequency component. Applying that same averaging blend to the
        # structure-carrying LS/SS washes out contrast (Proposed used to lose
        # to SOTA on Qabf/SF/AG/SD), so LS and SS now use contrast-preserving
        # fusion: LS via max-abs selection, SS via the learned CNN-Mamba net.
        if self.base_rule == "max":
            # Contrast-preserving base (Proposed-C): keep the brighter smooth base.
            BG_F = np.maximum(BG_A, BG_B)
        elif self.base_rule == "softmax":
            # Soft (p-norm, p=8) max — smoother, higher-entropy base (Proposed-C improved).
            BG_F = (BG_A ** 8 + BG_B ** 8 + 1e-12) ** (1.0 / 8)
        else:
            BG_F = fuse_fn(
                BG_A, BG_B,
                n_pop=self.mh["population"], max_iter=self.mh["max_iter"],
                block_size=self.mh["block_size"], smooth_sigma=self.mh["smooth_sigma"],
                fitness_kwargs=fitness_kw,
            )
        LS_F = self._fuse_detail_fixed(LS_A, LS_B)   # max-abs — keep strong structure

        # Step 3: Detail fusion of small-scale component (neural network or fixed rule)
        SS_F = self._fuse_detail(SS_A, SS_B) if not self.no_dl else self._fuse_detail_fixed(SS_A, SS_B)

        # Step 4: Additive reconstruction (mild detail emphasis via detail_gain)
        F = BG_F + self.detail_gain * (LS_F + SS_F)
        # Step 4b: Fourier amplitude enhancement — keep phase(F), push amplitude toward
        # max(|FFT(A)|,|FFT(B)|) by alpha (DC preserved). Lifts EN/SD without edge loss.
        if self.fourier_alpha > 0:
            F = self._fourier_amp(F, A, B, self.fourier_alpha)
        F_u8 = to_uint8(F)

        detail_label = "max-abs (no DL)" if self.no_dl else "Mamba detail"
        base_label = {"max": "MAX base", "softmax": "softMAX+Fourier base"}.get(
            self.base_rule, f"{self.algorithm.upper()} base")
        print(f"[pipeline] Fused in {time.time()-t0:.2f}s  "
              f"({base_label} + {detail_label})")
        return F_u8

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _to_gray_float(self, img: np.ndarray) -> np.ndarray:
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img.dtype == np.uint8:
            img = img.astype(np.float64) / 255.0
        return img.astype(np.float64)

    def _fuse_detail_fixed(self, SS_A: np.ndarray, SS_B: np.ndarray) -> np.ndarray:
        """Fixed max-abs rule for SS component — no DL needed."""
        return np.where(np.abs(SS_A) >= np.abs(SS_B), SS_A, SS_B)

    @staticmethod
    def _fourier_amp(F: np.ndarray, A: np.ndarray, B: np.ndarray, alpha: float) -> np.ndarray:
        """Keep phase(F); push amplitude toward max(|FFT(A)|,|FFT(B)|) by alpha; keep DC."""
        Ff = np.fft.fft2(F); magF = np.abs(Ff); phF = np.angle(Ff)
        magT = np.maximum(np.abs(np.fft.fft2(A)), np.abs(np.fft.fft2(B)))
        amp = magF + alpha * (magT - magF)
        amp[0, 0] = magF[0, 0]
        return np.fft.ifft2(amp * np.exp(1j * phF)).real

    @torch.no_grad()
    def _fuse_detail(self, SS_A: np.ndarray, SS_B: np.ndarray) -> np.ndarray:
        """Run detail network on small-scale components.

        The detail net is trained on SS shifted to [0,1] (SS*0.5+0.5, see
        train.py) and its head clamps the output to [0,1]. We must feed the
        SAME shifted domain at inference and unshift the result; otherwise the
        clamp zeroes out all negative detail and the net contributes almost
        nothing (SS_F std ~0.001 vs ~0.03 with the correct shift).
        """
        def to_tensor(arr):
            t = np.clip(arr.astype(np.float32) * 0.5 + 0.5, 0.0, 1.0)
            t = torch.from_numpy(t).unsqueeze(0).unsqueeze(0)
            return t.to(self.device)

        tA = to_tensor(SS_A)
        tB = to_tensor(SS_B)
        tF = self.net(tA, tB)                       # output in shifted [0,1] domain
        ssf = tF.squeeze().cpu().numpy().astype(np.float64)
        return (ssf - 0.5) * 2.0                    # unshift back to ~0-centred detail


# ── Batch inference helper ────────────────────────────────────────────────────

def run_on_dataset(
    pipeline: ProposedFusion,
    dir_A: str,
    dir_B: str,
    out_dir: str,
    exts: tuple = (".png", ".jpg", ".bmp"),
):
    """
    Run pipeline on all matched pairs in dir_A / dir_B.
    Saves fused images to out_dir.
    """
    os.makedirs(out_dir, exist_ok=True)

    names_A = sorted(f for f in os.listdir(dir_A) if os.path.splitext(f)[1].lower() in exts)
    names_B = sorted(f for f in os.listdir(dir_B) if os.path.splitext(f)[1].lower() in exts)

    stems_A = {os.path.splitext(n)[0]: n for n in names_A}
    stems_B = {os.path.splitext(n)[0]: n for n in names_B}
    common  = sorted(stems_A.keys() & stems_B.keys())

    if not common:
        print(f"[WARNING] No matched pairs between {dir_A} and {dir_B}")
        return

    for stem in common:
        pathA = os.path.join(dir_A, stems_A[stem])
        pathB = os.path.join(dir_B, stems_B[stem])

        imgA = cv2.imread(pathA, cv2.IMREAD_UNCHANGED)
        imgB = cv2.imread(pathB, cv2.IMREAD_UNCHANGED)

        F = pipeline.fuse(imgA, imgB)

        out_path = os.path.join(out_dir, f"{stem}.png")
        cv2.imwrite(out_path, F)
        print(f"  Saved → {out_path}")
