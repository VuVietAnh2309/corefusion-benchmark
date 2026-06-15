"""
Hybrid unsupervised loss for DetailFusionNet.

L = w_grad * L_grad  +  w_ssim * L_MS-SSIM  +  w_l1 * L_L1
  + w_freq * L_freq  +  w_edge * L_edge
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-8  # prevents sqrt(0) and div-by-zero NaN


# ── Gradient loss ─────────────────────────────────────────────────────────────

class GradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[[[-1,0,1],[-2,0,2],[-1,0,1]]]], dtype=torch.float32)
        ky = torch.tensor([[[[-1,-2,-1],[0,0,0],[1,2,1]]]], dtype=torch.float32)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _grad(self, x):
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return (gx**2 + gy**2 + EPS).sqrt()   # +EPS: prevents NaN gradient at 0

    def forward(self, F_img, A, B):
        gF = self._grad(F_img)
        gA = self._grad(A)
        gB = self._grad(B)
        return F.l1_loss(gF, torch.max(gA, gB))


# ── MS-SSIM loss ──────────────────────────────────────────────────────────────

class MSSIMLoss(nn.Module):
    """Simple single-scale SSIM loss (stable, no NaN)."""

    def __init__(self, scales: int = 3):
        super().__init__()
        self.scales = scales

    def _ssim(self, x, y):
        C1, C2 = (0.01)**2, (0.03)**2
        # Use AvgPool as fast approximation for local means
        mu_x  = F.avg_pool2d(x, 7, stride=1, padding=3)
        mu_y  = F.avg_pool2d(y, 7, stride=1, padding=3)
        mu_xx = F.avg_pool2d(x*x, 7, stride=1, padding=3)
        mu_yy = F.avg_pool2d(y*y, 7, stride=1, padding=3)
        mu_xy = F.avg_pool2d(x*y, 7, stride=1, padding=3)

        sig_x  = (mu_xx - mu_x**2).clamp(min=0)
        sig_y  = (mu_yy - mu_y**2).clamp(min=0)
        sig_xy = mu_xy - mu_x * mu_y

        num = (2*mu_x*mu_y + C1) * (2*sig_xy + C2)
        den = (mu_x**2 + mu_y**2 + C1) * (sig_x + sig_y + C2)
        return (1.0 - (num / (den + EPS))).mean()

    def forward(self, F_img, A, B):
        loss = 0.0
        f, a, b = F_img, A, B
        for s in range(self.scales):
            loss += 0.5 * (self._ssim(f, a) + self._ssim(f, b))
            if s < self.scales - 1:
                f = F.avg_pool2d(f, 2)
                a = F.avg_pool2d(a, 2)
                b = F.avg_pool2d(b, 2)
        return loss / self.scales


# ── Frequency (high-pass) loss ────────────────────────────────────────────────

class FreqLoss(nn.Module):
    """HF consistency: HF(F) ≈ max(|HF(A)|, |HF(B)|). No FFT — conv-based."""

    def _hp(self, x):
        return x - F.avg_pool2d(x, 7, stride=1, padding=3)

    def forward(self, F_img, A, B):
        hF = self._hp(F_img)
        hA = self._hp(A).abs()
        hB = self._hp(B).abs()
        return F.l1_loss(hF.abs(), torch.max(hA, hB))


# ── Edge-consistency loss ─────────────────────────────────────────────────────

class EdgeConsistencyLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[[[-1,0,1],[-2,0,2],[-1,0,1]]]], dtype=torch.float32)
        ky = torch.tensor([[[[-1,-2,-1],[0,0,0],[1,2,1]]]], dtype=torch.float32)
        self.register_buffer("kx", kx)
        self.register_buffer("ky", ky)

    def _edge(self, x):
        gx = F.conv2d(x, self.kx, padding=1)
        gy = F.conv2d(x, self.ky, padding=1)
        return (gx**2 + gy**2 + EPS).sqrt()

    def forward(self, F_img, A, B):
        return F.l1_loss(self._edge(F_img), torch.max(self._edge(A), self._edge(B)))


# ── Combined loss ─────────────────────────────────────────────────────────────

class DetailLoss(nn.Module):
    def __init__(self, w_grad=10.0, w_ssim=1.0, w_l1=1.0, w_freq=0.5, w_edge=0.1):
        super().__init__()
        self.w_grad  = w_grad
        self.w_ssim  = w_ssim
        self.w_l1    = w_l1
        self.w_freq  = w_freq
        self.w_edge  = w_edge
        self.L_grad  = GradientLoss()
        self.L_ssim  = MSSIMLoss()
        self.L_freq  = FreqLoss()
        self.L_edge  = EdgeConsistencyLoss()

    def forward(self, F_img, A, B):
        l_grad = self.L_grad(F_img, A, B)
        l_ssim = self.L_ssim(F_img, A, B)
        l_l1   = 0.5 * (F.l1_loss(F_img, A) + F.l1_loss(F_img, B))
        l_freq = self.L_freq(F_img, A, B)
        l_edge = self.L_edge(F_img, A, B)

        total = (self.w_grad * l_grad + self.w_ssim * l_ssim
                 + self.w_l1 * l_l1 + self.w_freq * l_freq
                 + self.w_edge * l_edge)

        return total, {
            "grad": l_grad.item(), "ssim": l_ssim.item(),
            "l1": l_l1.item(), "freq": l_freq.item(), "edge": l_edge.item(),
        }


def build_loss(cfg=None):
    from experiment.config import TRAIN
    c = cfg or TRAIN
    return DetailLoss(w_grad=c["w_grad"], w_ssim=c["w_ssim"], w_l1=c["w_l1"],
                      w_freq=c["w_freq"], w_edge=c["w_edge"])
