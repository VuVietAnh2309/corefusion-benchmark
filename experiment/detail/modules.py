"""
Building blocks for the Hybrid Detail Fusion Network.

Four modules (sequential):
    1. SobelGatedCNN   — local edge-aware feature extraction
    2. CrossModalEdgeAttn — cross-modal attention gated by Sobel magnitude
    3. BiMamba4Way     — bidirectional Vision Mamba (4-way spatial scan)
    4. FreqEnhancedBlock (FEB) — parallel FFT high-band enhancement

Environment: conda mri5090  (Python 3.11 + torch 2.x cu128, RTX 5090 / sm_120)
The Mamba block is a pure-PyTorch selective-SSM (see mamba_torch.py); it runs
correctly on any device incl. Blackwell, where the old mamba_ssm CUDA kernel is
unavailable.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from experiment.detail.mamba_torch import SelectiveSSM


# ─────────────────────────────────────────────────────────────────────────────
#  1.  Sobel-Gated CNN stem
# ─────────────────────────────────────────────────────────────────────────────

class SobelGatedCNN(nn.Module):
    """
    Local feature extractor with fixed Sobel kernels to lock onto thin edges.

    Architecture:
        Branch a: standard 3×3 conv
        Branch b: Sobel ∂x, ∂y (fixed) → 3×3 conv
        Gate    : sigmoid(sobel_magnitude) × branch_b

    Input : (B, 2, H, W)   — concat(SS_A, SS_B)
    Output: (B, C, H, W)   — C = out_ch
    """

    def __init__(self, in_ch: int = 2, out_ch: int = 32):
        super().__init__()
        self.out_ch = out_ch

        # Branch a: standard convolution
        self.conv_std = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

        # Branch b: Sobel-filtered input → conv
        self.conv_sobel = nn.Sequential(
            nn.Conv2d(in_ch * 2, out_ch, 3, padding=1, bias=False),   # ∂x + ∂y per channel
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

        # Gate projection
        self.gate_proj = nn.Conv2d(in_ch, out_ch, 1, bias=False)

        # Fusion: a + gate * b
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

        self._register_sobel_kernels(in_ch)

    def _register_sobel_kernels(self, in_ch):
        """Register fixed Sobel kernels as non-learnable buffers."""
        kx = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        ky = torch.tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]], dtype=torch.float32)
        # shape: (in_ch, 1, 3, 3) — depthwise
        kx = kx.unsqueeze(0).unsqueeze(0).repeat(in_ch, 1, 1, 1)
        ky = ky.unsqueeze(0).unsqueeze(0).repeat(in_ch, 1, 1, 1)
        self.register_buffer("sobel_kx", kx)
        self.register_buffer("sobel_ky", ky)
        self.in_ch = in_ch

    def _apply_sobel(self, x):
        """Returns (B, 2*in_ch, H, W): [∂x, ∂y] per input channel."""
        gx = F.conv2d(x, self.sobel_kx, padding=1, groups=self.in_ch)
        gy = F.conv2d(x, self.sobel_ky, padding=1, groups=self.in_ch)
        return torch.cat([gx, gy], dim=1)

    def forward(self, x):
        # Branch a
        fa = self.conv_std(x)

        # Branch b (Sobel-filtered)
        x_sobel = self._apply_sobel(x)
        fb      = self.conv_sobel(x_sobel)

        # Gate from Sobel magnitude
        magnitude = (x_sobel[:, :self.in_ch] ** 2 + x_sobel[:, self.in_ch:] ** 2 + 1e-8).sqrt()
        gate      = torch.sigmoid(self.gate_proj(magnitude))

        # Fuse
        out = self.fuse(fa + gate * fb)
        return out


# ─────────────────────────────────────────────────────────────────────────────
#  2.  Cross-Modal Edge Attention
# ─────────────────────────────────────────────────────────────────────────────

class CrossModalEdgeAttn(nn.Module):
    """
    Cross-modal channel attention gated by Sobel edge magnitude.

    Uses SE-style channel attention (O(C²) not O(N²)) — memory efficient
    for high-resolution medical images (256×256).

    Spatial edge gate: Sobel magnitude → sigmoid → modulate output spatially.

    Input : (B, C, H, W)
    Output: (B, C, H, W)
    """

    def __init__(self, ch: int = 32, n_heads: int = 4, reduction: int = 4):
        super().__init__()

        # Channel attention (SE-block style)
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),            # (B, C, 1, 1)
            nn.Flatten(),                        # (B, C)
            nn.Linear(ch, ch // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(ch // reduction, ch),
            nn.Sigmoid(),
        )

        # Spatial edge gate from Sobel
        self.edge_gate = nn.Sequential(
            nn.Conv2d(ch, 1, 1, bias=False),
            nn.Sigmoid(),
        )

        # Sobel buffers for edge magnitude computation
        sobel_x = torch.tensor([[[[-1,0,1],[-2,0,2],[-1,0,1]]]], dtype=torch.float32)
        sobel_y = torch.tensor([[[[-1,-2,-1],[0,0,0],[1,2,1]]]], dtype=torch.float32)
        self.register_buffer("kx", sobel_x)
        self.register_buffer("ky", sobel_y)

        self.norm = nn.GroupNorm(4, ch)
        self.proj = nn.Conv2d(ch, ch, 1, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        shortcut = x

        # Channel attention weights
        ca = self.channel_attn(x).view(B, C, 1, 1)  # (B, C, 1, 1)

        # Sobel edge magnitude
        x_gray  = x.mean(dim=1, keepdim=True)       # (B, 1, H, W)
        gx = F.conv2d(x_gray, self.kx, padding=1)
        gy = F.conv2d(x_gray, self.ky, padding=1)
        edge_mag = (gx**2 + gy**2 + 1e-8).sqrt()     # +1e-8: prevents NaN gradient at 0

        # Spatial gate from learned projection + edge magnitude
        spatial_gate = self.edge_gate(x) * torch.sigmoid(edge_mag)  # (B, 1, H, W)

        # Apply attention
        out = self.proj(x * ca * spatial_gate)
        out = self.norm(out + shortcut)
        return out


# ─────────────────────────────────────────────────────────────────────────────
#  3.  Bidirectional Vision Mamba — 4-Way Scan
# ─────────────────────────────────────────────────────────────────────────────

# Pure-PyTorch Mamba (selective SSM). Drop-in replacement for the old
# mamba_ssm CUDA-kernel wrapper — same (d_model, d_state, d_conv, expand)
# constructor and (B, L, d_model) -> (B, L, d_model) forward contract.
# Runs correctly on CPU and on any CUDA arch (incl. RTX 5090 / sm_120).
MambaSSM = SelectiveSSM


class BiMamba4Way(nn.Module):
    """
    Bidirectional Vision Mamba with 4-way spatial scan.

    Scans: H-forward, H-reverse, W-forward, W-reverse.
    Outputs are summed and projected back.

    Input : (B, C, H, W)
    Output: (B, C, H, W)
    """

    def __init__(self, ch: int = 32, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(ch)

        self.ssm_h_fwd = MambaSSM(ch, d_state, d_conv, expand)
        self.ssm_h_bwd = MambaSSM(ch, d_state, d_conv, expand)
        self.ssm_w_fwd = MambaSSM(ch, d_state, d_conv, expand)
        self.ssm_w_bwd = MambaSSM(ch, d_state, d_conv, expand)

        self.proj = nn.Sequential(
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
        )

    def forward(self, x):
        B, C, H, W = x.shape
        shortcut = x

        # Flatten to (B, H*W, C) for sequence processing
        x_flat = rearrange(x, 'b c h w -> b (h w) c')
        x_flat = self.norm(x_flat)

        # 4 scan directions
        # H-forward : left-to-right row scan
        h_fwd = self.ssm_h_fwd(x_flat)

        # H-reverse : right-to-left
        h_bwd = self.ssm_h_bwd(x_flat.flip(1)).flip(1)

        # W-forward : column scan (transpose H↔W before scanning)
        x_T   = rearrange(x, 'b c h w -> b (w h) c')   # columns as sequence
        x_T   = self.norm(x_T)
        w_fwd = self.ssm_w_fwd(x_T)
        w_fwd = rearrange(w_fwd, 'b (w h) c -> b (h w) c', h=H, w=W)

        # W-reverse
        w_bwd = self.ssm_w_bwd(x_T.flip(1)).flip(1)
        w_bwd = rearrange(w_bwd, 'b (w h) c -> b (h w) c', h=H, w=W)

        # Aggregate
        out = h_fwd + h_bwd + w_fwd + w_bwd   # (B, H*W, C)
        out = rearrange(out, 'b (h w) c -> b c h w', h=H, w=W)
        out = self.proj(out)

        return out + shortcut


# ─────────────────────────────────────────────────────────────────────────────
#  4.  Frequency-Enhanced Block (FEB)
# ─────────────────────────────────────────────────────────────────────────────

class FreqEnhancedBlock(nn.Module):
    """
    High-frequency enhancement using Laplacian-style high-pass filter.

    Replaces FFT (incompatible with torch 1.13 cuFFT) with conv-based
    high-pass extraction: HF = x - AvgPool(x), then enhance and merge.

    Spatial path : 3×3 conv
    High-freq path: x - smooth(x) → 1×1 conv → scale & add
    Outputs are fused and projected.

    Input : (B, C, H, W)
    Output: (B, C, H, W)
    """

    def __init__(self, ch: int = 32, freq_ratio: float = 0.5):
        super().__init__()

        # Spatial path
        self.spatial = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
        )

        # High-pass: learned refinement on residual (x - smooth)
        self.hp_conv = nn.Sequential(
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
        )

        # Learnable scale for high-freq branch
        self.hp_scale = nn.Parameter(torch.ones(1, ch, 1, 1) * 0.5)

        self.fuse = nn.Sequential(
            nn.Conv2d(ch, ch, 1, bias=False),
            nn.BatchNorm2d(ch),
            nn.GELU(),
        )

    def forward(self, x):
        # Spatial path
        sp = self.spatial(x)

        # High-frequency path: high-pass = x - AvgPool(x, k=7)
        smooth  = F.avg_pool2d(x, kernel_size=7, stride=1, padding=3)
        hf      = x - smooth                              # residual = high-freq
        hf_feat = self.hp_conv(hf) * torch.sigmoid(self.hp_scale)

        return self.fuse(sp + hf_feat) + x
