"""
DetailFusionNet — Hybrid CNN-Mamba network for Small-Scale component fusion.

Architecture (sequential):
    Input: concat(SS_A, SS_B)  shape (B, 2, H, W)
      ↓
    SobelGatedCNN       — local edge-aware features
      ↓
    CrossModalEdgeAttn  — cross-modal attention at edge pixels
      ↓
    BiMamba4Way         — global context via 4-way SSM scan
      ↓
    FreqEnhancedBlock   — frequency-domain high-band boost
      ↓
    Fusion head (1×1 conv) → residual add
      ↓
    Output: SS_F  shape (B, 1, H, W)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiment.detail.modules import (
    SobelGatedCNN,
    CrossModalEdgeAttn,
    BiMamba4Way,
    FreqEnhancedBlock,
)


class DetailFusionNet(nn.Module):
    """
    Parameters (all from config.NET):
        in_ch        : 2  (concat SS_A + SS_B)
        base_ch      : feature channels
        mamba_*      : Mamba SSM hyper-params
        freq_ratio   : FEB high-pass ratio
    """

    def __init__(
        self,
        in_ch: int = 2,
        base_ch: int = 32,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        freq_ratio: float = 0.5,
        use_attn: bool = True,
        use_mamba: bool = True,
        use_feb: bool = True,
    ):
        super().__init__()

        # Ablation switches (RQ3 — Experiment C). Disabled modules are dropped
        # entirely (not Identity) so each variant's state_dict matches its arch.
        self.use_attn  = use_attn
        self.use_mamba = use_mamba
        self.use_feb   = use_feb

        self.stem = SobelGatedCNN(in_ch=in_ch, out_ch=base_ch)

        self.edge_attn = CrossModalEdgeAttn(ch=base_ch, n_heads=4) if use_attn else None

        self.mamba = BiMamba4Way(
            ch=base_ch,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
        ) if use_mamba else None

        self.feb = FreqEnhancedBlock(ch=base_ch, freq_ratio=freq_ratio) if use_feb else None

        # Fusion head: project to single-channel output + residual
        self.head = nn.Sequential(
            nn.Conv2d(base_ch, base_ch // 2, 3, padding=1, bias=False),
            nn.GELU(),
            nn.Conv2d(base_ch // 2, 1, 1, bias=False),
            nn.Tanh(),   # output in [-1, 1] → residual
        )

        # Weighted average shortcut: learnable per-modality weight
        self.alpha = nn.Parameter(torch.tensor(0.5))

    def forward(self, SS_A: torch.Tensor, SS_B: torch.Tensor) -> torch.Tensor:
        """
        SS_A, SS_B : (B, 1, H, W)  float, normalised
        Returns SS_F : (B, 1, H, W)
        """
        # Baseline: weighted average (residual is added on top)
        alpha = torch.sigmoid(self.alpha)
        baseline = alpha * SS_A + (1 - alpha) * SS_B   # (B, 1, H, W)

        # Concat for joint processing
        x = torch.cat([SS_A, SS_B], dim=1)             # (B, 2, H, W)

        # Feature extraction pipeline
        x = self.stem(x)                              # (B, base_ch, H, W)
        if self.edge_attn is not None: x = self.edge_attn(x)
        if self.mamba    is not None: x = self.mamba(x)
        if self.feb      is not None: x = self.feb(x)

        # Residual fusion
        residual = self.head(x)  # (B, 1, H, W)  in [-1,1]
        return torch.clamp(baseline + 0.1 * residual, 0.0, 1.0)


def build_net(cfg: dict = None, use_attn: bool = True,
              use_mamba: bool = True, use_feb: bool = True) -> DetailFusionNet:
    """Build network from config dict (or default).

    use_attn/use_mamba/use_feb toggle modules for RQ3 ablation variants.
    """
    from experiment.config import NET
    c = cfg or NET
    return DetailFusionNet(
        in_ch=c["in_ch"],
        base_ch=c["base_ch"],
        mamba_d_state=c["mamba_d_state"],
        mamba_d_conv=c["mamba_d_conv"],
        mamba_expand=c["mamba_expand"],
        freq_ratio=c["freq_ratio"],
        use_attn=use_attn,
        use_mamba=use_mamba,
        use_feb=use_feb,
    )


# Ablation variant → module-enable flags (RQ3, Experiment C)
VARIANTS = {
    "full":           dict(use_attn=True,  use_mamba=True,  use_feb=True),   # C4
    "c2_sobel":       dict(use_attn=False, use_mamba=False, use_feb=False),  # C2: SobelCNN only
    "c3_sobel_mamba": dict(use_attn=False, use_mamba=True,  use_feb=False),  # C3: SobelCNN + BiMamba
}
