"""
Pure-PyTorch Mamba (selective state-space) block — no CUDA kernel required.

Why this exists
---------------
The original detail net used `mamba_ssm.Mamba`, whose fused CUDA kernel only
ships for older GPU architectures (≤ sm_86) in the legacy `mri` env. On the
RTX 5090 (Blackwell, sm_120) that kernel is unavailable, and the old
torch-1.13 build silently returns zeros. This module re-implements the exact
selective-scan math (Mamba / S6) with plain PyTorch ops, so it runs correctly
and deterministically on ANY device — CPU or any CUDA arch including Blackwell.

Efficiency
----------
The Vision-Mamba scan length is L = H*W (up to 65536 for a 256×256 image). A
per-step Python loop is far too slow (~5.7 s / train-step). We instead use a
fully-parallel HILLIS–STEELE inclusive scan of the first-order linear
recurrence  h_t = a_t · h_{t-1} + b_t : only ceil(log2 L) ≈ 14 vectorised
tensor ops per scan direction (no per-timestep Python loop). The scan operates
directly on a_t = deltaA ∈ (0,1), so it is numerically stable (no log-domain
overflow). Training memory is kept in budget via gradient checkpointing of the
scan (the 14 intermediates are recomputed in backward instead of stored).

Interface matches the old wrapper: forward takes (B, L, d_model) → (B, L, d_model).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.utils.checkpoint import checkpoint


def _selective_scan_naive(u, delta, A, B, C, D):
    """Reference O(L) sequential scan — correctness oracle, slow. Used by self-test.

    u, delta : (b, l, d)   |   A : (d, n)   |   B, C : (b, l, n)   |   D : (d,)
    returns y: (b, l, d)
    """
    b, l, d = u.shape
    n = A.shape[1]
    deltaA = torch.exp(torch.einsum('bld,dn->bldn', delta, A))      # (b,l,d,n)
    deltaB_u = torch.einsum('bld,bln,bld->bldn', delta, B, u)       # (b,l,d,n)
    h = u.new_zeros((b, d, n))
    ys = []
    for i in range(l):
        h = deltaA[:, i] * h + deltaB_u[:, i]
        ys.append(torch.einsum('bdn,bn->bd', h, C[:, i]))
    y = torch.stack(ys, dim=1)
    return y + u * D


def _hillis_steele_scan(deltaA, deltaB_u):
    """Inclusive parallel scan of  h_t = deltaA_t * h_{t-1} + deltaB_u_t.

    deltaA, deltaB_u : (b, l, d, n)  -> returns h : (b, l, d, n)
    ceil(log2 l) vectorised steps; combine op for linear-recurrence segments is
    (A_L,H_L)∘(A_R,H_R) = (A_R·A_L,  A_R·H_L + H_R). Identity left-segment is
    (A=1,H=0), supplied by front-padding so positions t<offset stay unchanged.
    """
    l = deltaA.shape[1]
    A = deltaA
    H = deltaB_u
    shift = 1
    while shift < l:
        A_prev = F.pad(A, (0, 0, 0, 0, shift, 0), value=1.0)[:, :l]   # A_{t-shift}, front=identity
        H_prev = F.pad(H, (0, 0, 0, 0, shift, 0), value=0.0)[:, :l]   # H_{t-shift}, front=0
        H = A * H_prev + H
        A = A * A_prev
        shift *= 2
    return H


def _selective_scan_parallel(u, delta, A, B, C, D):
    """Selective scan via the parallel Hillis–Steele scan. Same result as the
    naive version. u,delta:(b,l,d); A:(d,n); B,C:(b,l,n); D:(d,)."""
    deltaA   = torch.exp(torch.einsum('bld,dn->bldn', delta, A))    # (b,l,d,n) ∈ (0,1)
    deltaB_u = torch.einsum('bld,bln,bld->bldn', delta, B, u)       # (b,l,d,n)
    h = _hillis_steele_scan(deltaA, deltaB_u)                       # (b,l,d,n)
    y = torch.einsum('bldn,bln->bld', h, C)                        # (b,l,d)
    return y + u * D


class SelectiveSSM(nn.Module):
    """Pure-PyTorch Mamba block. Drop-in for the old `MambaSSM` wrapper.

    Same constructor signature (d_model, d_state, d_conv, expand) and same
    (B, L, d_model) → (B, L, d_model) forward contract.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner, kernel_size=d_conv,
            groups=self.d_inner, padding=d_conv - 1, bias=True,
        )
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))      # (d_inner, d_state)
        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        # x: (B, L, d_model)
        b, l, _ = x.shape
        xz = self.in_proj(x)                          # (b, l, 2*d_inner)
        xin, z = xz.chunk(2, dim=-1)                  # each (b, l, d_inner)

        # Causal depthwise conv over the sequence
        xin = rearrange(xin, 'b l d -> b d l')
        xin = self.conv1d(xin)[..., :l]
        xin = rearrange(xin, 'b d l -> b l d')
        xin = F.silu(xin)

        A = -torch.exp(self.A_log.float())            # (d_inner, n)
        D = self.D.float()
        x_dbl = self.x_proj(xin)                      # (b, l, dt_rank + 2n)
        delta, B, C = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = F.softplus(self.dt_proj(delta))       # (b, l, d_inner)

        # Checkpoint the memory-heavy scan during training (recompute in backward)
        if self.training and torch.is_grad_enabled():
            y = checkpoint(_selective_scan_parallel, xin, delta, A, B, C, D,
                           use_reentrant=False)
        else:
            y = _selective_scan_parallel(xin, delta, A, B, C, D)

        y = y * F.silu(z)
        return self.out_proj(y)


def _selftest():
    """Validate parallel scan == naive scan, and that the full block runs/trains."""
    torch.manual_seed(0)
    # non-power-of-2 length on purpose; a_t spanning a wide range incl. tiny values
    b, l, d, n = 2, 1000, 6, 4
    u = torch.randn(b, l, d)
    delta = F.softplus(torch.randn(b, l, d))
    A = -torch.exp(torch.randn(d, n))
    B = torch.randn(b, l, n)
    C = torch.randn(b, l, n)
    D = torch.randn(d)
    y_naive = _selective_scan_naive(u, delta, A, B, C, D)
    y_par = _selective_scan_parallel(u, delta, A, B, C, D)
    err = (y_naive - y_par).abs().max().item()
    print(f"[selftest] parallel-vs-naive max abs err = {err:.3e}")
    assert err < 1e-3, "parallel scan diverges from naive reference!"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    blk = SelectiveSSM(d_model=32).to(dev).train()
    xin = torch.randn(2, 128 * 128, 32, device=dev, requires_grad=True)
    out = blk(xin)
    out.float().pow(2).mean().backward()
    finite = torch.isfinite(out).all().item() and (out.abs().sum().item() > 0)
    print(f"[selftest] block out={tuple(out.shape)} finite&nonzero={finite} "
          f"grad_ok={xin.grad is not None and torch.isfinite(xin.grad).all().item()} dev={dev}")
    assert finite, "block produced zero/NaN output!"
    print("[selftest] PASS")


if __name__ == "__main__":
    _selftest()
