"""
Hướng B — Learned information-oriented BASE fusion module (Mamba frozen).

Idea: the info/MI weakness lives in the BG (base) fusion, not the detail net (RQ2b).
We learn a small module b_phi(BG_A, BG_B) -> BG_F that maximizes a differentiable
MI surrogate + contrast (SD) + entropy, while:
  * operating ONLY on the smooth backgrounds -> output stays smooth -> the edge group
    (SF/AG/Qabf, which comes from the FIXED LS+SS detail) is protected by construction;
  * an explicit gradient-anchor term keeps |grad F| close to the proven soft-max baseline
    (extra safety against the failure mode of the earlier naive learned base).

Mamba detail net + LS max-abs are FROZEN. Only the base module trains.

Run:  CUDA_VISIBLE_DEVICES=0 python experiment/exp_learned_base.py --epochs 25
Eval is automatic at the end (10-metric z-rank on the 3 test sets vs the pool).
"""
import os, sys, time, argparse, json
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import metric_std as M
from experiment.config import MLGF as C, DATASETS, CKPT_DIR
from experiment.decomp.mlgf import MLGFDecomposer, to_uint8
from experiment.detail.network import build_net, VARIANTS
from experiment.eval_std import _viff, _cc

DEV = "cuda" if torch.cuda.is_available() else "cpu"
BITS = 1.0 / np.log(2)
COLS = ['EN','SD','SF','AG','MI','VIF','Qabf','SCD','CC','PSNR']
GAIN = 1.15
dec = MLGFDecomposer(r_large=C['r_large'], r_medium=C['r_medium'], eps=C['eps'])


# ── frozen detail net ──────────────────────────────────────────────────────
det_net = build_net(**VARIANTS['full']).to(DEV).eval()
_st = torch.load(os.path.join(CKPT_DIR, 'detail_full_best.pth'), map_location=DEV)
det_net.load_state_dict(_st.get('model', _st))
for p in det_net.parameters():
    p.requires_grad_(False)

@torch.no_grad()
def ss_fuse(ssa, ssb):
    """Frozen Mamba detail fusion (torch tensors (B,1,H,W) ~0-centered) -> (B,1,H,W)."""
    ta = (ssa * 0.5 + 0.5).clamp(0, 1)
    tb = (ssb * 0.5 + 0.5).clamp(0, 1)
    out = det_net(ta, tb)
    return (out - 0.5) * 2.0


# ── learned base module (tiny) ─────────────────────────────────────────────
class BaseFusionNet(nn.Module):
    """Per-pixel soft selection over the two smooth backgrounds (+ bounded residual).
    Output stays smooth (it is a convex-ish combination of smooth inputs), so it cannot
    inject edges -> SF/AG protected. The residual is bounded small for contrast tuning."""
    def __init__(self, ch=24):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(2, ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(inplace=True),
        )
        self.w_head = nn.Conv2d(ch, 1, 1)
        self.r_head = nn.Conv2d(ch, 1, 1)

    def forward(self, bgA, bgB):
        h = self.body(torch.cat([bgA, bgB], dim=1))
        w = torch.sigmoid(self.w_head(h))                 # per-pixel selection 0..1
        r = 0.1 * torch.tanh(self.r_head(h))              # bounded brightness residual
        return (w * bgA + (1 - w) * bgB + r).clamp(0, 1)


# ── differentiable losses ──────────────────────────────────────────────────
def soft_hist_mi(f, x, bins=32, sigma=0.07):
    """Differentiable mutual information surrogate between f and x (B,1,H,W in [0,1])."""
    centers = torch.linspace(0, 1, bins, device=f.device).view(1, bins, 1)
    ff = f.flatten(1).unsqueeze(1)                        # (B,1,N)
    xx = x.flatten(1).unsqueeze(1)
    Kf = torch.exp(-0.5 * ((ff - centers) / sigma) ** 2)  # (B,bins,N)
    Kx = torch.exp(-0.5 * ((xx - centers) / sigma) ** 2)
    Kf = Kf / (Kf.sum(1, keepdim=True) + 1e-8)
    Kx = Kx / (Kx.sum(1, keepdim=True) + 1e-8)
    N = ff.shape[-1]
    pf = Kf.mean(-1); px = Kx.mean(-1)                    # (B,bins)
    pj = torch.bmm(Kf, Kx.transpose(1, 2)) / N            # (B,bins,bins) soft joint
    pj = pj + 1e-8
    mi = (pj * (torch.log(pj) - torch.log(pf.unsqueeze(2) + 1e-8)
                - torch.log(px.unsqueeze(1) + 1e-8))).sum((1, 2))
    return mi.mean()

def soft_entropy(f, bins=32, sigma=0.07):
    centers = torch.linspace(0, 1, bins, device=f.device).view(1, bins, 1)
    ff = f.flatten(1).unsqueeze(1)
    K = torch.exp(-0.5 * ((ff - centers) / sigma) ** 2)
    K = K / (K.sum(1, keepdim=True) + 1e-8)
    p = K.mean(-1) + 1e-8
    return (-(p * torch.log(p)).sum(1)).mean()

def grad_mag(x):
    gx = x[..., :, 1:] - x[..., :, :-1]
    gy = x[..., 1:, :] - x[..., :-1, :]
    return gx.abs().mean() + gy.abs().mean()


# ── dataset: decompose full image, return all six layers (crop) ────────────
class BaseDataset(torch.utils.data.Dataset):
    def __init__(self, patch=128):
        self.patch = patch; self.items = []
        for name in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
            p = DATASETS[name]['train']
            A, B = p['A'], p['B']
            fa = sorted(f for f in os.listdir(A) if f.lower().endswith(('.png', '.jpg', '.bmp')))
            sb = {os.path.splitext(f)[0] for f in os.listdir(B)}
            for f in fa:
                if os.path.splitext(f)[0] in sb:
                    self.items.append((os.path.join(A, f),
                                       os.path.join(B, os.path.splitext(f)[0] + os.path.splitext(f)[1])))
    def __len__(self): return len(self.items)
    def _gray(self, p):
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im.ndim == 3: im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return im.astype(np.float64) / 255.0
    def __getitem__(self, i):
        pa, pb = self.items[i]
        a, b = self._gray(pa), self._gray(pb)
        if a.shape != b.shape: b = cv2.resize(b, (a.shape[1], a.shape[0]))
        (bgA, lsA, ssA), (bgB, lsB, ssB) = dec.decompose_pair(a, b)
        ps = self.patch; H, W = a.shape
        if H < ps or W < ps:
            def rs(x): return cv2.resize(x, (max(ps, W), max(ps, H)))
            a, b, bgA, lsA, ssA, bgB, lsB, ssB = map(rs, [a, b, bgA, lsA, ssA, bgB, lsB, ssB]); H, W = a.shape
        top = np.random.randint(0, H - ps + 1); left = np.random.randint(0, W - ps + 1)
        sl = (slice(top, top + ps), slice(left, left + ps))
        st = lambda x: torch.from_numpy(x[sl].copy()).float().unsqueeze(0)
        return dict(A=st(a), B=st(b), BG_A=st(bgA), BG_B=st(bgB),
                    LS_A=st(lsA), LS_B=st(lsB), SS_A=st(ssA), SS_B=st(ssB))


def reconstruct(base, batch, fourier=False):
    """F = BG_F(learned) + g*(LS maxabs + SS frozen).  Returns F in [0,1] (B,1,H,W)."""
    bgA, bgB = batch['BG_A'].to(DEV), batch['BG_B'].to(DEV)
    lsA, lsB = batch['LS_A'].to(DEV), batch['LS_B'].to(DEV)
    ssA, ssB = batch['SS_A'].to(DEV), batch['SS_B'].to(DEV)
    BG_F = base(bgA, bgB)
    LS_F = torch.where(lsA.abs() >= lsB.abs(), lsA, lsB)         # fixed
    SS_F = ss_fuse(ssA, ssB)                                     # frozen
    F0 = (BG_F + GAIN * (LS_F + SS_F)).clamp(0, 1)
    return F0, bgA, bgB


# ── train ───────────────────────────────────────────────────────────────────
def train(args):
    ds = BaseDataset(patch=128)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True,
                                     num_workers=4, drop_last=True)
    print(f"[train] {len(ds)} pairs, {len(dl)} batches/epoch")
    base = BaseFusionNet().to(DEV)
    nparam = sum(p.numel() for p in base.parameters())
    print(f"[train] base module params: {nparam:,}")
    opt = torch.optim.Adam(base.parameters(), lr=args.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    for ep in range(1, args.epochs + 1):
        base.train(); t0 = time.time(); tot = 0.0; comp = None
        for batch in dl:
            opt.zero_grad()
            F0, bgA, bgB = reconstruct(base, batch)
            A = batch['A'].to(DEV); B = batch['B'].to(DEV)
            # reference (soft-max base + same detail), detached -> anchor edges/structure
            with torch.no_grad():
                BG_ref = (bgA ** 8 + bgB ** 8 + 1e-12) ** (1.0 / 8)
                lsA, lsB = batch['LS_A'].to(DEV), batch['LS_B'].to(DEV)
                LS_F = torch.where(lsA.abs() >= lsB.abs(), lsA, lsB)
                SS_F = ss_fuse(batch['SS_A'].to(DEV), batch['SS_B'].to(DEV))
                F_ref = (BG_ref + GAIN * (LS_F + SS_F)).clamp(0, 1)
            mi = soft_hist_mi(F0, A) + soft_hist_mi(F0, B)
            en = soft_entropy(F0)
            sd = F0.flatten(1).std(1).mean()
            anchor = (grad_mag(F0) - grad_mag(F_ref)).abs()      # keep edges ~ baseline
            l1 = 0.5 * ((F0 - A).abs().mean() + (F0 - B).abs().mean())  # source fidelity -> PSNR
            loss = -(args.w_mi * mi + args.w_en * en + args.w_sd * sd) + args.w_anchor * anchor + args.w_l1 * l1
            loss.backward(); opt.step()
            tot += loss.item()
            c = dict(mi=mi.item(), en=en.item(), sd=sd.item(), anc=anchor.item(), l1=l1.item())
            comp = c if comp is None else {k: comp[k] + c[k] for k in c}
        sch.step(); nb = len(dl)
        print(f"  ep{ep:02d} loss={tot/nb:+.4f}  mi={comp['mi']/nb:.3f} en={comp['en']/nb:.3f} "
              f"sd={comp['sd']/nb:.3f} l1={comp['l1']/nb:.4f} anchor={comp['anc']/nb:.4f}  ({time.time()-t0:.1f}s)")
    os.makedirs(CKPT_DIR, exist_ok=True)
    path = os.path.join(CKPT_DIR, getattr(args, 'save', 'base_learned.pth'))
    torch.save({'model': base.state_dict()}, path)
    print(f"[train] saved -> {path}")
    return base


# ── eval: 10-metric z-rank on the 3 test sets ──────────────────────────────
@torch.no_grad()
def evaluate(base, fourier_alpha=0.0):
    base.eval()
    ext = json.load(open(os.path.join(os.path.dirname(__file__), 'results/rq4_metrics_extended.json')))
    def gfl(p):
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im.ndim == 3: im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        return im.astype(np.float64) / 255.0
    out = {}
    for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
        A_DIR, B_DIR = DATASETS[ds]['test']['A'], DATASETS[ds]['test']['B']
        files = sorted(f for f in os.listdir(A_DIR)
                       if f.lower().endswith(('.png', '.jpg', '.bmp')) and os.path.isfile(os.path.join(B_DIR, f)))
        acc = {k: [] for k in COLS}
        for fn in files:
            a, b = gfl(os.path.join(A_DIR, fn)), gfl(os.path.join(B_DIR, fn))
            if a.shape != b.shape: continue
            (bgA, lsA, ssA), (bgB, lsB, ssB) = dec.decompose_pair(a, b)
            tb = lambda x: torch.from_numpy(x).float().unsqueeze(0).unsqueeze(0).to(DEV)
            BG_F = base(tb(bgA), tb(bgB)).squeeze().cpu().numpy().astype(np.float64)
            LS_F = np.where(np.abs(lsA) >= np.abs(lsB), lsA, lsB)
            ssf = ss_fuse(tb(ssA), tb(ssB)).squeeze().cpu().numpy().astype(np.float64)
            Fsp = BG_F + GAIN * (LS_F + ssf)
            if fourier_alpha > 0:
                Ff = np.fft.fft2(Fsp); magF = np.abs(Ff); phF = np.angle(Ff)
                magT = np.maximum(np.abs(np.fft.fft2(a)), np.abs(np.fft.fft2(b)))
                amp = magF + fourier_alpha * (magT - magF); amp[0, 0] = magF[0, 0]
                Fsp = np.fft.ifft2(amp * np.exp(1j * phF)).real
            F8 = to_uint8(Fsp); A8, B8 = to_uint8(a), to_uint8(b)
            af, bf, ff = A8.astype(np.float64), B8.astype(np.float64), F8.astype(np.float64)
            m = dict(EN=M.entropy(ff), SD=M.variance(ff), SF=M.spatial_frequency(ff),
                     AG=M.average_gradient(ff), MI=M.mutual_information(af, bf, ff) * BITS,
                     VIF=_viff(af, ff) + _viff(bf, ff), Qabf=M.qg_petrovic(af, bf, ff),
                     SCD=M.scd(af, bf, ff), CC=_cc(af, bf, ff), PSNR=M.psnr(af, bf, ff))
            for k, v in m.items(): acc[k].append(v)
        cv = {k: float(np.mean(acc[k])) for k in COLS}
        d = dict(ext[ds]); d['Proposed-C'] = cv
        models = list(d.keys()); X = np.array([[d[mm][k] for k in COLS] for mm in models])
        Z = (X - X.mean(0)) / (X.std(0) + 1e-12); sc = Z.mean(1); order = np.argsort(-sc)
        rk = {models[order[i]]: i + 1 for i in range(len(order))}
        prm = {}
        for k in COLS:
            vals = np.array([d[mm][k] for mm in models]); o = np.argsort(-vals)
            prm[k] = {models[o[i]]: i + 1 for i in range(len(o))}
        n = len(models)
        tag = f"alpha={fourier_alpha}"
        print(f"  [{ds:10s} {tag}] z-rank #{rk['Proposed-C']}/{n} "
              f"(z{sc[models.index('Proposed-C')]:+.3f})  EN#{prm['EN']['Proposed-C']} "
              f"SD#{prm['SD']['Proposed-C']} SCD#{prm['SCD']['Proposed-C']} AG#{prm['AG']['Proposed-C']} "
              f"SF#{prm['SF']['Proposed-C']} MI#{prm['MI']['Proposed-C']} "
              f"PSNR#{prm['PSNR']['Proposed-C']}(={cv['PSNR']:.1f})")
        out[ds] = (rk['Proposed-C'], n)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--w_mi', type=float, default=1.0)
    ap.add_argument('--w_en', type=float, default=0.3)
    ap.add_argument('--w_sd', type=float, default=0.5)
    ap.add_argument('--w_anchor', type=float, default=2.0)
    ap.add_argument('--w_l1', type=float, default=0.0, help='source-fidelity weight (raises PSNR)')
    ap.add_argument('--save', type=str, default='base_learned.pth')
    args = ap.parse_args()
    base = train(args)
    print("\n=== EVAL (current Proposed-C baseline = #7/#13/#9) ===")
    print("-- learned base, NO Fourier --")
    evaluate(base, fourier_alpha=0.0)
    print("-- learned base + Fourier (alpha=0.25) --")
    evaluate(base, fourier_alpha=0.25)
