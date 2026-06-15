"""
Develop Proposed-C (no training): search a better operating point than (max base,
g=1.15). We reuse the frozen detail (LS max-abs + Mamba SS) and vary only the BASE
rule + detail gain + final reconstruction, then score each variant by its z-rank
in the real 33/33/31 pool (MI in bits). Goal: beat Proposed-C #10/#17/#11.

Variants:
  g1.00..g1.25 : base=max, gain g, clip recon           (re-optimise the gain knob)
  blend05/10   : base=(1-w)*max + w*mean, g=1.15         (tiny info blend -> MI/EN?)
  pnorm8       : base = p-norm(BG_A,BG_B) (smooth max)   (preserve a bit more joint info)
  robust110    : base=max, g=1.10, robust percentile recon (avoid clip -> keep detail)

Run: CUDA_VISIBLE_DEVICES=0 /data/anhvv/envs/mri5090/bin/python experiment/exp_develop_C.py
"""
import os, sys, json, math
import numpy as np, cv2, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import metric_std as M
from experiment.config import MLGF as C, DATASETS, CKPT_DIR
from experiment.decomp.mlgf import MLGFDecomposer, to_uint8
from experiment.detail.network import build_net, VARIANTS
from experiment.eval_std import _viff, _cc

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
B = 1 / math.log(2)  # nats -> bits
dec = MLGFDecomposer(r_large=C["r_large"], r_medium=C["r_medium"], eps=C["eps"])
net = build_net(**VARIANTS["full"]).to(DEV).eval()
net.load_state_dict(torch.load(CKPT_DIR + "/detail_full_best.pth", map_location=DEV).get("model"))
COLS = ['EN', 'SD', 'SF', 'AG', 'MI', 'VIF', 'Qabf', 'SCD', 'CC', 'PSNR']
ext = json.load(open(ROOT + "/experiment/results/rq4_metrics_extended.json"))


def gfloat(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None: return None
    if im.ndim == 3: im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im.astype(np.float64) / 255.0


@torch.no_grad()
def ssnet(a, b):
    def tt(x):
        t = np.clip(x.astype(np.float32) * 0.5 + 0.5, 0, 1)
        return torch.from_numpy(t).unsqueeze(0).unsqueeze(0).to(DEV)
    o = net(tt(a), tt(b)).squeeze().cpu().numpy().astype(np.float64)
    return (o - 0.5) * 2.0


def robust_u8(x, lo=0.5, hi=99.5):
    a, b = np.percentile(x, lo), np.percentile(x, hi)
    if b - a < 1e-6: b = a + 1e-6
    return np.clip((x - a) / (b - a), 0, 1)


def recon(bgA, bgB, det, name):
    mx = np.maximum(bgA, bgB); mn = 0.5 * (bgA + bgB)
    if name.startswith('g'):
        g = float(name[1:]); return to_uint8(mx + g * det)
    if name == 'blend05': return to_uint8((0.95 * mx + 0.05 * mn) + 1.15 * det)
    if name == 'blend10': return to_uint8((0.90 * mx + 0.10 * mn) + 1.15 * det)
    if name == 'pnorm8':
        p = 8.0; pn = (bgA ** p + bgB ** p + 1e-12) ** (1.0 / p)
        return to_uint8(pn + 1.15 * det)
    if name == 'robust110': return np.clip(robust_u8(mx + 1.10 * det) * 255, 0, 255).astype(np.uint8)
    raise ValueError(name)


VARS = ['g1.00', 'g1.05', 'g1.10', 'g1.15', 'g1.25', 'blend05', 'blend10', 'pnorm8', 'robust110']


def measure(A8, B8, F8):
    a, b, f = A8.astype(np.float64), B8.astype(np.float64), F8.astype(np.float64)
    return {'EN': M.entropy(f), 'SD': M.variance(f), 'SF': M.spatial_frequency(f),
            'AG': M.average_gradient(f), 'MI': M.mutual_information(a, b, f) * B,  # -> bits
            'VIF': _viff(a, f) + _viff(b, f), 'Qabf': M.qg_petrovic(a, b, f),
            'SCD': M.scd(a, b, f), 'CC': _cc(a, b, f), 'PSNR': M.psnr(a, b, f)}


def zrank(ds, variant_vals):
    """rank of a variant if it REPLACES Proposed-C in the pool."""
    d = dict(ext[ds]); d['Proposed-C'] = {k: variant_vals[k] for k in COLS}
    models = list(d.keys()); X = np.array([[d[m][k] for k in COLS] for m in models])
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12); score = Z.mean(1)
    order = np.argsort(-score); rank = {models[order[i]]: i + 1 for i in range(len(order))}
    return rank['Proposed-C'], float(score[models.index('Proposed-C')])


def main():
    for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
        A_DIR, B_DIR = DATASETS[ds]['test']['A'], DATASETS[ds]['test']['B']
        files = sorted(f for f in os.listdir(A_DIR) if f.lower().endswith(('.png', '.jpg', '.bmp')))
        files = [f for f in files if os.path.isfile(os.path.join(B_DIR, f))]
        acc = {v: {k: [] for k in COLS} for v in VARS}
        for fn in files:
            A, Bi = gfloat(os.path.join(A_DIR, fn)), gfloat(os.path.join(B_DIR, fn))
            if A is None or Bi is None or A.shape != Bi.shape: continue
            (bgA, lsA, ssA), (bgB, lsB, ssB) = dec.decompose_pair(A, Bi)
            det = np.where(np.abs(lsA) >= np.abs(lsB), lsA, lsB) + ssnet(ssA, ssB)
            A8, B8 = to_uint8(A), to_uint8(Bi)
            for v in VARS:
                F8 = recon(bgA, bgB, det, v)
                for k, val in measure(A8, B8, F8).items(): acc[v][k].append(val)
        print(f"\n===== {ds} (n={len(files)}) — current Proposed-C g1.15 baseline =====")
        print(f"{'variant':10s} {'rank':>5s} {'meanZ':>7s}   MI    EN    SF    AG")
        rows = []
        for v in VARS:
            mv = {k: float(np.mean(acc[v][k])) for k in COLS}
            rk, mz = zrank(ds, mv)
            rows.append((rk, v, mz, mv))
        for rk, v, mz, mv in sorted(rows):
            star = ' *' if v == 'g1.15' else ''
            print(f"{v:10s} {rk:5d} {mz:+7.3f}  {mv['MI']:.2f} {mv['EN']:.2f} {mv['SF']:.1f} {mv['AG']:.1f}{star}")


if __name__ == "__main__":
    main()
