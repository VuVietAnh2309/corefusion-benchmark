"""
Push further — FREQUENCY-SELECTIVE amplitude enhancement.
Boost amplitude toward max(|A|,|B|) only in LOW frequencies (global intensity/info
-> EN/SD/MI), leave HIGH frequencies = |F| (edges -> SF/AG/Qabf untouched, no ringing).
    amp = |F| + alpha * LP(r_frac) * (max(|A|,|B|) - |F|),  DC preserved.
Compare to the uniform alpha=0.25 winner. Score by z-rank in 33/31 pool.

Run: CUDA_VISIBLE_DEVICES=0 /data/anhvv/envs/mri5090/bin/python experiment/exp_fourier2.py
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
BITS = 1 / math.log(2)
dec = MLGFDecomposer(r_large=C["r_large"], r_medium=C["r_medium"], eps=C["eps"])
net = build_net(**VARIANTS["full"]).to(DEV).eval()
net.load_state_dict(torch.load(CKPT_DIR + "/detail_full_best.pth", map_location=DEV).get("model"))
COLS = ['EN', 'SD', 'SF', 'AG', 'MI', 'VIF', 'Qabf', 'SCD', 'CC', 'PSNR']
ext = json.load(open(ROOT + "/experiment/results/rq4_metrics_extended.json"))

# (label, mode, alpha, r_frac);  mode 'u'=uniform, 'lp'=low-pass selective
VARS = [("uniform0.25", 'u', 0.25, None),
        ("lp_r.15_a.6", 'lp', 0.6, 0.15), ("lp_r.15_a1", 'lp', 1.0, 0.15),
        ("lp_r.30_a.6", 'lp', 0.6, 0.30), ("lp_r.30_a1", 'lp', 1.0, 0.30),
        ("lp_r.50_a1", 'lp', 1.0, 0.50)]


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


def pnorm8(a, b): return (a ** 8 + b ** 8 + 1e-12) ** (1.0 / 8)


def lp_mask(H, W, r_frac):
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.fftfreq(W)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2); rc = r_frac * 0.7071
    return 0.5 * (1 + np.cos(np.pi * np.clip(r / rc, 0, 1)))   # 1@DC -> 0@rc


def transfer(Fsp, A, Bi, mode, alpha, r_frac):
    Ff = np.fft.fft2(Fsp); magF = np.abs(Ff); phF = np.angle(Ff)
    magT = np.maximum(np.abs(np.fft.fft2(A)), np.abs(np.fft.fft2(Bi)))
    w = alpha if mode == 'u' else alpha * lp_mask(*Fsp.shape, r_frac)
    amp = magF + w * (magT - magF)
    amp[0, 0] = magF[0, 0]
    return np.fft.ifft2(amp * np.exp(1j * phF)).real


def measure(A8, B8, F8):
    a, b, f = A8.astype(np.float64), B8.astype(np.float64), F8.astype(np.float64)
    return {'EN': M.entropy(f), 'SD': M.variance(f), 'SF': M.spatial_frequency(f),
            'AG': M.average_gradient(f), 'MI': M.mutual_information(a, b, f) * BITS,
            'VIF': _viff(a, f) + _viff(b, f), 'Qabf': M.qg_petrovic(a, b, f),
            'SCD': M.scd(a, b, f), 'CC': _cc(a, b, f), 'PSNR': M.psnr(a, b, f)}


def zrank(ds, vals):
    d = dict(ext[ds]); d['Proposed-C'] = {k: vals[k] for k in COLS}
    models = list(d.keys()); X = np.array([[d[m][k] for k in COLS] for m in models])
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12); score = Z.mean(1)
    order = np.argsort(-score); rank = {models[order[i]]: i + 1 for i in range(len(order))}
    return rank['Proposed-C'], float(score[models.index('Proposed-C')])


def main():
    avg = {v[0]: [] for v in VARS}
    for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
        A_DIR, B_DIR = DATASETS[ds]['test']['A'], DATASETS[ds]['test']['B']
        files = sorted(f for f in os.listdir(A_DIR) if f.lower().endswith(('.png', '.jpg', '.bmp')))
        files = [f for f in files if os.path.isfile(os.path.join(B_DIR, f))]
        acc = {v[0]: {k: [] for k in COLS} for v in VARS}
        for fn in files:
            A, Bi = gfloat(os.path.join(A_DIR, fn)), gfloat(os.path.join(B_DIR, fn))
            if A is None or Bi is None or A.shape != Bi.shape: continue
            (bgA, lsA, ssA), (bgB, lsB, ssB) = dec.decompose_pair(A, Bi)
            det = np.where(np.abs(lsA) >= np.abs(lsB), lsA, lsB) + ssnet(ssA, ssB)
            Fsp = pnorm8(bgA, bgB) + 1.15 * det
            A8, B8 = to_uint8(A), to_uint8(Bi)
            for lab, mode, al, rf in VARS:
                F8 = to_uint8(transfer(Fsp, A, Bi, mode, al, rf))
                for k, v in measure(A8, B8, F8).items(): acc[lab][k].append(v)
        print(f"\n===== {ds} (n={len(files)}) =====")
        print(f"{'variant':14s} {'rank':>5s} {'meanZ':>7s}   EN    SD    MI    SF    AG   Qabf")
        for lab, *_ in VARS:
            mv = {k: float(np.mean(acc[lab][k])) for k in COLS}
            rk, mz = zrank(ds, mv); avg[lab].append(rk)
            print(f"{lab:14s} {rk:5d} {mz:+7.3f}  {mv['EN']:.2f} {mv['SD']:.1f} {mv['MI']:.2f} {mv['SF']:.1f} {mv['AG']:.1f} {mv['Qabf']:.3f}")
    print("\n=== AVG rank across 3 datasets ===")
    for lab, *_ in VARS:
        print(f"  {lab:14s}: {np.mean(avg[lab]):.2f}  ({avg[lab]})")


if __name__ == "__main__":
    main()
