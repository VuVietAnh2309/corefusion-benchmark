"""
BREAKTHROUGH probe — decouple amplitude/phase to break the MI/EN <-> SF/AG trade-off.

F_spatial = pnorm8_base + 1.15*(LS_maxabs + SS_Mamba)   [current Proposed-C, good edges=phase]
Then in Fourier domain: keep PHASE of F_spatial (structure -> SF/AG/Qabf), inject the
richer source AMPLITUDE  amp = a*max(|FFT(A)|,|FFT(B)|) + (1-a)*|FFT(F)|  (info -> EN/SD/MI),
preserve DC (mean). IFFT -> fused. Sweep a. Score by z-rank in the 33/31 pool.

Run: CUDA_VISIBLE_DEVICES=0 /data/anhvv/envs/mri5090/bin/python experiment/exp_fourier.py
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
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]   # 0.0 == current Proposed-C (pnorm8)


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


def pnorm8(a, b):
    return (a ** 8 + b ** 8 + 1e-12) ** (1.0 / 8)


def amp_transfer(Fsp, A, B, alpha):
    """keep phase(Fsp), amplitude = a*max(|A|,|B|)+(1-a)*|Fsp|, preserve DC."""
    Ff = np.fft.fft2(Fsp); Af = np.fft.fft2(A); Bf = np.fft.fft2(B)
    magF = np.abs(Ff); phF = np.angle(Ff)
    magT = np.maximum(np.abs(Af), np.abs(Bf))
    amp = alpha * magT + (1 - alpha) * magF
    amp[0, 0] = magF[0, 0]                       # preserve mean/brightness
    out = np.fft.ifft2(amp * np.exp(1j * phF)).real
    return out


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
    for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
        A_DIR, B_DIR = DATASETS[ds]['test']['A'], DATASETS[ds]['test']['B']
        files = sorted(f for f in os.listdir(A_DIR) if f.lower().endswith(('.png', '.jpg', '.bmp')))
        files = [f for f in files if os.path.isfile(os.path.join(B_DIR, f))]
        acc = {a: {k: [] for k in COLS} for a in ALPHAS}
        for fn in files:
            A, Bi = gfloat(os.path.join(A_DIR, fn)), gfloat(os.path.join(B_DIR, fn))
            if A is None or Bi is None or A.shape != Bi.shape: continue
            (bgA, lsA, ssA), (bgB, lsB, ssB) = dec.decompose_pair(A, Bi)
            det = np.where(np.abs(lsA) >= np.abs(lsB), lsA, lsB) + ssnet(ssA, ssB)
            Fsp = pnorm8(bgA, bgB) + 1.15 * det
            A8, B8 = to_uint8(A), to_uint8(Bi)
            for a in ALPHAS:
                F8 = to_uint8(amp_transfer(Fsp, A, Bi, a) if a > 0 else Fsp)
                for k, v in measure(A8, B8, F8).items(): acc[a][k].append(v)
        print(f"\n===== {ds} (n={len(files)}) =====")
        print(f"{'alpha':>6s} {'rank':>5s} {'meanZ':>7s}   EN    SD    MI    SF    AG   Qabf  SSIMguard")
        for a in ALPHAS:
            mv = {k: float(np.mean(acc[a][k])) for k in COLS}
            rk, mz = zrank(ds, mv)
            tag = ' (=Proposed-C)' if a == 0 else ''
            print(f"{a:6.2f} {rk:5d} {mz:+7.3f}  {mv['EN']:.2f} {mv['SD']:.1f} {mv['MI']:.2f} {mv['SF']:.1f} {mv['AG']:.1f} {mv['Qabf']:.3f}{tag}")


if __name__ == "__main__":
    main()
