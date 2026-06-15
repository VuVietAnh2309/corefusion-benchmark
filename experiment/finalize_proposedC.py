"""
Finalize the improved Proposed-C = pnorm8 base + Fourier amplitude enhancement (a=0.25).
Recompute its 10 metrics on the 3 test sets, update rq4_metrics_extended.json, and
print the new z-rank + per-metric ranks (S unchanged; C updated).

Run: CUDA_VISIBLE_DEVICES=0 /data/anhvv/envs/mri5090/bin/python experiment/finalize_proposedC.py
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
ALPHA = 0.25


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


def proposedC(bgA, bgB, det, A, Bi):
    Fsp = (bgA ** 8 + bgB ** 8 + 1e-12) ** (1.0 / 8) + 1.15 * det
    Ff = np.fft.fft2(Fsp); magF = np.abs(Ff); phF = np.angle(Ff)
    magT = np.maximum(np.abs(np.fft.fft2(A)), np.abs(np.fft.fft2(Bi)))
    amp = magF + ALPHA * (magT - magF); amp[0, 0] = magF[0, 0]
    return to_uint8(np.fft.ifft2(amp * np.exp(1j * phF)).real)


def measure(A8, B8, F8):
    a, b, f = A8.astype(np.float64), B8.astype(np.float64), F8.astype(np.float64)
    return {'EN': M.entropy(f), 'SD': M.variance(f), 'SF': M.spatial_frequency(f),
            'AG': M.average_gradient(f), 'MI': M.mutual_information(a, b, f) * BITS,
            'VIF': _viff(a, f) + _viff(b, f), 'Qabf': M.qg_petrovic(a, b, f),
            'SCD': M.scd(a, b, f), 'CC': _cc(a, b, f), 'PSNR': M.psnr(a, b, f)}


def main():
    for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
        A_DIR, B_DIR = DATASETS[ds]['test']['A'], DATASETS[ds]['test']['B']
        files = sorted(f for f in os.listdir(A_DIR) if f.lower().endswith(('.png', '.jpg', '.bmp')))
        files = [f for f in files if os.path.isfile(os.path.join(B_DIR, f))]
        acc = {k: [] for k in COLS}
        for fn in files:
            A, Bi = gfloat(os.path.join(A_DIR, fn)), gfloat(os.path.join(B_DIR, fn))
            if A is None or Bi is None or A.shape != Bi.shape: continue
            (bgA, lsA, ssA), (bgB, lsB, ssB) = dec.decompose_pair(A, Bi)
            det = np.where(np.abs(lsA) >= np.abs(lsB), lsA, lsB) + ssnet(ssA, ssB)
            F8 = proposedC(bgA, bgB, det, A, Bi)
            for k, v in measure(to_uint8(A), to_uint8(Bi), F8).items(): acc[k].append(v)
        new = {k: float(np.mean(acc[k])) for k in COLS}
        ext[ds]['Proposed-C'] = new                       # overwrite with improved C
        # ranking
        d = ext[ds]; models = list(d.keys()); X = np.array([[d[m][k] for k in COLS] for m in models])
        Z = (X - X.mean(0)) / (X.std(0) + 1e-12); score = Z.mean(1); order = np.argsort(-score)
        rk = {models[order[i]]: i + 1 for i in range(len(order))}; n = len(models)
        prm = {}
        for k in COLS:
            vals = np.array([d[m][k] for m in models]); o = np.argsort(-vals)
            prm[k] = {models[o[i]]: i + 1 for i in range(len(o))}
        print(f"\n== {ds} (n={n}) ==  Proposed-C #{rk['Proposed-C']} (z{score[models.index('Proposed-C')]:+.3f}) | Proposed-S #{rk['Proposed']}")
        print("   new C:", {k: round(new[k], 3) for k in COLS})
        print("   C per-metric rank:", {k: prm[k]['Proposed-C'] for k in COLS})
    json.dump(ext, open(ROOT + "/experiment/results/rq4_metrics_extended.json", "w"), indent=2, ensure_ascii=False)
    print("\nupdated rq4_metrics_extended.json (Proposed-C = pnorm8 + Fourier a=0.25)")


if __name__ == "__main__":
    main()
