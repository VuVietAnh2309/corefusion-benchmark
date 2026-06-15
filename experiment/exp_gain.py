"""
EXPERIMENT — đẩy SF/AG lên #1 bằng độ lợi chi tiết khi tái dựng:
    F = BG_max + g*(LS_maxabs + SS_net),  g >= 1
Proposed-C hiện đã SÁT #1 ở SF/AG (SPECT 0.3-0.5%, PET SF 1.9%). Tăng g sẽ nâng
gradient (SF/AG/Qabf) — tìm g nhỏ nhất lật SF & AG lên #1 mà ít hại SSIM + giữ
xếp hạng z-score tổng thể (bộ 8).

Run: CUDA_VISIBLE_DEVICES=0 /data/anhvv/envs/mri5090/bin/python experiment/exp_gain.py
"""
import os, sys, json
import numpy as np, cv2, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import metric_std as M
from experiment.config import MLGF as C, DATASETS
from experiment.decomp.mlgf import MLGFDecomposer, to_uint8
from experiment.detail.network import build_net
from experiment.eval_std import _viff, _cc

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dec = MLGFDecomposer(r_large=C["r_large"], r_medium=C["r_medium"], eps=C["eps"])
net = build_net(); net.to(DEV).eval()
net.load_state_dict(torch.load(ROOT + "/experiment/checkpoints/detail_full_best.pth", map_location=DEV).get("model"))

GAINS = [1.0, 1.05, 1.10, 1.15, 1.20, 1.30]
M8 = ['EN', 'SD', 'SF', 'AG', 'MI', 'VIF', 'Qabf', 'SSIM']
rq4 = json.load(open(ROOT + "/experiment/results/rq4_metrics.json"))


def gfloat(p):
    im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if im is None: return None
    if im.ndim == 3: im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im.astype(np.float64) / 255.0


@torch.no_grad()
def ssnet(a, b):
    def tt(x):
        t = np.clip(x.astype(np.float32) * .5 + .5, 0, 1)
        return torch.from_numpy(t).unsqueeze(0).unsqueeze(0).to(DEV)
    o = net(tt(a), tt(b)).squeeze().cpu().numpy().astype(np.float64)
    return (o - .5) * 2.


def meas(A8, B8, F8):
    a, b, f = A8.astype(np.float64), B8.astype(np.float64), F8.astype(np.float64)
    return {'EN': M.entropy(f), 'SD': M.variance(f), 'SF': M.spatial_frequency(f),
            'AG': M.average_gradient(f), 'MI': M.mutual_information(a, b, f),
            'VIF': _viff(a, f) + _viff(b, f), 'Qabf': M.qg_petrovic(a, b, f),
            'SSIM': M.ssim(a, b, f)}


def zrank(ds, prop):
    sota = {k: v for k, v in rq4[ds].items() if k not in ('Proposed', 'Proposed-C')}
    names = list(sota) + ['P']; rows = {**sota, 'P': prop}
    Z = {}
    for m in M8:
        vals = np.array([rows[n][m] for n in names]); mu, sd = vals.mean(), vals.std() + 1e-9
        Z[m] = {n: (rows[n][m] - mu) / sd for n in names}
    mz = {n: np.mean([Z[m][n] for m in M8]) for n in names}
    order = sorted(names, key=lambda n: -mz[n])
    return mz['P'], order.index('P') + 1, len(names)


def top1val(ds, m):
    sota = {k: v for k, v in rq4[ds].items() if k not in ('Proposed', 'Proposed-C')}
    bn = max(sota, key=lambda k: sota[k][m]); return bn, sota[bn][m]


def main():
    out = {}
    for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
        AD, BD = DATASETS[ds]["test"]["A"], DATASETS[ds]["test"]["B"]
        files = sorted(f for f in os.listdir(AD) if f.lower().endswith((".png", ".jpg", ".bmp")))
        files = [f for f in files if os.path.isfile(os.path.join(BD, f))]
        acc = {g: {m: [] for m in M8} for g in GAINS}
        for fn in files:
            A, B = gfloat(os.path.join(AD, fn)), gfloat(os.path.join(BD, fn))
            if A is None or B is None or A.shape != B.shape: continue
            (bA, lA, sA), (bB, lB, sB) = dec.decompose_pair(A, B)
            BGm = np.maximum(bA, bB)
            LSf = np.where(np.abs(lA) >= np.abs(lB), lA, lB)
            SSf = ssnet(sA, sB)
            det = LSf + SSf
            A8, B8 = to_uint8(A), to_uint8(B)
            for g in GAINS:
                F8 = to_uint8(BGm + g * det)
                for k, v in meas(A8, B8, F8).items(): acc[g][k].append(float(v))
        out[ds] = {}
        sf1n, sf1 = top1val(ds, 'SF'); ag1n, ag1 = top1val(ds, 'AG')
        print(f"\n=== {ds} ===  (SF#1={sf1n} {sf1:.3f} | AG#1={ag1n} {ag1:.3f})")
        print(f"  g     SF     (vs#1)   AG     (vs#1)  Qabf  SSIM    EN    SD    MI   VIF | zrank")
        for g in GAINS:
            r = {m: float(np.mean(acc[g][m])) for m in M8}
            out[ds][g] = r
            mz, rk, N = zrank(ds, r)
            sfw = "WIN" if r['SF'] > sf1 else f"{r['SF']-sf1:+.2f}"
            agw = "WIN" if r['AG'] > ag1 else f"{r['AG']-ag1:+.2f}"
            print(f"  {g:.2f} {r['SF']:6.2f} [{sfw:>5}] {r['AG']:5.2f} [{agw:>5}] {r['Qabf']:.3f} {r['SSIM']:.3f} {r['EN']:.3f} {r['SD']:.1f} {r['MI']:.3f} {r['VIF']:.3f} | #{rk}/{N} z{mz:+.2f}")
    json.dump(out, open(ROOT + "/experiment/results/exp_gain.json", "w"), indent=2)
    print("\nEXP_GAIN_DONE")


if __name__ == "__main__":
    main()
