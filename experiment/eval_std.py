"""
Đo lại TẤT CẢ method bằng bộ metric CHUẨN (port từ MMIF-CDDFuse / repo bạn),
để số khớp quy ước paper (SD raw, SF raw, SSIM = TỔNG, MI = nats, VIF = VIFF...).

12 metric: EN, SD, SF, AG, MI, VIF, Qabf, SSIM, SCD, CC, PSNR, FMI.
Ghi đè experiment/results/rq4_metrics.json + ablation_metrics.json (cùng format cũ
→ eval_zscore.py dùng tiếp được).

Run:  CUDA_VISIBLE_DEVICES="" python experiment/eval_std.py
"""
import os, sys, glob, json
import numpy as np
import cv2
from scipy.signal import convolve2d

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
import metric_std as M   # package chuẩn (port từ repo bạn)

# ── Cấu hình MODELS / DATASETS từ eval.py ─────────────────────────────────────
ns = {'__file__': os.path.join(ROOT, 'eval.py'), '__name__': 'evalcfg'}
exec(open('eval.py').read().split('def resolve')[0], ns)
MODELS, DATASETS = ns['MODELS'], ns['DATASETS']

METRICS = ['EN', 'SD', 'SF', 'AG', 'MI', 'VIF', 'Qabf', 'SSIM', 'SCD', 'CC', 'PSNR', 'FMI']
VALID = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')


def _viff(ref, dist):  # VIF (port từ CDDFuse Evaluator.compare_viff)
    sigma_nsq = 2; eps = 1e-10; num = 0.; den = 0.
    for sc in range(1, 5):
        N = 2 ** (4 - sc + 1) + 1; sd = N / 5.0
        m, n = [(ss - 1.) / 2. for ss in (N, N)]; y, x = np.ogrid[-m:m + 1, -n:n + 1]
        h = np.exp(-(x * x + y * y) / (2. * sd * sd)); h[h < np.finfo(h.dtype).eps * h.max()] = 0
        win = h / h.sum() if h.sum() != 0 else h
        if sc > 1:
            ref = convolve2d(ref, np.rot90(win, 2), 'valid')[::2, ::2]
            dist = convolve2d(dist, np.rot90(win, 2), 'valid')[::2, ::2]
        mu1 = convolve2d(ref, np.rot90(win, 2), 'valid'); mu2 = convolve2d(dist, np.rot90(win, 2), 'valid')
        s1 = convolve2d(ref * ref, np.rot90(win, 2), 'valid') - mu1 * mu1
        s2 = convolve2d(dist * dist, np.rot90(win, 2), 'valid') - mu2 * mu2
        s12 = convolve2d(ref * dist, np.rot90(win, 2), 'valid') - mu1 * mu2
        s1[s1 < 0] = 0; s2[s2 < 0] = 0
        g = s12 / (s1 + eps); sv = s2 - g * s12
        g[s1 < eps] = 0; sv[s1 < eps] = s2[s1 < eps]; s1[s1 < eps] = 0
        g[s2 < eps] = 0; sv[s2 < eps] = 0; sv[g < 0] = s2[g < 0]; g[g < 0] = 0; sv[sv <= eps] = eps
        num += np.sum(np.log10(1 + g * g * s1 / (sv + sigma_nsq))); den += np.sum(np.log10(1 + s1 / sigma_nsq))
    v = num / den
    return 1.0 if np.isnan(v) else v


def _cc(A, B, F):  # correlation coefficient (chuẩn CDDFuse)
    def r(x, y):
        x = x - x.mean(); y = y - y.mean()
        return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-12))
    return (r(A, F) + r(B, F)) / 2


def metrics_one(A, B, F):
    return {
        'EN': M.entropy(F), 'SD': M.variance(F), 'SF': M.spatial_frequency(F),
        'AG': M.average_gradient(F), 'MI': M.mutual_information(A, B, F),
        'VIF': _viff(A, F) + _viff(B, F), 'Qabf': M.qg_petrovic(A, B, F),
        'SSIM': M.ssim(A, B, F), 'SCD': M.scd(A, B, F), 'CC': _cc(A, B, F),
        'PSNR': M.psnr(A, B, F), 'FMI': M.fmi(A, B, F),
    }


def eval_dir(s1_dir, s2_dir, fused_dir):
    files = sorted(f for f in os.listdir(fused_dir) if f.lower().endswith(VALID)) if os.path.isdir(fused_dir) else []
    if len(files) < 24:
        return None, len(files)
    acc = {k: [] for k in METRICS}
    for fn in files:
        F = cv2.imread(os.path.join(fused_dir, fn), 0)
        a = cv2.imread(os.path.join(s1_dir, fn), 0)
        b = cv2.imread(os.path.join(s2_dir, fn), 0)
        if F is None or a is None or b is None:
            continue
        F = F.astype(np.float64); a = a.astype(np.float64); b = b.astype(np.float64)
        for k, v in metrics_one(a, b, F).items():
            acc[k].append(float(v))
    return {k: float(np.mean(acc[k])) for k in METRICS}, len(files)


def main():
    R = lambda p: os.path.join(ROOT, p)
    # ── RQ4: Proposed (RIME full) + tất cả SOTA, 3 dataset ──
    rq4 = {}
    for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
        s1, s2 = R(DATASETS[ds]['source1']), R(DATASETS[ds]['source2'])
        rq4[ds] = {}
        entries = [('Proposed', R(f'experiment/results/{ds}/Proposed_RIME')),
                   ('Proposed-C', R(f'experiment/results/{ds}/Proposed_C'))]
        for m, paths in MODELS.items():
            if ds in paths:
                entries.append((m, R(paths[ds])))
        for name, fdir in entries:
            res, n = eval_dir(s1, s2, fdir)
            if res:
                rq4[ds][name] = res; print(f"[{ds}] OK {name}", flush=True)
            else:
                print(f"[{ds}] SKIP {name} ({n} imgs)", flush=True)
    # Gộp 2 biến thể CDDFuse → một "CDDFuse" (giữ bản MIF — train trên ảnh y tế)
    for ds in rq4:
        if 'CDDFuse_MIF' in rq4[ds]:
            rq4[ds]['CDDFuse'] = rq4[ds].pop('CDDFuse_MIF')
        rq4[ds].pop('CDDFuse_IVF', None)
    json.dump(rq4, open(R('experiment/results/rq4_metrics.json'), 'w'), indent=2)
    print("Saved rq4_metrics.json", flush=True)

    # ── Ablation (CT-MRI): RQ3 C1->C4, RQ2 RIME/COA ──
    s1, s2 = R(DATASETS['CT-MRI']['source1']), R(DATASETS['CT-MRI']['source2'])
    abl = {'RQ3': {}, 'RQ2': {}}
    rq3 = [('C1 no-DL (max-abs)', 'Proposed_RIME_nodl'), ('C2 SobelCNN', 'Proposed_C2_sobel'),
           ('C3 +BiMamba', 'Proposed_C3_sobel_mamba'), ('C4 full', 'Proposed_RIME')]
    rq2 = [('RIME (proposed)', 'Proposed_RIME'), ('COA', 'Proposed_COA')]
    for tag, lst in [('RQ3', rq3), ('RQ2', rq2)]:
        for name, d in lst:
            res, n = eval_dir(s1, s2, R(f'experiment/results/CT-MRI/{d}'))
            if res:
                abl[tag][name] = res; print(f"[{tag}] OK {name}", flush=True)
            else:
                print(f"[{tag}] SKIP {name} ({n})", flush=True)
    json.dump(abl, open(R('experiment/results/ablation_metrics.json'), 'w'), indent=2)
    print("Saved ablation_metrics.json", flush=True)
    print("EVAL_STD_DONE", flush=True)


if __name__ == '__main__':
    main()
