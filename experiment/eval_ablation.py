"""
RQ2 (base optimiser) & RQ3 (detail-net ablation) on CT-MRI — 15 OFFICIAL_METRICS,
mean over 24 test pairs. All metrics higher-is-better.

RQ3 (detail fusion of SS): C1 no-DL(max-abs) | C2 SobelCNN | C3 +BiMamba | C4 full
RQ2 (base optimiser of BG): RIME vs COA   (LS/SS held fixed)
Run:  CUDA_VISIBLE_DEVICES="" python experiment/eval_ablation.py
"""
import os, sys, io, json, contextlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)
from experiment.config import DATASETS as DS
from utils.metrics import evaluate_all, OFFICIAL_METRICS
METRICS = [m[0] for m in OFFICIAL_METRICS]

S1 = os.path.join(ROOT, "datasets/anhvv/data_CT-MRI/test/CT")
S2 = os.path.join(ROOT, "datasets/anhvv/data_CT-MRI/test/MRI")
R  = os.path.join(ROOT, "experiment/results/CT-MRI")

RQ3 = [("C1 no-DL (max-abs)", f"{R}/Proposed_RIME_nodl"),
       ("C2 SobelCNN",        f"{R}/Proposed_C2_sobel"),
       ("C3 +BiMamba",        f"{R}/Proposed_C3_sobel_mamba"),
       ("C4 full",            f"{R}/Proposed_RIME")]
RQ2 = [("RIME (proposed)", f"{R}/Proposed_RIME"),
       ("COA",             f"{R}/Proposed_COA")]


def ev(fdir):
    n = len([f for f in os.listdir(fdir) if f.lower().endswith(('.png', '.jpg', '.bmp'))]) if os.path.isdir(fdir) else 0
    if n < 24:
        print(f"   SKIP {fdir} ({n} imgs)", flush=True); return None
    with contextlib.redirect_stdout(io.StringIO()):
        return evaluate_all(S1, S2, fdir, OFFICIAL_METRICS, 'gray')


def table(title, rows):
    print(f"\n{'='*110}\n  {title}\n{'='*110}")
    hdr = f"{'Variant':<20}" + "".join(f"{m:>8}" for m in METRICS)
    print(hdr); print('-'*len(hdr))
    data = {}
    for name, d in rows:
        avg = ev(d)
        if avg:
            data[name] = {k: float(avg[k]) for k in METRICS}
            print(f"{name:<20}" + "".join(f"{data[name][m]:>8.3f}" for m in METRICS), flush=True)
    return data


def main():
    out = {}
    out['RQ3'] = table("RQ3 — Detail-net ablation (CT-MRI, RIME base): C1->C4", RQ3)
    out['RQ2'] = table("RQ2 — Base optimiser (CT-MRI): RIME vs COA", RQ2)
    json.dump(out, open('experiment/results/ablation_metrics.json', 'w'), indent=2)
    print("\nSaved -> experiment/results/ablation_metrics.json")
    print("ABLATION_EVAL_DONE")


if __name__ == '__main__':
    main()
