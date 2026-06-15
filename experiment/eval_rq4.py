"""
RQ4 — Proposed (RIME + full detail net, C4) vs SOTA on CT/PET/SPECT.
Computes the 15 OFFICIAL_METRICS (mean over 24 test pairs) for every model
that has >=24 fused images, and prints/saves a comparison table per dataset.
All 15 metrics here are "higher is better".
Run:  CUDA_VISIBLE_DEVICES="" python experiment/eval_rq4.py   (CPU only)
"""
import os, sys, io, json, contextlib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT); sys.path.insert(0, ROOT)

# Load MODELS/DATASETS config from eval.py without running its CLI
ns = {'__file__': os.path.join(ROOT, 'eval.py'), '__name__': 'evalcfg'}
exec(open('eval.py').read().split('def resolve')[0], ns)
MODELS, DATASETS = ns['MODELS'], ns['DATASETS']

from utils.metrics import evaluate_all, OFFICIAL_METRICS
METRICS = [m[0] for m in OFFICIAL_METRICS]

PROPOSED = {ds: f'experiment/results/{ds}/Proposed_RIME' for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']}
VALID = ('.png', '.jpg', '.jpeg', '.bmp', '.tif')


def count(p):
    return len([f for f in os.listdir(p) if f.lower().endswith(VALID)]) if os.path.isdir(p) else 0


def main():
    out = {}
    for ds in ['CT-MRI', 'PET-MRI', 'SPECT-MRI']:
        s1, s2 = DATASETS[ds]['source1'], DATASETS[ds]['source2']
        entries = [('Proposed', PROPOSED[ds])]
        for m, paths in MODELS.items():
            if ds in paths:
                entries.append((m, paths[ds]))

        rows = {}
        for name, fdir in entries:
            n = count(fdir)
            if n < 24:
                print(f"[{ds}] SKIP {name} ({n} imgs)", flush=True)
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                avg = evaluate_all(s1, s2, fdir, OFFICIAL_METRICS, 'gray')
            if avg:
                rows[name] = {k: float(avg[k]) for k in METRICS}
                print(f"[{ds}] OK   {name}", flush=True)
        out[ds] = rows
        _print_table(ds, rows)
        json.dump(out, open('experiment/results/rq4_metrics.json', 'w'), indent=2)
    print("\nSaved -> experiment/results/rq4_metrics.json", flush=True)
    print("RQ4_EVAL_DONE", flush=True)


def _print_table(ds, rows):
    if not rows:
        print(f"\n[{ds}] no results"); return
    # rank of Proposed per metric (1 = best, higher-is-better)
    print(f"\n{'='*120}\n  {ds}  —  {len(rows)} models (Proposed vs SOTA), mean over 24 pairs\n{'='*120}")
    hdr = f"{'Model':<14}" + "".join(f"{m:>8}" for m in METRICS)
    print(hdr); print('-'*len(hdr))
    # Proposed first, then SOTA sorted by Qabf desc
    order = ['Proposed'] + sorted([m for m in rows if m != 'Proposed'],
                                   key=lambda m: -rows[m].get('Qabf', 0))
    for name in order:
        r = rows[name]
        line = f"{name:<14}" + "".join(f"{r[m]:>8.3f}" for m in METRICS)
        print(line)
    # ranking summary for Proposed
    if 'Proposed' in rows:
        ranks = {}
        for m in METRICS:
            vals = sorted((rows[k][m] for k in rows), reverse=True)
            ranks[m] = vals.index(rows['Proposed'][m]) + 1
        wins = [m for m in METRICS if ranks[m] == 1]
        top3 = [m for m in METRICS if ranks[m] <= 3]
        print(f"\n  Proposed rank/{len(rows)}: " + "  ".join(f"{m}=#{ranks[m]}" for m in METRICS))
        print(f"  -> #1 on {len(wins)}/{len(METRICS)}: {wins}")
        print(f"  -> top-3 on {len(top3)}/{len(METRICS)}: {top3}")


if __name__ == '__main__':
    main()
