"""Score the baselines' fused outputs with fusion-metrics and write per-image CSVs + summary.json.

    pip install "fusion-metrics>=1.4"
    python leaderboard/compute.py --jobs 4          # then: python leaderboard/make_table.py

Sources: datasets/data_<task>/test/{CT|PET|SPECT, MRI} (A = functional/CT, B = MRI, as in eval.py).
Fused:   fusion_images_color/<method>/<task>/ — only images whose name is in the test split are scored.
Images are read with fusion_metrics.read_gray (MATLAB imread + rgb2gray), all 35 metrics.
"""
import argparse
import csv
import json
import os
import tempfile

import numpy as np

import fusion_metrics as fm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = {"CT-MRI": "CT", "PET-MRI": "PET", "SPECT-MRI": "SPECT"}
# CDDFuse_IVF / CDDFuse_MIF were run on CDDFuse's own bundled test set (no file in common with ours,
# sources not in this repo), so they cannot be compared on the same pairs.
EXCLUDED = {"CDDFuse_IVF": "different test set", "CDDFuse_MIF": "different test set"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=0, help="worker processes (0 = one per CPU core)")
    ap.add_argument("--out", default=os.path.join(ROOT, "leaderboard"))
    args = ap.parse_args()
    names = list(fm.METRICS)
    methods = sorted(m for m in os.listdir(os.path.join(ROOT, "fusion_images_color"))
                     if not m.startswith(".") and m not in EXCLUDED)
    summary = {"fusion_metrics": fm.__version__, "reader": "read_gray (MATLAB rgb2gray)",
               "excluded": EXCLUDED, "tasks": {}}
    for task, mod in TASKS.items():
        src = os.path.join(ROOT, "datasets", f"data_{task}", "test")
        da, db = os.path.join(src, mod), os.path.join(src, "MRI")
        test = {os.path.splitext(f)[0] for f in os.listdir(db)}
        summary["tasks"][task] = {"n_test": len(test), "methods": {}}
        for m in methods:
            fdir = os.path.join(ROOT, "fusion_images_color", m, task)
            if not os.path.isdir(fdir):
                continue
            files = [f for f in sorted(os.listdir(fdir)) if os.path.splitext(f)[0] in test]
            if not files:
                continue
            with tempfile.TemporaryDirectory() as tmp:          # score only the test-split images
                for f in files:
                    os.symlink(os.path.join(fdir, f), os.path.join(tmp, f))
                rows = fm.evaluate_dirs(da, db, tmp, names, jobs=args.jobs)
            os.makedirs(os.path.join(args.out, "results", task), exist_ok=True)
            with open(os.path.join(args.out, "results", task, f"{m}.csv"), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["image", *names])
                w.writeheader()
                w.writerows(rows)
            vals = {n: np.array([r[n] for r in rows], dtype=float) for n in names}
            summary["tasks"][task]["methods"][m] = {
                "n": len(rows),
                "mean": {n: float(np.mean(v)) for n, v in vals.items()},
                "std": {n: float(np.std(v, ddof=1)) if len(v) > 1 else 0.0 for n, v in vals.items()},
            }
            print(f"{task:10s} {m:12s} {len(rows):3d} images")
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()
