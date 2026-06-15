"""
Inference entry point — runs the full ProposedFusion pipeline on a dataset.

Usage:
    # RIME (novelty, recommended):
    python experiment/infer.py --algo rime --dataset CT-MRI

    # COA:
    python experiment/infer.py --algo coa --dataset PET-MRI

    # Single pair:
    python experiment/infer.py --imgA ct.png --imgB mri.png --out result.png
"""

import argparse
import os
import sys
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiment.config import DATASETS, RESULT_DIR, CKPT_DIR
from experiment.pipeline import ProposedFusion, run_on_dataset


def parse_args():
    p = argparse.ArgumentParser(description="ProposedFusion inference")
    p.add_argument("--algo",    type=str, default="rime",    choices=["rime", "coa"])
    p.add_argument("--dataset", type=str, default="CT-MRI",  choices=list(DATASETS.keys()))
    p.add_argument("--ckpt",    type=str, default=None,      help="Path to detail net checkpoint")
    p.add_argument("--device",  type=str, default=None)
    p.add_argument("--imgA",    type=str, default=None,      help="Single image A (optional)")
    p.add_argument("--imgB",    type=str, default=None,      help="Single image B (optional)")
    p.add_argument("--out",     type=str, default=None,      help="Output path for single pair")
    # MH overrides
    p.add_argument("--no-dl",   action="store_true",          help="Use max-abs rule for SS (no Mamba)")
    p.add_argument("--base-rule", type=str, default="blend", choices=["blend", "max", "softmax"],
                   help="BG fusion: 'blend'=RIME/COA (Proposed-S); 'max'=hard max; 'softmax'=p-norm soft max (Proposed-C improved)")
    p.add_argument("--detail-gain", type=float, default=1.0,
                   help="Detail emphasis at recon F=BG+g*(LS+SS); Proposed-C uses 1.15 to lead AG/SF")
    p.add_argument("--fourier-alpha", type=float, default=0.0,
                   help="Fourier amplitude enhancement (Proposed-C improved uses 0.25): lifts EN/SD, keeps edges")
    p.add_argument("--tag",     type=str, default=None,       help="Override output dir suffix (default: algo name)")
    p.add_argument("--variant", type=str, default="full",
                   choices=["full", "c2_sobel", "c3_sobel_mamba"],
                   help="Detail net ablation variant (must match checkpoint)")
    p.add_argument("--pop",     type=int, default=None,      help="Population size override")
    p.add_argument("--iters",   type=int, default=None,      help="Max iterations override")
    return p.parse_args()


def main():
    args = parse_args()

    # Auto-find latest checkpoint if not specified
    ckpt = args.ckpt
    if ckpt is None:
        best = os.path.join(CKPT_DIR, "detail_full_best.pth")
        if os.path.isfile(best):
            ckpt = best

    # MH overrides
    from experiment.config import MH
    mh_cfg = dict(MH)
    if args.pop:   mh_cfg["population"] = args.pop
    if args.iters: mh_cfg["max_iter"]   = args.iters

    from experiment.detail.network import VARIANTS
    pipeline = ProposedFusion(
        algorithm=args.algo,
        ckpt=ckpt,
        device=args.device,
        mh_cfg=mh_cfg,
        no_dl=args.no_dl,
        net_flags=VARIANTS[args.variant],
        base_rule=args.base_rule,
        detail_gain=args.detail_gain,
        fourier_alpha=args.fourier_alpha,
    )

    # ── Single pair mode ──────────────────────────────────────────────────────
    if args.imgA and args.imgB:
        imgA = cv2.imread(args.imgA, cv2.IMREAD_UNCHANGED)
        imgB = cv2.imread(args.imgB, cv2.IMREAD_UNCHANGED)
        if imgA is None: raise FileNotFoundError(args.imgA)
        if imgB is None: raise FileNotFoundError(args.imgB)

        F = pipeline.fuse(imgA, imgB)
        out = args.out or "fused_output.png"
        cv2.imwrite(out, F)
        print(f"Saved → {out}")
        return

    # ── Dataset mode ──────────────────────────────────────────────────────────
    paths = DATASETS[args.dataset]["test"]
    tag = args.tag or args.algo.upper()
    out_dir = os.path.join(RESULT_DIR, args.dataset, f"Proposed_{tag}")

    print(f"\nRunning ProposedFusion ({args.algo.upper()}) on {args.dataset} test set")
    print(f"  A: {paths['A']}")
    print(f"  B: {paths['B']}")
    print(f"  Out: {out_dir}\n")

    run_on_dataset(pipeline, paths["A"], paths["B"], out_dir)
    print(f"\nDone. Results in {out_dir}")


if __name__ == "__main__":
    main()
