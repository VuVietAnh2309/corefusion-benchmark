# Medical Image Fusion Benchmark

Evaluation toolkit and baseline fused outputs for multimodal medical image fusion (CT–MRI, PET–MRI, SPECT–MRI).

> **🏆 [Leaderboard](LEADERBOARD.md):** 9 published fusion methods scored on the same test pairs with 35 MATLAB-verified
> metrics — copy the numbers into your comparison table instead of re-running every baseline.

## Overview

This repository holds the benchmarking side of the **CoRe-Fusion** project (training-free multimodal medical image fusion). It provides:

- a standardized Python implementation of objective fusion-quality metrics (Liu et al. 2012, VIFB, and the extra metrics used by FusionMamba);
- a central evaluation script that scores the fused outputs of many fusion methods against the same source pairs;
- the fused test images produced by 11 baseline methods, so the comparison tables can be recomputed without rerunning each model;
- a copy of the co-registered test/train image pairs.

The CoRe-Fusion fusion pipeline itself is **not** in this repository.

> [!TIP]
> **Looking for the metrics only?** The MATLAB-verified metric implementations have been extracted into a standalone,
> installable library: [**fusion-metrics**](https://github.com/VuVietAnh2309/fusion-metrics)
> (`pip install fusion-metrics`, values checked against the original `.m` files to ≤1e-12).
> New projects should use it. This repository keeps `utils/metrics.py` to reproduce the original benchmark runs.

## Key features

- **Metrics** (`utils/metrics.py`, NumPy/OpenCV/SciPy), grouped as follows:
  - **Liu 2012 (12):** Q_MI, Q_TE, Q_NCIE (information theory); Q_G (Qabf), Q_M, Q_SF, Q_P (image features); Q_S, Q_C, Q_Y (structural similarity); Q_CV, Q_CB (human perception).
  - **FusionMamba (4):** MS-SSIM, FMI, VIF, SCD.
  - **Supplementary:** EN, PSNR.
  - **VIFB extra:** MI, SF, EI, SSIM, CE (lower is better), PSNR.
  - **Basic:** Mean, SD, AG, EN.
  - The low-level helpers follow the VIFB MATLAB reference implementations (entropy, MI, SSIM, and others).
- **Metric groups** selectable with `--group`: `benchmark` (FusionMamba + Liu 2012 + EN + PSNR, 18 metrics), `fusionmamba`, `liu2012`, `basic`, `all`.
- **Color handling:** `gray` (the default in `eval.py`) or `ycbcr`. With `ycbcr`, metrics are computed on Y, and Cb/Cr scores are reported separately to show how well color is preserved.
- **Baselines covered:** CDDFuse (IVF and MIF checkpoints), DDFM, DIDFuse, EMMA, IFCNN, LRFNet, MUFusion, MambaDFuse, NestFuse, SwinFusion. `eval.py` also has a configuration entry for FusionMamba.

## Repository structure

```
corefusion-benchmark/
├── eval.py                  # Central evaluation CLI (model × dataset → metric table)
├── run_benchmark.sh         # Inference + evaluation driver for CDDFuse / MambaDFuse / SwinFusion / IFCNN
├── utils/
│   └── metrics.py           # Metric implementations, metric groups, evaluate_all(); also usable as a CLI
├── datasets/
│   ├── data_CT-MRI/{train,test}/{CT,MRI}           # 160 train / 24 test pairs
│   ├── data_PET-MRI/{train,test}/{PET,MRI}         # 245 train / 24 test pairs
│   └── data_SPECT-MRI/{train,test}/{SPECT,MRI}     # 333 train / 24 test pairs
├── fusion_images_color/
│   └── <Method>/{CT-MRI,PET-MRI,SPECT-MRI}/*.png   # Fused outputs of the 11 baselines
└── research/paper/          # Reference papers (PDF) collected for the literature review
```

Notes on the fused outputs:
- Most methods have 24 images per dataset, matching the test split.
- CDDFuse results (21 / 42 / 73 images) were produced on CDDFuse's own bundled test set.
- `DDFM/SPECT-MRI` contains only 5 images.

## Setup

Python 3.8+ is required. The dependencies, taken from the imports in the code, are:

```bash
pip install numpy scipy opencv-python sewar
```

`sewar` is only needed for VIF and MS-SSIM.

The baseline model code and checkpoints are expected under `models/`. That directory is git-ignored and is not part of this repository.

## Usage

All paths in `eval.py` are resolved relative to the repository root.

```bash
# Evaluate a folder of fused images against a dataset's test sources
python eval.py --fused_dir fusion_images_color/SwinFusion/PET-MRI --dataset PET-MRI

# Choose the metric group and color mode
python eval.py --fused_dir fusion_images_color/EMMA/SPECT-MRI --dataset SPECT-MRI --group all --color ycbcr

# Evaluate a model using its configured output path under models/
python eval.py --model MambaDFuse --dataset CT-MRI
python eval.py --dataset CT-MRI --all
```

Fused files are matched to their sources by file name: `datasets/data_<DATASET>/test/<FUNCTIONAL|CT>/<name>.png` and `.../MRI/<name>.png`. The script prints a per-image table, the average, and a summary for each metric group.

You can also call `utils/metrics.py` directly with explicit directories:

```bash
python utils/metrics.py --fused_dir <fused> --source1_dir <modality_A> --source2_dir <modality_B> --group benchmark
```

`run_benchmark.sh [inference|eval|all]` reproduces the inference and evaluation steps for CDDFuse, MambaDFuse, SwinFusion and IFCNN. It assumes the original server layout (`ROOT=/data2/anhvv/ai_nlp_rs`) and the model repositories under it, so adjust `ROOT` before you run it.

> TODO (owner): `utils/metrics.py` hard-codes `DATA_ROOT=/data2/anhvv/ai_nlp_rs/datasets` for its `--dataset` shortcut. In addition, `run_benchmark.sh` comments mention "16 metrics", but the `benchmark` group in code contains 18.

## Results

**[🏆 LEADERBOARD.md](LEADERBOARD.md)** — 9 published methods × CT–MRI / PET–MRI / SPECT–MRI, all 35 metrics of
[fusion-metrics](https://github.com/VuVietAnh2309/fusion-metrics) (mean ± std, best / second best marked, average
rank), with per-image CSVs in [`leaderboard/results/`](leaderboard/results). Regenerate with
`python leaderboard/compute.py --jobs 4 && python leaderboard/make_table.py`. `eval.py` still reproduces the original
benchmark runs with `utils/metrics.py`.

## Related repositories

- [fusion-metrics](https://github.com/VuVietAnh2309/fusion-metrics): standalone, MATLAB-verified Python library of the fusion-quality metrics (`pip install fusion-metrics`).
- [corefusion-datasets](https://github.com/VuVietAnh2309/corefusion-datasets): the curated CoRe-Fusion datasets (PET–MRI, SPECT–MRI with train/val/test splits, the external PET–CT cohort, and CT–MRI), with source citations (Harvard Whole Brain Atlas, TCIA STS).
- [medical-image-fusion-notes](https://github.com/VuVietAnh2309/medical-image-fusion-notes): literature notes, reading path, and a metrics guide for this research direction.

## Acknowledgements

- Metric definitions follow Liu et al., *"Objective Assessment of Multiresolution Image Fusion Algorithms for Context Enhancement in Night Vision: A Comparative Study"*, IEEE TPAMI 34(1), 2012, and the [VIFB](https://github.com/xingchenzhang/VIFB) reference metrics.
- The fused images in `fusion_images_color/` were generated with the authors' public implementations of each baseline method. Please cite the original papers when you use them.
- The source images come from the Harvard Whole Brain Atlas.

## License

There is no license yet. Third-party papers and baseline outputs remain subject to their original terms.
