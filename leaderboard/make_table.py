"""Build LEADERBOARD.md from leaderboard/summary.json (written by compute.py)."""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = json.load(open(os.path.join(ROOT, "leaderboard", "summary.json")))

LOWER = {"Q_CE", "Q_NABF", "Q_H", "Q_CV"}          # lower = better
ZERO = {"Q_SF"}                                     # closest to 0 = best
NONE = {"Q_MLI"}                                    # descriptive, no direction
# the eight metrics most fusion papers report (fusion-metrics preset "ivif")
MAIN = [("Q_En", "EN"), ("Q_CI", "SD<sub>[0,1]</sub>"), ("SF", "SF"), ("Q_MI", "MI"), ("Q_SCD", "SCD"),
        ("VIF_Sheikh", "VIF"), ("Q_ABF", "Q<sup>AB/F</sup>"), ("MS_SSIM", "SSIM")]
ARROW = lambda n: "↓" if n in LOWER else "→0" if n in ZERO else "" if n in NONE else "↑"  # noqa: E731


def key(n, v):
    return v if n in LOWER else abs(v) if n in ZERO else -v


def ranks(methods, n):
    order = sorted(methods, key=lambda m: key(n, methods[m]["mean"][n]))
    return {m: i + 1 for i, m in enumerate(order)}


def cell(methods, m, n, best, second, std=True):
    mu, sd = methods[m]["mean"][n], methods[m]["std"][n]
    txt = f"{mu:.4f}" + (f" ± {sd:.3f}" if std else "")
    return f"**{txt}**" if m == best else f"<u>{txt}</u>" if m == second else txt


def table(methods, metrics, std=True, with_rank=False):
    head = ["Method", "n"] + [f"{lbl} {ARROW(n)}" for n, lbl in metrics] + (["Avg. rank ↓"] if with_rank else [])
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] * 2 + [":-:"] * (len(head) - 2)) + "|"]
    rk = {n: ranks(methods, n) for n, _ in metrics}
    avg = {m: sum(rk[n][m] for n, _ in metrics) / len(metrics) for m in methods}
    order = sorted(methods, key=lambda m: avg[m]) if with_rank else sorted(methods)
    for m in order:
        row = [m, str(methods[m]["n"])]
        for n, _ in metrics:
            if n in NONE:
                row.append(f"{methods[m]['mean'][n]:.4f}")
                continue
            inv = {v: k for k, v in rk[n].items()}
            row.append(cell(methods, m, n, inv[1], inv.get(2), std))
        if with_rank:
            row.append(f"{avg[m]:.2f}")
        out.append("| " + " | ".join(row) + " |")
    return out


fm_version = S["fusion_metrics"]
L = ["# 🏆 Medical image fusion leaderboard", "",
     f"Objective quality of **{len(next(iter(S['tasks'].values()))['methods'])} published fusion methods** on the "
     "CT–MRI, PET–MRI and SPECT–MRI test splits of this repository, all scored with the same code: "
     f"[**fusion-metrics**](https://github.com/VuVietAnh2309/fusion-metrics) {fm_version} — 35 metrics ported line by line "
     "from the reference MATLAB files and verified to ≤ 1e-12, so the numbers are comparable across papers.", "",
     "**Bold** = best, <u>underline</u> = second best · ↑ higher is better, ↓ lower is better, →0 closest to zero · "
     "values are mean ± sample std over the test images · *Avg. rank* is the mean rank over the eight columns.", ""]
for task, T in S["tasks"].items():
    M = T["methods"]
    L += [f"## {task} ({T['n_test']} test pairs)", ""]
    L += table(M, MAIN, with_rank=True)
    short = [f"{m} ({M[m]['n']} images)" for m in M if M[m]["n"] < T["n_test"]]
    if short:
        L += ["", f"> [!NOTE]\n> Fewer fused outputs than test pairs for: {', '.join(short)} — "
              "their means are over those images only."]
    full = [(n, n.replace("_", "\\_")) for n in M[next(iter(M))]["mean"]]
    L += ["", f"<details><summary>All 35 metrics — {task} (means)</summary>", ""]
    L += table(M, full, std=False)
    L += ["", "</details>", ""]
L += ["## Reading the table", "",
      "- **Low SSIM for MambaDFuse and SwinFusion on PET/SPECT–MRI** is real, not a metric artefact: where both sources "
      "are pure black (about 60 % of a slice), their outputs have a grey background (levels ≈ 12–15 instead of 0). "
      "SSIM's luminance term punishes that offset hard on dark regions (SSIM against the PET source ≈ 0.08 vs 0.5–0.6 "
      "for EMMA / IFCNN), while correlation-based scores (MI, VIF, Q<sup>AB/F</sup>) barely move.",
      "- **SD** is the standard deviation on the [0, 1] scale (`Q_CI`); multiply by 255 for the 0–255 values some papers "
      "print.",
      "- No single metric ranks the methods: entropy (EN) rewards noisy/high-contrast output, MI rewards staying close "
      "to the sources. Report several and say which preset you used.", ""]
L += ["## How these numbers were made", "",
      "- **Pairs:** source A = CT / PET / SPECT, source B = MRI, fused = `fusion_images_color/<method>/<task>/`; only "
      "fused images whose file name is in the test split are scored.",
      "- **Grey levels:** every image is read with `fusion_metrics.read_gray` (MATLAB `imread` + `rgb2gray`), so the "
      "colour PET / SPECT inputs and colour fused outputs are compared on luminance.",
      "- **Excluded:** " + ", ".join(f"{m} ({why}: run on CDDFuse's bundled test images, no pair in common with this "
                                     "split)" for m, why in S["excluded"].items()) + ".",
      "- Per-image scores: [`leaderboard/results/<task>/<method>.csv`](leaderboard/results).", "",
      "Reproduce:", "", "```bash", 'pip install "fusion-metrics>=1.4"',
      "python leaderboard/compute.py --jobs 4     # ~6 min on 6 cores", "python leaderboard/make_table.py", "```", "",
      "Methods: DDFM (Zhao et al., ICCV 2023) · DIDFuse (Zhao et al., IJCAI 2020) · EMMA (Zhao et al., CVPR 2024) · "
      "IFCNN (Zhang et al., Inf. Fusion 2020) · LRFNet · MUFusion (Cheng et al., Inf. Fusion "
      "2023) · MambaDFuse (Li et al., 2024) · NestFuse (Li et al., IEEE TIM 2020) · SwinFusion (Ma et al., IEEE/CAA "
      "JAS 2022). Outputs were produced with each method's public code and released weights.", ""]
open(os.path.join(ROOT, "LEADERBOARD.md"), "w").write("\n".join(L))
print("wrote LEADERBOARD.md")
