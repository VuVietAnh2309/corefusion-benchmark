# Trạng thái thực nghiệm & kết quả

> Cập nhật: 2026-06-13. Pipeline đề xuất (3 thành phần): **MLGF decompose → tổng hợp nền (BG) → LS max-abs + SS CNN-Mamba → cộng tái dựng**.
>
> **BA chế độ nền (BG) — cùng một framework (Mamba luôn đóng băng):**
> - **Proposed-S** (structure): BG = RIME/COA blend tối ưu → mạnh fidelity cạnh/cấu trúc (Qabf/CC/SSIM). Giữ novelty RIME.
> - **Proposed-C** (contrast, analytic): BG = **soft-max p-norm p=8** `(BG_A^8+BG_B^8)^(1/8)` + **g=1.15** + **Fourier amplitude enhancement α=0.25** (giữ phase, đẩy biên độ → nâng EN/SD KHÔNG mất cạnh). `--base-rule softmax --detail-gain 1.15 --fourier-alpha 0.25`.
> - **Proposed-CL** (contrast, **learned base — MỚI, mạnh nhất**): thay base analytic bằng **module nền HỌC** `b_φ(BG_A,BG_B)` (CNN 2 lớp, **5,714 tham số**) cho per-pixel selection `w` + residual có biên, train bằng **soft-MI + EN + SD + anchor gradient** (giữ cạnh), Mamba+LS đóng băng. Output vẫn mượt → cạnh bảo vệ tự nhiên. + g=1.15 + Fourier α=0.25. Code: [exp_learned_base.py](exp_learned_base.py), ckpt `checkpoints/base_learned.pth`.

---

## 0. Môi trường

- Chạy bằng env: `PY=/data/anhvv/envs/mri5090/bin/python` (Python 3.11 + PyTorch 2.x).
- Hạ tầng: 2× GPU NVIDIA RTX 5090.
- Khối Mamba: cài đặt **PyTorch thuần** (parallel selective-scan Hillis–Steele + gradient checkpointing) — [detail/mamba_torch.py](detail/mamba_torch.py); kiểm chứng khớp scan tuần tự tham chiếu (sai số ~1e-6).

---

## 1. Tổng quan — trạng thái 4 RQ

| RQ | Nội dung | Trạng thái |
|----|----------|-----------|
| RQ1 | Decomposition ablation (MLGF vs GF/DWT…) | ✅ có số liệu (EXPERIMENT.md §3.1) |
| RQ2 | Base optimizer (RIME vs COA) | ✅ `results/ablation_metrics.json` |
| RQ3 | Detail network ablation (C1→C4) | ✅ `results/ablation_metrics.json` |
| RQ4 | So sánh SOTA trên 3 dataset | ✅ `results/rq4_metrics.json` |

Triết lý: **phân vai theo tần số** — mỗi thành phần fusion bằng toán tử phù hợp:
BG (nền mượt) → RIME/COA blend tối ưu; LS (cấu trúc) → max-abs (giữ tương phản); SS (chi tiết) → mạng CNN-Mamba.

---

## 2. Checkpoint (train 60 epoch, 2 GPU song song)

| Biến thể | `--variant` | Checkpoint | best loss |
|----------|-------------|-----------|-----------|
| C4 full | `full` | `checkpoints/detail_full_best.pth` | 0.5003 |
| C3 | `c3_sobel_mamba` | `checkpoints/detail_c3_best.pth` | 0.5074 |
| C2 | `c2_sobel` | `checkpoints/detail_c2_best.pth` | 0.5619 |
| C1 | `--no-dl` (max-abs) | — | — |

Mạng train trên **đúng MLGF-SS** của pipeline (decompose full → crop), shift `[0,1]` vào / unshift ra.

---

## 3. Kết quả (metric CHUẨN — port MMIF-CDDFuse, khớp paper; mean/24 ảnh; cao hơn = tốt hơn)

> Quy ước chuẩn: SD/SF/AG raw 0–255, SSIM = tổng (~1.3–1.5), MI nat, VIF = VIFF. Script: [eval_std.py](eval_std.py). JSON: `results/rq4_metrics.json`, `ablation_metrics.json`, `zscore_*.json`.

### RQ4 — Proposed-S / Proposed-C / Proposed-CL vs SOTA — pool ĐẦY ĐỦ (34/34/32 model)

> **Benchmark mở rộng (sân lớn, advisor-verified):** gộp SOTA từ Excel các thầy verify + 3 biến thể của mình → **34/34/32 method**, đo trên **10 thang nhất quán** (EN,SD,SF,AG,MI,VIF,Qabf,SCD,CC,PSNR), **MI theo BIT** (×1.4427). SSIM/FMI bỏ khỏi so chéo (2 evaluator định nghĩa khác). **Đã loại 3 model degenerate** (SWTSWR, DeDNet, FRAC-HCM — SCD ≈ 0 / âm + MI/PSNR ảo cao = gần như copy 1 nguồn). Số liệu: `results/rq4_metrics_extended.json`. Bảng đầy đủ → LaTeX paper (Tables 2–4).

**z-score tổng thể (10 thang, MI bit) — pool 34/34/32 (gồm cả 3 biến thể):**
| Biến thể | CT-MRI (34) | PET-MRI (34) | SPECT-MRI (32) |
|---|---|---|---|
| **Proposed-S** (RIME) | #19 (z+0.15) | #23 (z−0.26) | #21 (z−0.05) |
| **Proposed-C** (soft-max+Fourier) | #8 (z+0.45) | #14 (z+0.32) | #10 (z+0.46) |
| **Proposed-CL** (learned base) | **#2 (z+0.54)** | **#9 (z+0.44)** | **#2 (z+0.70)** |

**Rank từng chỉ số (Proposed-S → Proposed-C → Proposed-CL), /34/34/32:**
| Metric | CT | PET | SPECT |
|---|---|---|---|
| EN   | 24→5→**1** | 31→16→3 | 29→10→2 |
| SD   | 20→8→3 | 26→2→**1** | 25→9→2 |
| SF   | 15→6→7 | 20→4→2 | 13→2→**1** |
| AG   | 11→7→4 | 19→2→**1** | 15→2→**1** |
| SCD  | 17→5→**1** | 20→3→**1** | 24→10→2 |
| Qabf | 6→14→17 | 22→16→15 | 16→12→11 |
| CC   | 5→9→10 | 5→12→15 | 15→21→14 |
| VIF  | 25→26→22 | 28→22→20 | 18→15→8 |
| MI   | 31→29→27 | 33→31→30 | 27→26→22 |
| PSNR | 8→21→33 | 20→23→33 | 10→14→29 |

→ **Proposed-S**: nhỉnh cạnh/tương quan (Qabf #6, CC #5 ở CT), giữa bảng tổng thể.
→ **Proposed-C**: mạnh tần số/thống kê (AG/SF top, SD #1 PET, EN #5 CT nhờ Fourier) → #8/#14/#10.
→ **Proposed-CL** (learned base, **mạnh nhất**): nhấc **đồng thời EN+SD+SCD lên top** (EN #1 CT, SD #1 PET, SCD #1 CT&PET) mà **giữ vương miện cạnh** (AG/SF #1) → **#2/#9/#2** — bước nhảy lớn nhất, chỉ sau nhóm deep end-to-end hạng nặng. **Hạn chế: MI vẫn yếu** (#27/#30/#22 — chỉ nhích raw, rank gần đáy) và **PSNR rớt đáy** (#33/#33/#29, giá của tương phản cao). Đã thử vá PSNR (thêm L1-to-source) nhưng tụt rank → **xoá, giữ CL gốc**.

### RQ3 — Ablation detail net (CT-MRI, base RIME) — Qabf/SSIM (MI bit)
| Variant | Qabf | SSIM | CC | SD | MI(bit) |
|---|---|---|---|---|---|
| C1 no-DL (max-abs) | 0.492 | 1.433 | 0.793 | **78.35** | **2.867** |
| C2 SobelCNN | 0.579 | 1.453 | **0.820** | 71.01 | 2.633 |
| C3 +BiMamba | 0.596 | **1.463** | 0.818 | 71.72 | 2.651 |
| **C4 full** | **0.598** | 1.458 | 0.817 | 71.94 | 2.617 |

→ Mạng học vượt max-abs (Qabf 0.492→0.598, +22%), tăng đơn điệu C1<C2<C3<C4. C1 cho SD/MI thô cao hơn (đánh đổi).

### RQ2 — Base optimizer (CT-MRI): RIME ≈ COA
RIME nhỉnh cấu trúc (Qabf 0.598, SSIM 1.458, CC 0.817); COA nhỉnh thông tin (EN 4.711, SD 75.4, MI 2.682 bit). Sát nhau (base chỉ fuse BG mượt).

---

## 4. Quy trách điểm yếu & hướng cải thiện (đã làm)

**Thí nghiệm quy trách (CT-MRI, giữ LS=max-abs + SS=Mamba, chỉ đổi luật BG):** xác nhận
nhóm yếu MI/EN/SD **bắt nguồn từ BG-blend**, KHÔNG phải Mamba (RQ3: C1 max-abs không-Mamba
còn cho SD/MI thô CAO hơn C4). Đổi cách tổng hợp NỀN kéo z-score CT #19→#8 (analytic soft-max+Fourier) → **#2 (learned base CL)** trên sân 34 model mà KHÔNG đụng Mamba.
→ Sinh ra **Proposed-C** (đã tích hợp `pipeline.base_rule="softmax"` + `fourier_alpha=0.25`, đo lại §3 qua [finalize_proposedC.py](finalize_proposedC.py)). Script quy trách:
[exp_base.py](exp_base.py), [exp_base_all.py](exp_base_all.py), [exp_fourier.py](exp_fourier.py) (kết quả `results/exp_base*.json`).

→ ✅ **(ĐÃ LÀM) Hướng B — module nền HỌC (Proposed-CL):** hiện thực hoá đúng "future work" — module `b_φ` học fuse BG (Mamba đóng băng), loss soft-MI+EN+SD+anchor cạnh. **Nhấc EN/SD/SCD lên top, giữ cạnh → z-rank #2/#9/#2** (từ #8/#14/#10 của C). Code [exp_learned_base.py](exp_learned_base.py).

**Còn lại:**
- **MI vẫn là chỉ số khó nhất** (CL #27/#30/#22 — chỉ nhích raw, rank gần đáy). Cú nhảy z-rank của CL đến từ EN/SD/SCD, KHÔNG phải MI. Muốn nhích MI thật cần **fusion mức feature** (không phải decompose-cộng) — để future work.
- **PSNR rớt đáy ở CL** (#33/#33/#29) — giá của tương phản cao. Đã thử vá (thêm L1-to-source, w_l1∈{1,2.5}) → PSNR hồi nhưng **EN/SD/SCD tụt → z-rank tệ hơn** → xoá, giữ CL gốc.
- ✅ Figure định tính (S/C/CL, 3 dataset) → `research/latex/springer/qualitative.png` (Fig 2, montage 5 cột).

---

## 5. Lệnh tái lập
```bash
PY=/data/anhvv/envs/mri5090/bin/python
# Train 2 GPU song song (60ep): full+C2 trên GPU0, C3 trên GPU1
bash scripts/train_2gpu_5090.sh
# Inference Proposed-S (RIME blend base) — 1 job/card
CUDA_VISIBLE_DEVICES=0 $PY experiment/infer.py --algo rime --dataset CT-MRI
# Inference Proposed-C (soft-max p8 + detail_gain 1.15 + Fourier α=0.25) — nhanh (~0.18s/ảnh), bỏ qua RIME
for ds in CT-MRI PET-MRI SPECT-MRI; do
  CUDA_VISIBLE_DEVICES=0 $PY experiment/infer.py --base-rule softmax --detail-gain 1.15 --fourier-alpha 0.25 --tag C --dataset $ds \
    --ckpt experiment/checkpoints/detail_full_best.pth
done
# Train + eval Proposed-CL (learned base, Mamba đóng băng) — mạnh nhất #2/#9/#2
CUDA_VISIBLE_DEVICES=0 $PY experiment/exp_learned_base.py --epochs 12   # train b_φ + auto-eval z-rank
# (ckpt: checkpoints/base_learned.pth; ảnh fused: results/<ds>/Proposed_CL/)
# Eval CHUẨN (đo lại mọi method) + z-score (gồm Proposed-S & Proposed-C)
CUDA_VISIBLE_DEVICES="" $PY experiment/eval_std.py
CUDA_VISIBLE_DEVICES="" $PY experiment/eval_zscore.py
```

## 6. Map biến thể ablation (RQ3)
| Biến thể | `--variant` | Module bật |
|----------|-------------|-----------|
| C1 | `--no-dl` | không mạng (max-abs) |
| C2 | `c2_sobel` | SobelCNN |
| C3 | `c3_sobel_mamba` | SobelCNN + BiMamba |
| C4 | `full` | SobelCNN + EdgeAttn + BiMamba + FEB |
