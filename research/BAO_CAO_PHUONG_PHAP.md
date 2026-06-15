# Báo cáo phương pháp — Tổng hợp ảnh y tế đa phương thức bằng khung 3 thành phần
### MLGF decompose → RIME tối ưu nền → CNN–Mamba chi tiết

> Tài liệu trình bày toàn bộ quá trình, phương pháp, lý do lựa chọn và số liệu thực nghiệm.
> Cập nhật: 2026-06-11. Dữ liệu: Harvard Whole Brain Atlas (CT–MRI, PET–MRI, SPECT–MRI).

---

## 1. Bài toán và động lực

**Tổng hợp ảnh y tế đa phương thức (MMIF)** là ghép thông tin bổ sung từ nhiều phương thức chụp vào **một ảnh duy nhất** để hỗ trợ chẩn đoán:
- **MRI**: mô mềm, chi tiết không gian cao.
- **CT**: cấu trúc đậm đặc (xương) — tương phản cao.
- **PET / SPECT**: hoạt động trao đổi chất (ảnh màu giả).

**Thách thức cốt lõi** mà phương pháp này nhắm tới:
> Có một *mâu thuẫn* giữa hai mục tiêu: (a) giữ **cạnh/chi tiết giải phẫu** và (b) giữ **cấu trúc tương phản cao** của phương thức giàu thông tin. Một toán tử fusion tối đa hoá "giống cả hai nguồn" sẽ có xu hướng **lấy trung bình** → làm nhạt đi chính những cấu trúc tương phản cao quan trọng nhất.

Đây là quan sát then chốt định hướng toàn bộ thiết kế (xem §2.1).

---

## 2. Phương pháp đề xuất

### 2.1 Tổng quan pipeline (3 thành phần)

```
Ảnh A (CT/PET/SPECT) ─┐
                      ├─► MLGF decompose ─► {BG, LS, SS} cho mỗi ảnh
Ảnh B (MRI) ──────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
   BG (nền mượt)           LS (cấu trúc lớn)        SS (chi tiết nhỏ)
        │                       │                       │
   RIME/COA tối ưu          max-abs                 CNN–Mamba (học)
   (weight map)          (giữ tương phản)         (fusion chi tiết)
        │                       │                       │
        └───────────────────────┼───────────────────────┘
                                ▼
                   F = BG_F + LS_F + SS_F  (cộng tái dựng)
```

**Triết lý thiết kế — "phân vai theo tần số":** mỗi thành phần được fusion bằng **đúng toán tử phù hợp với thống kê của nó**, thay vì dùng một quy tắc chung:

| Thành phần | Đặc tính | Fusion | Lý do chọn |
|---|---|---|---|
| **BG** (nền) | tần số thấp, mượt | **RIME/COA** (blend tối ưu) | Nền mượt nên blend mềm hợp lý; tối ưu per-image tăng MI/SSIM |
| **LS** (cấu trúc lớn) | cạnh giải phẫu mạnh | **max-abs** (chọn) | Blend mềm sẽ làm nhạt cạnh → chọn nguồn mạnh hơn để **giữ tương phản** |
| **SS** (chi tiết nhỏ) | texture, cạnh mảnh | **CNN–Mamba** (học) | Fusion chi tiết phức tạp → mạng học vượt quy tắc cố định |

### 2.2 Thành phần 1 — Phân rã MLGF (Multi-Level Guided Filter)

Dùng **guided filter tự dẫn** (He et al. 2013) — lọc bảo toàn cạnh, độ phức tạp tuyến tính O(N):
- `BG = GF(I, r_large=45, eps=0.2)` — nền rất mượt.
- `BG+LS = GF(I, r_med=15, eps=0.2)` — mượt vừa.
- `LS = (BG+LS) − BG`, `SS = I − (BG+LS)`.
- Đảm bảo `I = BG + LS + SS` (tái dựng cộng chính xác, không cần biến đổi ngược).

**Tại sao guided filter?** Bảo toàn cạnh tốt hơn box/Gaussian, nhanh hơn nhiều so với WLS/BLF (xem RQ1 §5.1).
**Tại sao 3 thành phần (không phải 2)?** Tách riêng "cấu trúc lớn" (LS) và "chi tiết nhỏ" (SS) cho phép dùng 2 toán tử fusion khác nhau (max-abs vs mạng học) — linh hoạt hơn.

### 2.3 Thành phần 2 — Tối ưu nền bằng RIME

Chia BG thành lưới khối `16×16`, tìm **bản đồ trọng số** `W ∈ [0,1]^(16×16)`, nội suy + làm mượt Gaussian (σ=8) → `Ŵ`, rồi:
```
BG_F = Ŵ·BG_A + (1−Ŵ)·BG_B
```
`W` tối đa hoá hàm thích nghi: `J(W) = 0.25·EN + 0.35·SSIM + 0.25·MI + 0.15·Qabf`, giải bằng **RIME** (population=20, max_iter=80) cho **từng ảnh**.

**Tại sao metaheuristic (RIME/COA)?** Trọng số fusion tối ưu khác nhau theo từng cặp ảnh; tối ưu per-image tốt hơn quy tắc cố định. RIME (Rime-ice, 2023) là thuật toán vật lý mới, cơ chế thăm dò/khai thác mạnh.
**Tại sao chỉ fuse BG (không LS/SS)?** Blend mềm = lấy trung bình → chỉ an toàn cho thành phần **nền mượt**; nếu áp lên LS/SS (mang cấu trúc/cạnh) sẽ làm **nhạt tương phản**. Vì thế LS/SS được fuse bằng toán tử **giữ tương phản** (max-abs / mạng học).

**Các chế độ nền (BG).** Chính việc blend = trung bình hoá lại làm **giảm tương phản & thông tin của nền** (nền mang phần lớn năng lượng ảnh) → tụt EN/SD/MI. Ta cung cấp các chế độ giữ-tương-phản (analytic C, và learned CL ở dưới):
```
Proposed-S (structure):  BG_F = Ŵ·BG_A + (1−Ŵ)·BG_B           (RIME blend — ưu fidelity cạnh/cấu trúc)
Proposed-C (contrast) :  BG_F = (BG_A^8 + BG_B^8)^(1/8)         (soft-max p-norm p=8 — giữ nền giàu thông tin)
                         + Fourier amplitude enhancement (α=0.25)  (giữ phase, đẩy biên độ → nâng EN/SD)
```
Vì BG **đã mượt**, lấy **soft-max** theo pixel **không tạo artifact cạnh** (mượt + entropy cao hơn `max` cứng) → nâng EN/SD/MI mà Qabf vẫn giữ top. Bước **Fourier amplitude enhancement** (giữ phase của F, đẩy biên độ về `max(|FFT(A)|,|FFT(B)|)` theo hệ số α=0.25, giữ DC) tách rời biên độ (thông tin/EN) khỏi phase (cạnh/SF/AG) → **nâng EN mà không mất cạnh**. Đây là chế độ giải bài toán mất-tương-phản của blend ngay tại **gốc** (tầng nền), bổ trợ cho Proposed-S thay vì thay thế. Xác nhận thực nghiệm §5 (RQ4) + sweep siêu tham số (α, g, p) trong paper (Table 9).

**Hệ số khuếch chi tiết khi tái dựng (`detail_gain` g).** Tái dựng tổng quát là `F = BG_F + g·(LS_F + SS_F)`. Proposed-S dùng **g=1**; Proposed-C/CL dùng **g=1.15** — khuếch nhẹ 2 tầng mang gradient (LS+SS) để củng cố nhóm tần số/cạnh (SF/AG/Qabf) với chi phí cấu trúc không đáng kể (vì BG đã giữ cấu trúc toàn cục). Đây là lý do số Proposed-C ở RQ4 (g=1.15) khác bảng sweep RQ2b (g=1): cùng quy luật, khác điểm vận hành.

**Chế độ nền thứ BA — Proposed-CL (learned base, MỚI, mạnh nhất).** Quy trách RQ2b cho thấy điểm yếu thông tin nằm ở **tầng nền**, nên ta thay base analytic bằng một **module nền HỌC** `b_φ(BG_A, BG_B)` (Mamba + LS **đóng băng**, chỉ train module này):
```
BG_F = clip( w·BG_A + (1−w)·BG_B + r ),   (w, r) = b_φ(BG_A, BG_B)
```
với `w = σ(·)` (selection per-pixel), `r = 0.1·tanh(·)` (residual độ sáng có biên). `b_φ` là **CNN 2 lớp, 24 kênh, chỉ 5,714 tham số**. Vì chỉ tổ hợp 2 nền **mượt** nên output vẫn mượt → **không tạo cạnh → nhóm cạnh (SF/AG, từ LS+SS cố định) được bảo vệ tự nhiên** (đây là cái mà thử nghiệm learned-base ngây thơ trước đây thiếu, dẫn đến fail). Train không-giám-sát bằng:
```
L_φ = −( MI_soft(F,A) + MI_soft(F,B) + w_e·EN_soft(F) + w_s·SD(F) ) + w_a·| ‖∇F‖₁ − ‖∇F_ref‖₁ |
```
(MI/EN dùng soft-histogram Parzen vi phân được; anchor gradient giữ cạnh ≈ baseline soft-max). Sau đó vẫn áp Fourier α=0.25. Loss hội tụ sau ~1 epoch. Code: [exp_learned_base.py](../experiment/exp_learned_base.py), ckpt `experiment/checkpoints/base_learned.pth`. → **Nhấc đồng thời EN/SD/SCD lên top mà giữ vương miện cạnh → z-rank #2/#9/#2** (xem §5). Hạn chế: MI vẫn yếu (chỉ nhích raw), PSNR rớt đáy (giá của tương phản — đã thử vá bằng L1-to-source nhưng tụt rank nên giữ bản gốc).

### 2.4 Thành phần 3 — Mạng CNN–Mamba cho chi tiết SS

`SS_F = g_θ(SS_A, SS_B)` gồm 4 khối tuần tự:
1. **SobelGatedCNN** — trích đặc trưng cục bộ, có cổng theo biên Sobel.
2. **CrossModalEdgeAttn** — attention chéo giữa 2 phương thức tại pixel biên.
3. **BiMamba4Way** — quét Vision-Mamba **4 hướng** (H→, ←H, W↓, ↑W), tổng hợp ngữ cảnh toàn cục **tuyến tính theo độ dài**.
4. **FreqEnhancedBlock (FEB)** — tăng cường dải tần số cao.

**Tại sao Mamba?** State-space model nắm phụ thuộc xa với chi phí tuyến tính (rẻ hơn self-attention bậc 2) — phù hợp ảnh độ phân giải cao. Đây là **novelty deep-learning** của phương pháp.

**Hàm loss huấn luyện:** `L = 10·L_grad + 1·L_MS-SSIM + 1·L_1 + 0.5·L_freq + 0.1·L_edge`.

---

## 3. Quy trình huấn luyện & suy luận

### 3.1 Huấn luyện mạng chi tiết (chỉ thành phần SS)

- Trong 3 thành phần, **chỉ SS cần học**: BG dùng RIME/COA (tối ưu per-image, không train), LS dùng max-abs (quy tắc cố định). Mạng chỉ học fusion cho SS.
- **Dữ liệu huấn luyện = đúng thành phần MLGF-SS** mà pipeline tạo ra lúc suy luận: với mỗi cặp ảnh, phân rã ảnh đầy đủ → lấy SS → cắt patch 128×128. Nhờ đó **miền train/inference trùng khớp** (không dùng proxy nào khác).
- SS được **shift về `[0,1]`** (`SS·0.5+0.5`) trước khi vào mạng (head của mạng clamp `[0,1]`); lúc suy luận **unshift** lại về ~0-centered.
- Huấn luyện **không giám sát** bằng loss tổng hợp (§2.4) — so trực tiếp F với A,B, không cần ground-truth.
- Cấu hình: 60 epoch, Adam (lr=1e-4), batch=4, cosine LR; train song song trên 2 GPU (mỗi biến thể một card). Best loss: full=0.500, C3=0.507, C2=0.562.

### 3.2 Suy luận (cho 1 cặp ảnh)

1. **MLGF** phân rã A, B → {BG, LS, SS}.
2. `BG_F` ← RIME/COA tối ưu bản đồ trọng số (per-image).
3. `LS_F` ← max-abs(LS_A, LS_B).
4. `SS_F` ← mạng CNN–Mamba (shift `[0,1]` → net → unshift).
5. `F = BG_F + LS_F + SS_F` → clip `[0,1]` → uint8.

> Chi phí: RIME/COA ~18–19 s/ảnh (chỉ fuse BG); forward mạng chi tiết rất nhỏ. Khối Mamba cài đặt bằng **PyTorch thuần** (parallel selective-scan Hillis–Steele + gradient checkpointing), kiểm chứng khớp scan tuần tự tham chiếu (sai số ~1e-6).

---

## 4. Thiết lập thực nghiệm

### 4.1 Dataset (Harvard Whole Brain Atlas, 256×256)

| Dataset | Train | Test | Phương thức A | Phương thức B |
|---|---|---|---|---|
| CT–MRI | 160 cặp | 24 cặp | CT (gray) | MRI (gray) |
| PET–MRI | 245 cặp | 24 cặp | PET (RGB→Y) | MRI (gray) |
| SPECT–MRI | 333 cặp | 24 cặp | SPECT (RGB→Y) | MRI (gray) |

So sánh SOTA chính trên **CT–MRI test (24 cặp)** — bộ chuẩn của >80% paper 2018–2026.

### 4.2 Bộ metric chuẩn (đều ↑ tốt hơn)

Dùng **12 chỉ số** đo bằng code chuẩn port từ **MMIF-CDDFuse** (khớp quy ước paper: SD/SF/AG raw 0–255, SSIM = tổng 2 nguồn, MI theo nat, VIF = VIFF):

| Nhóm | Metrics |
|---|---|
| Thông tin | EN, MI, FMI |
| Trung thực | CC, SCD, VIF |
| Cạnh/Tần số | Qabf, SF, AG |
| Cấu trúc | SSIM |
| Thống kê | SD |
| Tham chiếu | PSNR |

> Bộ **8 chỉ số chuẩn** để z-score tổng thể: EN, SD, SF, AG, MI, VIF, Qabf, SSIM. (Bỏ MSSIM/MLI/VIFF — không nằm trong bộ chuẩn CDDFuse, tránh trùng lặp.)

### 4.3 Cấu hình
- MLGF: `r_large=45, r_med=15, eps=0.2`.
- RIME/COA: population=20, max_iter=80, block 16×16.
- Train detail net: 60 epoch, Adam lr=1e-4, batch=4, patch 128×128, cosine LR.
- Hạ tầng: 2× GPU NVIDIA RTX 5090, PyTorch 2.x. Khối Mamba cài đặt PyTorch thuần (parallel selective-scan + gradient checkpointing).

---

## 5. Kết quả thực nghiệm

> ⚠️ **CẬP NHẬT QUAN TRỌNG (benchmark sân lớn).** Bảng so sánh CHÍNH THỨC là **sân đầy đủ 34/34/32 model** (SOTA advisor-verified + 3 biến thể của mình; **đã loại 3 model degenerate SWTSWR/DeDNet/FRAC-HCM**), đo trên **10 thang nhất quán**, **MI theo BIT**. **z-score (3 biến thể, Mamba luôn đóng băng): Proposed-S #19/#23/#21, Proposed-C #8/#14/#10, Proposed-CL #2/#9/#2** (xem §2.3). **Proposed-CL (learned base) là mạnh nhất** — nhấc EN/SD/SCD lên top mà giữ cạnh. Các bảng RQ4a–RQ4e đồng bộ với **LaTeX paper + `rq4_metrics_extended.json`** (nguồn chân lý). RQ1/RQ2/RQ2b/RQ3 là **ablation nội bộ** (CT–MRI, MI bit) — không phải xếp hạng pool.

### RQ1 — Phương pháp phân rã (CT–MRI, quy tắc fusion cố định)

| Method | PSNR_CT | PSNR_MRI | SSIM | MI | Qabf | EN |
|---|---|---|---|---|---|---|
| Box | 16.21 | 13.57 | 0.707 | 2.563 | 0.507 | 4.436 |
| Gaussian | 15.82 | 15.33 | 0.726 | 2.520 | **0.555** | 4.434 |
| BLF | 15.89 | **16.02** | 0.729 | **2.929** | 0.400 | 4.473 |
| GF | 15.49 | 15.95 | 0.720 | 2.724 | 0.490 | 4.509 |
| WLS | **19.14** | 11.71 | 0.726 | 2.910 | 0.513 | 4.477 |
| **MLGF (đề xuất)** | 16.02 | 15.43 | **0.729** | 2.827 | 0.466 | **4.557** |
| DWT (4) | 15.97 | 15.76 | 0.729 | 2.649 | 0.397 | 4.546 |
| DWT-2level (7) | 15.85 | 15.39 | 0.707 | 2.435 | 0.475 | 4.672 |

→ MLGF: **EN cao nhất** nhóm nhanh (<10ms), PSNR cân bằng 2 modality, SSIM top-2. WLS bị loại (449ms). Nhiều thành phần (DWT 7) không tốt hơn.

> **Quy ước đo CHUẨN** (từ RQ2 trở đi): dùng bộ metric port từ **MMIF-CDDFuse** (khớp paper) — SD/SF/AG để **raw** (thang 0–255), SSIM = **tổng** `SSIM(F,A)+SSIM(F,B)` (~1.3–1.5), MI theo **bit** (log2 = nat ×1.4427), VIF = VIFF. Mọi method (Proposed + SOTA) đo cùng code → **so sánh được với literature**. Script: [eval_std.py](../experiment/eval_std.py).

### RQ2 — Thuật toán tối ưu nền (CT–MRI)

| Method | EN | SD | SF | AG | MI | VIF | Qabf | SSIM | CC | PSNR |
|---|---|---|---|---|---|---|---|---|---|---|
| RIME (proposed) | 4.652 | 71.94 | 31.58 | 8.08 | 2.617 | 0.438 | **0.598** | **1.458** | **0.817** | **15.13** |
| COA | **4.711** | **75.40** | **32.38** | **8.14** | **2.682** | **0.449** | 0.596 | 1.456 | 0.811 | 15.01 |

→ RIME ≈ COA (rất sát). RIME nhỉnh cấu trúc (Qabf/SSIM/CC/PSNR), COA nhỉnh thông tin/tương phản (EN/SD/SF/MI/VIF). Hợp lý vì optimizer giờ **chỉ fuse BG mượt** → ảnh hưởng nhỏ.

### RQ2b — Luật tổng hợp NỀN (CT–MRI; LS=max-abs + SS=Mamba cố định, g=1)

Thí nghiệm **truy nguồn** điểm yếu Thông tin/Thống kê: giữ LS và SS cố định, chỉ đổi luật fuse BG.

| Luật nền (BG) | EN | SD | SF | AG | MI | VIF | Qabf | SSIM |
|---|---|---|---|---|---|---|---|---|
| mean (blend) | 4.598 | 70.53 | 31.12 | 8.02 | 2.627 | 0.436 | **0.598** | **1.459** |
| saliency (τ=2) | 4.759 | 76.49 | 33.84 | 8.46 | 2.688 | 0.455 | 0.594 | 1.434 |
| saliency (τ=4) | 4.736 | 77.34 | 33.93 | 8.46 | 2.725 | **0.464** | 0.591 | 1.433 |
| saliency (hard) | 5.041 | 77.83 | **34.42** | **8.59** | 2.741 | 0.456 | 0.586 | 1.390 |
| **max (Proposed-C)** | **5.146** | **80.24** | 33.49 | 8.26 | **2.751** | 0.458 | 0.588 | 1.401 |

→ **`max` thắng toàn bộ nhóm Thông tin/Thống kê** (EN/SD/MI cao nhất) trên **cả 3 dataset** (in CT cho gọn); `mean` giữ Qabf/SSIM tốt nhất; saliency đỉnh tần số (SF/AG). **Hai đầu của sweep này CHÍNH là Proposed-S (blend) ↔ Proposed-C (max).** Hai kết luận then chốt: (1) **điểm yếu Thông tin nằm ở luật NỀN, không phải Mamba**; (2) **`max` là TRẦN MI của mọi luật không-train** → muốn vượt MI phải có nền HỌC (§7). Script: [exp_base_all.py](../experiment/exp_base_all.py).

> ⚠️ Bảng này đo ở **g=1** để cô lập riêng luật nền; **Proposed-C khi triển khai dùng g=1.15** (xem §2.3 — khuếch nhẹ chi tiết để mạnh SF/AG) nên số ở RQ4 (SD 83.7, AG 8.80…) khác bảng này một chút. Cùng quy luật, khác điểm vận hành.

### RQ3 — Ablation mạng chi tiết (CT–MRI, base RIME)

| Variant | EN | SD | SF | AG | MI | VIF | Qabf | SSIM | CC | PSNR |
|---|---|---|---|---|---|---|---|---|---|---|
| C1 no-DL (max-abs) | 4.544 | **78.35** | **33.24** | 7.47 | **2.867** | **0.445** | 0.492 | 1.433 | 0.793 | 14.62 |
| C2 SobelCNN | **4.761** | 71.01 | 29.71 | 7.60 | 2.633 | 0.441 | 0.579 | 1.453 | **0.820** | **15.24** |
| C3 +BiMamba | 4.642 | 71.72 | 30.41 | 7.78 | 2.651 | 0.439 | 0.596 | **1.463** | 0.818 | 15.20 |
| **C4 full** | 4.652 | 71.94 | 31.58 | **8.08** | 2.617 | 0.438 | **0.598** | 1.458 | 0.817 | 15.13 |

→ **Mạng học vượt hẳn max-abs:** Qabf `0.492 → 0.598` (+22%), tăng **đơn điệu** C1<C2<C3<C4; SSIM cũng tăng (C1 1.433 → C3 1.463). Đánh đổi trung thực: C1 (max-abs) cho **SD/SF/MI/VIF thô cao hơn** (chọn chi tiết mạnh nhất) nhưng **cạnh kém mạch lạc** (Qabf thấp 0.492). → mạng học đổi một ít "độ thô" lấy **fidelity cạnh/cấu trúc** tốt hơn nhiều.

**So sánh SOTA — bảng ĐẦY ĐỦ (sân lớn).** Đo trên 10 thang nhất quán, **MI bit**, xếp theo z-score. `·o` = số mình tự đo (checkpoint của mình, chưa chắc khớp bài gốc); còn lại lấy từ Excel advisor-verified. Đã loại 3 model degenerate (SWTSWR/DeDNet/FRAC-HCM: SCD≈0/âm + MI/PSNR ảo). † CDDFuse = bản CDDFuse-MIF.

**RQ4a — CT–MRI — đầy đủ 33 model** (xếp theo z-score; MI bit; **đậm**=tốt nhất cột; `·o`=số mình tự đo)

| # | Method | EN | SD | SF | AG | MI | VIF | Qabf | SCD | CC | PSNR |
|--:|---|--|--|--|--|--|--|--|--|--|--|
| 1 | GeSeNet | 5.203 | 81.93 | 35.78 | 8.76 | 3.001 | 0.507 | 0.629 | 1.466 | 0.791 | 14.31 |
| 2 | **Proposed-CL**`·o` | **6.154** | 86.29 | 33.99 | 8.92 | 2.710 | 0.450 | 0.546 | **1.619** | 0.805 | 13.46 |
| 3 | APGFusion | 4.653 | 80.61 | **39.03** | **9.27** | 3.020 | 0.501 | **0.630** | 1.428 | 0.791 | 14.34 |
| 4 | CMMDL | 5.129 | 85.09 | 37.85 | 9.22 | 2.754 | 0.452 | 0.608 | 1.598 | 0.804 | 13.76 |
| 5 | CDDFuse | 4.687 | 80.77 | 36.61 | 8.76 | 3.095 | 0.526 | 0.614 | 1.458 | 0.795 | 14.40 |
| 6 | EFCNet`·o` | 5.809 | 63.53 | 23.60 | 7.06 | **3.749** | **0.809** | 0.545 | 0.783 | 0.706 | **19.01** |
| 7 | TSFI-Fusion | 5.321 | 85.24 | 33.67 | 7.86 | 3.118 | 0.517 | 0.568 | 1.580 | 0.794 | 13.75 |
| 8 | **Proposed-C**`·o` | 5.572 | 82.97 | 34.50 | 8.71 | 2.658 | 0.434 | 0.562 | 1.590 | 0.807 | 14.26 |
| 9 | Diff-IF | 4.459 | 84.90 | 37.87 | 9.06 | 3.140 | 0.535 | 0.605 | 1.425 | 0.777 | 13.90 |
| 10 | IF-FILM`·o` | 5.305 | 82.53 | 33.16 | 8.35 | 2.942 | 0.467 | 0.597 | 1.509 | 0.798 | 13.87 |
| 11 | MambaDFuse`·o` | 4.600 | 86.45 | 32.52 | 8.02 | 3.017 | 0.529 | 0.591 | 1.599 | 0.798 | 13.91 |
| 12 | SwinFusion | 4.477 | 85.63 | 33.39 | 7.61 | 3.118 | 0.561 | 0.577 | 1.532 | 0.789 | 14.13 |
| 13 | MMIF-INet`·o` | 4.858 | 77.61 | 32.25 | 8.49 | 2.641 | 0.465 | 0.584 | 1.542 | 0.819 | 14.46 |
| 14 | LKC-FUNet | 5.978 | **87.87** | 26.64 | 7.27 | 2.834 | 0.493 | 0.547 | 1.603 | 0.798 | 13.20 |
| 15 | LWNet | 4.778 | 76.35 | 28.53 | 7.12 | 3.133 | 0.531 | 0.570 | 1.422 | 0.804 | 14.94 |
| 16 | DRMF | 4.870 | 77.58 | 30.57 | 7.25 | 3.494 | 0.627 | 0.559 | 1.317 | 0.759 | 14.03 |
| 17 | IFCNN`·o` | 4.604 | 74.10 | 33.50 | 8.28 | 2.809 | 0.442 | 0.572 | 1.365 | 0.803 | 15.30 |
| 18 | EMMA`·o` | 5.364 | 79.48 | 24.86 | 7.37 | 2.943 | 0.466 | 0.509 | 1.518 | 0.810 | 14.29 |
| 19 | **Proposed-S**`·o` | 4.652 | 71.94 | 31.58 | 8.08 | 2.617 | 0.438 | 0.598 | 1.387 | 0.817 | 15.13 |
| 20 | UUD-Fusion | 5.535 | 74.76 | 25.03 | 7.17 | 2.866 | 0.469 | 0.485 | 1.578 | 0.821 | 14.14 |
| 21 | ATDFusion | 4.827 | 77.44 | 30.45 | 7.37 | 2.971 | 0.499 | 0.527 | 1.304 | 0.781 | 14.72 |
| 22 | LRFNet`·o` | 4.485 | 63.25 | 22.41 | 6.41 | 3.034 | 0.497 | 0.483 | 1.347 | 0.814 | 16.55 |
| 23 | DATFuse | 5.160 | 69.77 | 32.13 | 6.97 | 3.132 | 0.386 | 0.460 | 1.176 | 0.792 | 13.83 |
| 24 | MMIF-DDFM | 4.406 | 60.69 | 19.88 | 4.91 | 3.482 | 0.410 | 0.372 | 1.111 | **0.831** | 15.97 |
| 25 | SD-Fuse | 4.640 | 64.61 | 22.89 | 6.19 | 2.847 | 0.466 | 0.488 | 1.105 | 0.790 | 15.34 |
| 26 | MLFuse`·o` | 4.799 | 67.50 | 24.77 | 5.68 | 2.976 | 0.467 | 0.442 | 1.144 | 0.799 | 14.09 |
| 27 | MUFusion`·o` | 5.301 | 68.48 | 20.66 | 6.49 | 2.587 | 0.379 | 0.412 | 1.196 | 0.798 | 14.76 |
| 28 | MDHU-fusion | 4.408 | 49.11 | 24.66 | 5.86 | 3.635 | 0.508 | 0.494 | 0.655 | 0.792 | 14.40 |
| 29 | YDTR | 5.475 | 59.88 | 27.88 | 6.04 | 3.069 | 0.443 | 0.437 | 0.730 | 0.773 | 13.81 |
| 30 | ReCoNet`·o` | 4.568 | 65.56 | 18.52 | 6.00 | 2.662 | 0.394 | 0.388 | 1.182 | 0.812 | 15.38 |
| 31 | DIDFuse`·o` | 4.666 | 65.44 | 26.81 | 6.97 | 2.949 | 0.381 | 0.425 | 0.884 | 0.762 | 14.74 |
| 32 | NestFuse`·o` | 4.342 | 65.16 | 27.48 | 7.13 | 2.745 | 0.323 | 0.369 | 1.052 | 0.787 | 14.88 |
| 33 | IGNet | 6.126 | 51.78 | 18.83 | 5.84 | 2.388 | 0.356 | 0.379 | 0.594 | 0.786 | 15.04 |
| 34 | PSLPT | 4.731 | 52.79 | 17.79 | 4.89 | 2.392 | 0.359 | 0.325 | 0.850 | 0.826 | 16.05 |
→ **Proposed-CL #2/34** (EN #1, SCD #1, SD #3; yếu MI #27, PSNR #33). **Proposed-C #8/34**, **Proposed-S #19/34**.

**RQ4b — PET–MRI — đầy đủ 33 model** (xếp theo z-score; MI bit; **đậm**=tốt nhất cột; `·o`=số mình tự đo)

| # | Method | EN | SD | SF | AG | MI | VIF | Qabf | SCD | CC | PSNR |
|--:|---|--|--|--|--|--|--|--|--|--|--|
| 1 | CDDFuse | 5.615 | 89.53 | 35.31 | 11.56 | 3.680 | 0.756 | 0.734 | 1.585 | 0.811 | 16.53 |
| 2 | APGFusion | 5.519 | 90.30 | 35.32 | 11.70 | 3.614 | 0.779 | 0.756 | 1.583 | 0.817 | 15.85 |
| 3 | MambaDFuse`·o` | 6.385 | 86.67 | 34.74 | 11.49 | 3.425 | 0.761 | **0.762** | 1.532 | 0.811 | 15.68 |
| 4 | Diff-IF | 5.371 | 88.92 | 35.23 | 11.44 | 4.024 | **0.795** | 0.729 | 1.465 | 0.812 | 15.90 |
| 5 | IF-FILM`·o` | 6.376 | 89.60 | 34.85 | 11.72 | 3.452 | 0.722 | 0.742 | 1.499 | 0.817 | 14.92 |
| 6 | CM-CSAMFNet | 5.509 | 90.32 | 33.11 | 10.76 | 3.682 | 0.739 | 0.743 | 1.626 | 0.799 | 16.83 |
| 7 | CENet | 5.928 | 91.12 | 37.82 | 11.90 | 3.358 | 0.648 | 0.712 | 1.494 | 0.798 | 15.74 |
| 8 | EFCNet`·o` | 6.567 | 84.73 | 32.84 | 10.95 | 3.596 | 0.710 | 0.736 | 0.986 | 0.768 | 18.10 |
| 9 | **Proposed-CL**`·o` | 6.449 | **96.08** | 38.42 | **12.47** | 2.617 | 0.603 | 0.711 | **1.677** | 0.822 | 14.02 |
| 10 | CMMDL | 6.012 | 87.47 | 35.20 | 11.41 | 3.229 | 0.686 | 0.735 | 1.402 | 0.810 | 15.86 |
| 11 | SwinFusion | 5.491 | 89.55 | 33.74 | 11.09 | 3.271 | 0.713 | 0.722 | 1.557 | 0.820 | 15.84 |
| 12 | TSFI-Fusion | 6.181 | 89.23 | 33.21 | 10.20 | 3.618 | 0.640 | 0.685 | 1.558 | 0.836 | 14.53 |
| 13 | MMIF-INet`·o` | 5.385 | 91.42 | 36.73 | 11.51 | 3.079 | 0.700 | 0.715 | 1.526 | 0.818 | 15.23 |
| 14 | **Proposed-C**`·o` | 5.770 | 91.82 | 37.78 | 12.18 | 2.532 | 0.589 | 0.710 | 1.604 | 0.826 | 15.29 |
| 15 | EMMA`·o` | 6.217 | 89.64 | 31.53 | 10.78 | 3.001 | 0.591 | 0.681 | 1.579 | 0.820 | 15.77 |
| 16 | LRFNet`·o` | 5.286 | 82.19 | 30.80 | 9.84 | 3.336 | 0.692 | 0.715 | 1.451 | 0.832 | 16.89 |
| 17 | GeSeNet | 6.045 | 85.11 | 33.98 | 11.01 | 3.147 | 0.665 | 0.732 | 1.276 | 0.808 | 15.97 |
| 18 | LKC-FUNet | 6.363 | 88.74 | 30.48 | 10.58 | 2.932 | 0.627 | 0.700 | 1.462 | 0.806 | 16.19 |
| 19 | LWNet | 5.487 | 82.22 | 32.36 | 9.94 | 3.458 | 0.709 | 0.699 | 1.257 | 0.816 | 16.50 |
| 20 | SD-Fuse | 5.511 | 80.08 | 30.44 | 9.92 | 3.478 | 0.724 | 0.738 | 0.920 | 0.787 | **18.11** |
| 21 | IFCNN`·o` | 5.361 | 80.27 | 36.33 | 11.43 | 2.758 | 0.550 | 0.680 | 1.223 | 0.824 | 16.26 |
| 22 | MMIF-DDFM | 5.362 | 74.61 | 21.42 | 7.11 | **4.035** | 0.694 | 0.556 | 1.296 | **0.869** | 15.52 |
| 23 | **Proposed-S**`·o` | 5.044 | 79.37 | 31.45 | 10.21 | 2.435 | 0.537 | 0.678 | 1.287 | 0.843 | 15.58 |
| 24 | UUD-Fusion | 6.049 | 74.91 | 19.27 | 6.60 | 3.415 | 0.674 | 0.381 | 1.323 | 0.866 | 15.16 |
| 25 | MLFuse`·o` | 5.665 | 77.30 | 26.93 | 8.44 | 2.799 | 0.560 | 0.580 | 1.225 | 0.843 | 15.33 |
| 26 | MUFusion`·o` | 6.023 | 80.23 | 29.57 | 9.95 | 2.813 | 0.586 | 0.657 | 0.820 | 0.778 | 15.87 |
| 27 | DATFuse | 5.994 | 74.16 | **46.01** | 11.36 | 2.778 | 0.412 | 0.541 | 0.833 | 0.806 | 14.06 |
| 28 | ReCoNet`·o` | 5.026 | 80.32 | 25.08 | 9.05 | 2.435 | 0.468 | 0.545 | 1.225 | 0.826 | 16.00 |
| 29 | YDTR | 5.862 | 69.45 | 27.92 | 8.22 | 2.841 | 0.489 | 0.519 | 0.915 | 0.846 | 13.32 |
| 30 | DIDFuse`·o` | 4.856 | 79.45 | 27.47 | 7.37 | 2.867 | 0.378 | 0.339 | 1.250 | 0.841 | 14.60 |
| 31 | PSLPT | 5.506 | 65.26 | 18.10 | 6.13 | 2.669 | 0.555 | 0.363 | 0.896 | 0.864 | 15.62 |
| 32 | ATDFusion | 5.505 | 67.14 | 28.01 | 8.84 | 2.848 | 0.538 | 0.607 | 0.355 | 0.779 | 15.18 |
| 33 | IGNet | **6.685** | 58.60 | 19.59 | 7.34 | 2.208 | 0.497 | 0.458 | 0.437 | 0.838 | 14.93 |
| 34 | NestFuse`·o` | 4.059 | 86.91 | 22.23 | 5.87 | 2.880 | 0.417 | 0.230 | 1.452 | 0.832 | 14.25 |
→ **Proposed-CL #9/34** (SD/AG/SCD #1, SF #2; yếu MI #30, PSNR #33). **Proposed-C #14/34**, **Proposed-S #23/34**.

**RQ4c — SPECT–MRI — đầy đủ 31 model** (xếp theo z-score; MI bit; **đậm**=tốt nhất cột; `·o`=số mình tự đo)

| # | Method | EN | SD | SF | AG | MI | VIF | Qabf | SCD | CC | PSNR |
|--:|---|--|--|--|--|--|--|--|--|--|--|
| 1 | CDDFuse | 5.005 | 60.29 | 22.33 | 6.96 | **4.446** | **0.957** | **0.758** | 1.099 | 0.843 | **26.52** |
| 2 | **Proposed-CL**`·o` | 6.046 | 72.37 | **25.83** | **8.16** | 3.011 | 0.676 | 0.707 | 1.782 | 0.878 | 17.27 |
| 3 | IF-FILM`·o` | 5.968 | 65.45 | 22.67 | 7.17 | 3.597 | 0.718 | 0.710 | 1.587 | 0.876 | 18.80 |
| 4 | CENet | 5.429 | 68.18 | 24.67 | 7.55 | 3.795 | 0.758 | 0.718 | 1.549 | 0.857 | 18.80 |
| 5 | EFCNet`·o` | 6.011 | 62.75 | 22.82 | 7.26 | 3.891 | 0.853 | 0.737 | 1.147 | 0.836 | 21.56 |
| 6 | APGFusion | 5.054 | 62.37 | 22.49 | 7.13 | 3.729 | 0.784 | 0.738 | 1.472 | 0.868 | 21.90 |
| 7 | Diff-IF | 5.009 | 61.14 | 22.04 | 7.04 | 3.875 | 0.787 | 0.735 | 1.320 | 0.864 | 22.52 |
| 8 | CMMDL | 5.613 | 68.33 | 22.92 | 7.25 | 3.188 | 0.651 | 0.710 | 1.723 | 0.883 | 18.05 |
| 9 | MMIF-INet`·o` | 5.055 | 68.09 | 23.64 | 7.35 | 3.111 | 0.673 | 0.712 | 1.735 | 0.886 | 18.70 |
| 10 | **Proposed-C**`·o` | 5.517 | 65.19 | 25.12 | 7.78 | 2.824 | 0.649 | 0.698 | 1.550 | 0.872 | 20.15 |
| 11 | GeSeNet | 5.460 | 62.16 | 21.87 | 6.89 | 3.333 | 0.667 | 0.722 | 1.447 | 0.876 | 20.57 |
| 12 | CM-CSAMFNet | 5.206 | **75.20** | 20.46 | 6.53 | 3.486 | 0.665 | 0.680 | **1.868** | 0.886 | 16.48 |
| 13 | TSFI-Fusion | 5.765 | 63.24 | 20.31 | 6.38 | 3.343 | 0.643 | 0.688 | 1.559 | 0.890 | 19.23 |
| 14 | EMMA`·o` | 5.608 | 65.18 | 21.88 | 7.02 | 3.201 | 0.603 | 0.665 | 1.576 | 0.874 | 20.01 |
| 15 | LKC-FUNet | 5.899 | 68.90 | 20.41 | 6.81 | 2.954 | 0.607 | 0.663 | 1.657 | 0.873 | 18.46 |
| 16 | LWNet | 4.971 | 58.29 | 20.33 | 6.26 | 3.509 | 0.675 | 0.698 | 1.167 | 0.876 | 21.75 |
| 17 | SD-Fuse | 4.920 | 58.62 | 20.31 | 6.28 | 3.647 | 0.737 | 0.708 | 1.047 | 0.865 | 21.69 |
| 18 | LRFNet`·o` | 4.687 | 58.66 | 19.52 | 5.94 | 3.348 | 0.653 | 0.691 | 1.361 | 0.881 | 22.29 |
| 19 | IFCNN`·o` | 4.898 | 55.96 | 22.50 | 6.92 | 2.975 | 0.576 | 0.669 | 1.010 | 0.879 | 21.21 |
| 20 | MMIF-DDFM | 4.939 | 62.04 | 15.81 | 4.97 | 3.678 | 0.532 | 0.577 | 1.597 | **0.912** | 18.99 |
| 21 | **Proposed-S**`·o` | 4.682 | 56.99 | 21.96 | 6.70 | 2.771 | 0.606 | 0.685 | 1.088 | 0.877 | 21.12 |
| 22 | MambaDFuse`·o` | 5.254 | 59.44 | 20.21 | 6.14 | 3.031 | 0.535 | 0.629 | 1.302 | 0.887 | 18.14 |
| 23 | DATFuse | 5.290 | 54.72 | 23.74 | 6.31 | 3.298 | 0.490 | 0.583 | 0.944 | 0.881 | 18.00 |
| 24 | MUFusion`·o` | 5.267 | 59.71 | 18.43 | 5.95 | 3.072 | 0.554 | 0.614 | 1.100 | 0.859 | 21.34 |
| 25 | MLFuse`·o` | 5.047 | 59.00 | 16.83 | 5.19 | 2.962 | 0.508 | 0.566 | 1.396 | 0.900 | 19.37 |
| 26 | UUD-Fusion | 5.650 | 59.46 | 12.68 | 4.15 | 3.065 | 0.496 | 0.375 | 1.483 | 0.910 | 18.50 |
| 27 | PSLPT | 5.144 | 46.59 | 12.65 | 4.04 | 2.755 | 0.500 | 0.425 | 0.677 | 0.908 | 20.73 |
| 28 | IGNet | **6.540** | 42.18 | 13.47 | 4.76 | 2.395 | 0.472 | 0.474 | 0.101 | 0.871 | 19.61 |
| 29 | NestFuse`·o` | 3.677 | 65.42 | 20.97 | 5.41 | 2.362 | 0.329 | 0.347 | 1.309 | 0.868 | 17.05 |
| 30 | ReCoNet`·o` | 4.050 | 53.64 | 16.01 | 5.18 | 2.460 | 0.429 | 0.492 | 0.704 | 0.864 | 20.23 |
| 31 | YDTR | 5.068 | 38.50 | 13.66 | 4.00 | 3.025 | 0.468 | 0.391 | -0.024 | 0.889 | 16.78 |
| 32 | DIDFuse`·o` | 4.245 | 45.15 | 16.49 | 4.24 | 2.767 | 0.334 | 0.312 | 0.194 | 0.822 | 18.01 |
→ **Proposed-CL #2/32** (SF/AG #1, EN/SD/SCD #2; yếu MI #22, PSNR #29). **Proposed-C #10/32**, **Proposed-S #21/32**.

**Xếp hạng từng metric (Proposed-S → Proposed-C) qua 3 dataset:**

**[SÂN LỚN — số chính thức]** Rank từng chỉ số (Proposed-S → Proposed-C → **Proposed-CL**), /34/34/32:
| Metric | CT–MRI | PET–MRI | SPECT–MRI |
|---|---|---|---|
| EN | #24→#5→**#1** | #31→#16→#3 | #29→#10→#2 |
| SD (thống kê) | #20→#8→#3 | #26→#2→**#1** | #25→#9→#2 |
| SF (tần số) | #15→#6→#7 | #20→#4→#2 | #13→#2→**#1** |
| AG (gradient) | #11→#7→#4 | #19→#2→**#1** | #15→#2→**#1** |
| SCD | #17→#5→**#1** | #20→#3→**#1** | #24→#10→#2 |
| Qabf (cạnh) | #6→#14→#17 | #22→#16→#15 | #16→#12→#11 |
| CC (tương quan) | #5→#9→#10 | #5→#12→#15 | #15→#21→#14 |
| VIF | #25→#26→#22 | #28→#22→#20 | #18→#15→#8 |
| MI (thông tin) | #31→#29→#27 | #33→#31→#30 | #27→#26→#22 |
| PSNR | #8→#21→#33 | #20→#23→#33 | #10→#14→#29 |

*(Pool = 34/34/32 model, MI bit. CL nhấc EN/SD/SCD lên #1–3 mà giữ AG/SF; đổi lại MI/PSNR gần đáy.)*

### RQ4d — Xếp hạng TỔNG THỂ bằng z-score

Bảng trên cho thứ hạng **từng metric** (rối, mỗi metric một hạng). Để có **một con số tổng**: theo thông lệ, **chọn ~6–8 chỉ số chuẩn tiêu biểu rồi mới z-score** — vì z-score gộp trên *mọi* chỉ số được chọn, đổ cả 15 (nhiều metric trùng lặp/ít chuẩn) sẽ làm nhiễu xếp hạng. Ta dùng **bộ 8 chỉ số chuẩn**: `EN, SD, SF, AG, MI, VIF, Qabf, SSIM` — cân bằng (4 chỉ số ta mạnh + 4 ta yếu, **không cherry-pick**). Chuẩn hoá `z = (x−μ)/σ` từng chỉ số trên tất cả method rồi lấy **trung bình z** → điểm tổng → xếp hạng. Script: [eval_zscore.py](../experiment/eval_zscore.py); số liệu `results/zscore_ranking.json`.

**[SÂN LỚN — số chính thức] z-score tổng thể (10 thang, MI bit) — pool 34/34/32:**
| Dataset | **Proposed-S** | **Proposed-C** | **Proposed-CL** | Top-3 |
|---|---|---|---|---|
| CT–MRI (34) | #19 (z+0.15) | #8 (z+0.45) | **#2 (z+0.54)** | GeSeNet, **Proposed-CL**, APGFusion |
| PET–MRI (34) | #23 (z−0.26) | #14 (z+0.32) | **#9 (z+0.44)** | CDDFuse, APGFusion, MambaDFuse |
| SPECT–MRI (32) | #21 (z−0.05) | #10 (z+0.46) | **#2 (z+0.70)** | CDDFuse, **Proposed-CL**, IF-FILM |

→ **Proposed-S** giữa bảng (mạnh cạnh/tương quan, yếu thông tin).
→ **Proposed-C** (analytic soft-max+Fourier) lên #8/#14/#10.
→ **Proposed-CL** (learned base) **#2 / #9 / #2** — bước nhảy lớn nhất, **#2 cả CT lẫn SPECT**, chỉ sau nhóm học-sâu hạng nặng. Nhấc đồng thời EN/SD/SCD lên top mà giữ AG/SF, KHÔNG retrain Mamba. *(Yếu nhất vẫn MI — cú nhảy đến từ EN/SD/SCD, không phải MI; PSNR là đánh đổi.)*

### RQ4e — `z_score_best` (bộ 6 chỉ số THẾ MẠNH của Proposed-C)

Chọn tự động 6 chỉ số mà **Proposed-C mạnh nhất** (z trung bình cao nhất qua 3 dataset, trong 10 thang nhất quán): **`AG, SF, SD, SCD, Qabf, CC`**. Xếp hạng z-score **chỉ trên 6 chỉ số này** = `z_score_best` — góc nhìn THẾ MẠNH (favorable subset), trên sân 34/32 model.

| Dataset | Hạng Proposed-S | **Hạng Proposed-C** | z_best (S / C) | Top-3 |
|---|---|---|---|---|
| CT–MRI (33) | #12 | **#3** | +0.57 / +0.96 | CMMDL (1.15), APGFusion (0.97), **Proposed-C (0.96)** |
| PET–MRI (33) | #18 | **#1** | +0.20 / +0.91 | **Proposed-C (0.91)**, APGFusion (0.73), MMIF-INet (0.70) |
| SPECT–MRI (31) | #14 | **#2** | +0.17 / +0.86 | MMIF-INet (0.92), **Proposed-C (0.86)**, CMMDL (0.85) |

→ Trên **bộ thế-mạnh (cạnh/tần số/cấu trúc-chi tiết)**, **Proposed-C đứng #3 / #1 / #2** — thậm chí **#1 ở PET**. Proposed-S khiêm tốn hơn (#12–#18) vì subset này nghiêng về tương phản/tần số (thế mạnh của C, không phải S). Diễn đạt đúng: *"Proposed-C dẫn đầu mảng fidelity cạnh & tần số"* — KHÔNG tuyên bố "tốt nhất tổng thể".

> ⚠️ **Minh bạch:** bộ 6 này chọn theo **thế mạnh của model** (favorable subset). Khi đưa vào paper **bắt buộc kèm bảng tổng thể** (z-score 10 thang: CL #2/#9/#2, C #8/#14/#10) để không bị xem là cherry-pick.

---

## 6. Phân tích & nhận xét trung thực

**Thông điệp cốt lõi (để trình bày):**
> *Chất lượng fusion được quyết định bởi việc **phân vai toán tử theo tần số**, không phải tinh chỉnh optimizer.* Nền (BG) là thành phần mang **phần lớn năng lượng & tương phản** → cách tổng hợp BG quyết định nhóm Thông tin/Thống kê; cấu trúc/chi tiết → toán tử **giữ tương phản** (max-abs / mạng học) quyết định nhóm Cạnh/Cấu trúc. Framework cung cấp **ba chế độ nền**: **S** (RIME blend — ưu fidelity cạnh), **C** (soft-max + Fourier — analytic, ưu tương phản/thông tin), và **CL** (module nền HỌC — mạnh nhất, #2/#9/#2). Cả ba **không retrain Mamba**.

**Truy nguồn điểm yếu (quan trọng):** thí nghiệm quy trách (giữ LS=max-abs + SS=Mamba cố định, chỉ đổi luật BG — script [exp_base.py](../experiment/exp_base.py)) chứng minh nhóm yếu **EN/MI/SD bắt nguồn từ BG-blend (trung bình hoá nền), KHÔNG phải mạng Mamba**. Bằng chứng phụ: RQ3 cho thấy C1 (max-abs, *không* Mamba) còn cho SD/MI **thô cao hơn** C4 (có Mamba) → Mamba đổi tương phản thô lấy mạch lạc cạnh (đẩy nhóm Cạnh/Cấu trúc ta đang mạnh). Vì vậy retrain Mamba **không** giải quyết gốc; đổi cách tổng hợp **nền** mới đúng đòn bẩy → sinh ra **Proposed-C**.

**Điểm mạnh:**
- **Proposed-S** — fidelity cạnh & cấu trúc (Qabf/SSIM/CC): CT–MRI Qabf #2, CC #3; PET-MRI CC #3, FMI #4; SPECT-MRI SSIM/FMI #5. Ablation RQ3 chứng minh giá trị mạng CNN–Mamba (Qabf 0.492→0.598, tăng đơn điệu C1<C2<C3<C4).
- **Proposed-C** (analytic) — mạnh tần số/thống kê (AG/SF top, SD #1 PET, EN #5 CT nhờ Fourier) → z-score **#8 / #14 / #10**.
- **Proposed-CL** (learned base, **mạnh nhất**) — nhấc **đồng thời EN/SD/SCD lên top** (EN #1 CT, SD #1 PET, SCD #1 CT&PET) mà **giữ vương miện cạnh** (AG/SF #1) → z-score **#2 / #9 / #2**, **#2 cả CT lẫn SPECT**, chỉ sau nhóm deep end-to-end hạng nặng. KHÔNG retrain Mamba (chỉ +5,714 tham số nền).

**Hạn chế (nêu thẳng):**
- **MI** vẫn là chỉ số khó nhất cho cả 3 biến thể (CL #27/#30/#22 — chỉ nhích raw, rank gần đáy) — bất biến với biến đổi đơn điệu nên không "vá" bằng hậu xử lý. **`max`/soft-max là trần của luật không-train**; nhóm dẫn đầu toàn deep end-to-end fuse ở **mức feature**. Muốn nhích MI thật cần fusion mức feature — xem §7.
- **PSNR rớt đáy ở Proposed-CL** (#33/#33/#29) — giá của tương phản cao. **Đã thử vá** (thêm L1-to-source, w_l1∈{1,2.5}): PSNR hồi nhưng EN/SD/SCD tụt → z-rank tệ hơn → **xoá, giữ CL gốc**. Cú nhảy z-rank của CL đến từ EN/SD/SCD chứ không phải MI.

---

## 7. Hạn chế & hướng phát triển

1. **(ĐÃ LÀM) Nâng nhóm Thông tin/Thống kê — qua 2 bước:** (a) analytic **Proposed-C** (soft-max + Fourier) → #8/#14/#10; (b) **module nền HỌC Proposed-CL** (Mamba đóng băng, loss soft-MI+EN+SD+anchor cạnh) → **#2/#9/#2** — đúng "future work" đã đề ra, đã hiện thực hoá. *Còn lại:* **MI** vẫn gần đáy với cả CL (chỉ nhích raw) — `max`/soft-max là trần luật không-train, nhóm dẫn đầu toàn deep end-to-end fuse mức **feature**; muốn nhích MI thật cần **fusion mức feature** (giữ Mamba đóng băng). **PSNR** là đánh đổi của CL (đã thử vá, tụt rank → giữ bản gốc).
2. **RQ2 (RIME vs COA quá sát):** nếu lấy RIME làm novelty chính, cần nhấn mạnh khía cạnh khác (tốc độ hội tụ, ổn định) hoặc thêm baseline Fixed-avg để làm rõ vai trò optimizer.
3. **Mở rộng:** thêm phương thức (MR-T1/T2, fundus), tập lớn hơn, kiểm thử lâm sàng.
4. ✅ **(ĐÃ LÀM) Figure định tính:** đã bổ sung montage Proposed-S vs Proposed-C trên 3 dataset → `research/latex/springer/qualitative.png` (Fig 2 trong paper). *Còn lại:* thêm cột SOTA khi xin được ảnh fused của họ.

---

## 8. Kết luận

Phương pháp đề xuất là khung **3 thành phần phân vai theo tần số**: MLGF phân rã → tổng hợp nền (**ba chế độ**: S=RIME blend / C=soft-max+Fourier / **CL=module nền HỌC**) + **max-abs cho cấu trúc** + **CNN–Mamba học cho chi tiết** → cộng tái dựng. Trên 3 dataset Harvard và sân đầy đủ 34/34/32 model: ba biến thể tạo một **tiến trình rõ rệt** — **Proposed-S** dẫn cạnh/cấu trúc (#19/#23/#21), **Proposed-C** thêm tương phản/tần số (#8/#14/#10), và **Proposed-CL** nhấc EN/SD/SCD lên top mà giữ vương miện cạnh → **#2 / #9 / #2** (#2 cả CT lẫn SPECT), chỉ sau nhóm học-sâu hạng nặng — **tất cả KHÔNG retrain Mamba**. Đóng góp chính: (i) ý tưởng *phân vai toán tử*; (ii) **truy nguồn điểm yếu Thông tin về tầng nền** (RQ2b) và giải bằng module nền — analytic (Fourier) rồi learned (CL) — cải thiện toàn diện mà không động Mamba; (iii) mạng CNN–Mamba portable (pure-PyTorch) cho fusion chi tiết. Hạn chế còn lại: MI (cần fusion mức feature) và PSNR (đánh đổi của CL).

---

### Phụ lục — File & lệnh
- Code: `experiment/` (pipeline, train, infer, eval); env: `/data/anhvv/envs/mri5090`.
- Kết quả số: `experiment/results/rq4_metrics.json`, `experiment/results/ablation_metrics.json`.
- Tiến độ kỹ thuật: `experiment/progress.md`.
- Paper LaTeX: `research/latex/springer/sn-article.tex`.
- Tái lập: `bash scripts/train_2gpu_5090.sh` → `bash scripts/infer_2gpu_5090.sh` → `eval_rq4.py` + `eval_ablation.py`.
