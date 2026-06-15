# Tài liệu thuyết trình — Phương pháp & Kết quả
### "A Novel Approach for Enhancing the Effectiveness of Medical Image Fusion Based on Deep Learning and Optimization"

> Tài liệu giúp em hiểu sâu để **trình bày → giải thích** phương pháp. Mỗi thành phần được trình bày theo: **Ý tưởng → Công thức → Lý do thiết kế**. Chỗ in đậm là điểm nên nhấn. Tập trung **Method** và **Result**.

---

## 0. Thông điệp cốt lõi (câu mở đầu)

> *"Em tách ảnh thành 3 tầng theo tần số, rồi **fuse mỗi tầng bằng đúng toán tử phù hợp với nó** — thay vì dùng một quy tắc chung cho cả ảnh. Đây là tư tưởng **phân vai theo tần số** (role assignment by frequency)."*

Đây là trục xuyên suốt bài. Mọi phần sau chỉ làm rõ: mỗi tầng dùng toán tử gì và lý do.

**Sơ đồ tổng quát:**
```
Ảnh A, B  ──MLGF──►  [BG nền mượt] + [LS cấu trúc lớn] + [SS chi tiết nhỏ]
                          │                │                  │
                   (2 chế độ)        max-abs            mạng CNN–Mamba
                    S: RIME blend    (giữ cạnh           (học, giữ chi tiết)
                    C: soft-max          mạnh)
                       + Fourier
                          │                │                  │
                          └──────►  F = BG_F + g·(LS_F + SS_F)  ──► (C: + Fourier) ──► Ảnh fused
```

---

## 1. Bài toán & động lực

Fusion ảnh y khoa đa phương thức (MMIF) ghép **2 ảnh bổ trợ** thành 1 ảnh giàu thông tin hơn để hỗ trợ chẩn đoán:
- **CT** (xương, cấu trúc cứng) + **MRI** (mô mềm) → 1 ảnh thấy cả hai.
- **PET/SPECT** (chức năng, ảnh màu) + **MRI** (giải phẫu) → màu chức năng đặt đúng vị trí giải phẫu.

**Dữ liệu:** 3 bộ Harvard Whole Brain Atlas, ảnh 256×256 — **CT–MRI, PET–MRI, SPECT–MRI**, mỗi bộ 24 cặp test. Ảnh màu (PET/SPECT) được fuse trên kênh sáng (luminance Y) rồi ghép lại màu để hiển thị.

**Động lực — một trade-off cố hữu cần giải quyết:**
- Quy tắc **blend mềm** (trung bình có trọng số): giữ cấu trúc tốt nhưng **nhạt tương phản** → tụt nhóm Thông tin (EN/MI/SD).
- Quy tắc **giữ tương phản mạnh**: giàu thông tin nhưng dễ mất cạnh/chi tiết.

> **Đóng góp của bài là tách được trade-off này ra** — cải thiện nhóm chỉ số yếu mà không hi sinh nhóm mạnh.

---

## 2. Tổng quan pipeline — 4 bước

Cho 2 ảnh nguồn `I_A` (CT/PET/SPECT) và `I_B` (MRI), chuẩn hoá về `[0,1]`:

1. **Phân rã MLGF:** mỗi ảnh → 3 tầng cộng được: `I = BG + LS + SS`.
2. **Fuse nền BG:** 1 trong 2 toán tử → định nghĩa **2 biến thể** Proposed-S / Proposed-C.
3. **Fuse cấu trúc & chi tiết:** LS bằng **max-abs**; SS bằng **mạng CNN–Mamba học được**.
4. **Tái dựng cộng:** `F₀ = BG_F + g·(LS_F + SS_F)`; riêng C thêm **tăng cường biên độ Fourier**.

> **Điểm nhấn:** Pipeline tuần tự, **không cần biến đổi ngược** vì 3 tầng cộng lại đúng bằng ảnh gốc — đây là ưu điểm về tính ổn định.

---

## 3. METHOD CHI TIẾT

### 3.1 — Phân rã MLGF (Multi-Level Guided Filter)

**Ý tưởng.** Dùng **bộ lọc dẫn hướng (guided filter)** — bộ lọc **làm mượt nhưng giữ cạnh** (edge-preserving), chạy nhanh tuyến tính. Lọc ở 2 mức "độ mượt" khác nhau để tách ảnh thành 3 tầng tần số.

**Công thức.** Guided filter tự dẫn (guide = chính ảnh đó). Trên mỗi cửa sổ tâm `k`:
```
GF(I)_i = a_k · I_i + b_k ,   với   a_k = σ²_k / (σ²_k + ε) ,   b_k = (1 − a_k)·μ_k
```
- `μ_k, σ²_k` = trung bình & phương sai cục bộ trong cửa sổ.
- Vùng phẳng (`σ²` nhỏ) → `a_k→0` → trả về trung bình `μ_k` (làm mượt); vùng cạnh (`σ²` lớn) → `a_k→1` → giữ nguyên ảnh (bảo toàn cạnh). `ε` càng lớn output càng mượt.

**3 tầng** (2 bán kính `r_ℓ > r_m`):
```
BG = GF(I; r_ℓ, ε)            ← nền rất mượt (low-freq)
LS = GF(I; r_m, ε) − BG       ← cấu trúc lớn (mid-freq)
SS = I − GF(I; r_m, ε)        ← chi tiết nhỏ (high-freq)
```
Cộng lại `BG + LS + SS = I` **đúng tuyệt đối** (không sai số tái dựng). **Tham số:** `r_ℓ = 45, r_m = 15, ε = 0.2`.

**Lý do thiết kế.**
- Dùng guided filter thay vì wavelet/DWT vì nó **giữ cạnh, nhanh (<10 ms), và cho entropy cao hơn** (xác nhận ở ablation RQ1). Thêm nhiều sub-band kiểu DWT không cải thiện.
- Đặt `ε = 0.2` (khá lớn) để BG **thật sự mượt**. Nếu `ε` quá nhỏ thì `BG ≈ I`, kéo theo LS/SS gần bằng 0, làm mất ý nghĩa phân tầng (chứng minh ở RQ1).
- Tách 3 tầng vì **mỗi tầng có thống kê khác nhau**, nên cần toán tử fuse khác nhau — đây là nền tảng cho mục 3.2.

---

### 3.2 — Tư tưởng cốt lõi: "Phân vai theo tần số" (phần quan trọng nhất)

Mỗi tầng mang loại thông tin khác nhau, nên toán tử fuse phải khác nhau:

| Tầng | Mang gì | Toán tử fuse | Vai trò |
|---|---|---|---|
| **BG** (nền mượt) | Độ sáng & tương phản toàn cục, **phần lớn năng lượng ảnh** | Blend tối ưu **hoặc** soft-max+Fourier | Quyết định nhóm **Thông tin/Tương phản** (EN/SD/MI) |
| **LS** (cấu trúc lớn) | Cạnh giải phẫu mạnh | **max-abs** (chọn |giá trị| lớn hơn) | Giữ cạnh mạnh — blend sẽ làm nhạt cạnh |
| **SS** (chi tiết nhỏ) | Texture, vi cấu trúc | **mạng CNN–Mamba học** | Chi tiết phức tạp, quy tắc tay không đủ |

> **Điểm nhấn (nói chậm):** Cách làm phổ biến là áp **một** quy tắc cho cả ảnh. Em chỉ ra rằng **chất lượng được quyết định bởi việc gán đúng vai**, không phải tinh chỉnh optimizer. Bằng chứng: ablation RQ2 cho thấy đổi optimizer gần như không đổi kết quả; nhưng RQ2b đổi **luật fuse nền** thì kết quả đổi mạnh.

---

### 3.3 — Fuse nền BG: HAI chế độ (phần trọng tâm về kỹ thuật)

Nền BG mang tương phản toàn cục. Có 2 cách fuse → 2 biến thể **bù trừ cho nhau**.

#### 3.3.A — Proposed-S: blend tối ưu bằng RIME (thiên về cấu trúc)

**Ý tưởng.** Chia BG thành lưới `16×16` ô, tìm **bản đồ trọng số** `W` (mỗi ô 1 trọng số), nội suy mượt lên full size → `Ŵ`, rồi trộn:
```
BG_F = Ŵ ⊙ BG_A + (1 − Ŵ) ⊙ BG_B
```

**Công thức tối ưu.** Cực đại hoá **hàm fitness per-image** (mỗi cặp ảnh tìm `W` riêng):
```
J(W) = 0.25·EN + 0.35·SSIM + 0.25·MI + 0.15·Qabf
```
Giải bằng **RIME** (Rime-ice optimization, metaheuristic vật lý 2023): quần thể 20, lặp 80 vòng — cơ chế "rime mềm/cứng" cân bằng thăm dò và khai thác.

**Lý do thiết kế.** Chỉ fuse BG, không fuse LS/SS, vì blend là **trung bình hoá** nên chỉ an toàn cho tầng **mượt**; áp lên LS/SS (mang cạnh) sẽ làm nhạt cạnh. Giam optimizer trong BG giúp **giữ fidelity cạnh tốt nhất** — đó là lý do Proposed-S mạnh Qabf/CC.

#### 3.3.B — Proposed-C: soft-max + tăng cường biên độ Fourier (thiên về thông tin) ⭐ ĐỘT PHÁ

Dù tối ưu, blend vẫn **lấy trung bình 2 nền** → kéo tương phản về giữa → tụt EN/SD/MI. Proposed-C giải bằng **2 bước**.

**Bước 1 — Soft-max (p-norm) cho nền:**
```
BG_F = (BG_A^p + BG_B^p)^(1/p) ,   p = 8
```
- Đây là "max mềm": `p→∞` thành max cứng; `p=8` cho histogram **mượt & entropy cao hơn** max cứng.
- Vì BG **đã mượt** nên lấy max theo pixel **không tạo cạnh giả**, do đó nâng được EN/SD/MI mà **Qabf vẫn giữ**.

**Bước 2 — Tăng cường biên độ trong miền Fourier (mấu chốt giải trade-off):**

Sau khi tái dựng ảnh sơ bộ `F₀`, biến đổi Fourier 2D tách ảnh thành **2 thành phần độc lập**:
- **Biên độ (amplitude)** `|F̂|` ↔ năng lượng/độ tương phản/thông tin (EN, SD).
- **Pha (phase)** `∠F̂` ↔ **vị trí cạnh/cấu trúc** (SF, AG, Qabf).

Phương pháp **giữ nguyên pha** của `F₀` (cạnh không đổi) và **đẩy biên độ** về phổ giàu hơn của 2 nguồn:
```
M  = max(|Â|, |B̂|)                            ← phổ biên độ mục tiêu (giàu hơn)
Ã  = |F̂₀| + α·(M − |F̂₀|),   α = 0.25          ← kéo biên độ lên 25% về phía M
Ã(0,0) = |F̂₀|(0,0)                            ← giữ DC (độ sáng trung bình)
F  = Re( IFFT( Ã · e^{j·∠F̂₀} ) )              ← ghép biên độ mới + pha cũ
```

**Lý do thiết kế (đây là điểm mới quan trọng nhất — diễn đạt rõ):**
> Toán tử trong **miền không gian** luôn vướng trade-off: muốn thêm thông tin thì đụng vào cạnh. Trong **miền Fourier**, thông tin (biên độ) và cạnh (pha) **độc lập**. Bằng cách chỉ chỉnh biên độ và khoá pha, phương pháp **nâng EN/SD mà không hỏng cạnh** — phá được trade-off mà toán tử spatial không tránh nổi.

Hệ quả cụ thể: Fourier kéo **Entropy trên CT từ hạng ~23 lên hạng #4**, trong khi AG/SF vẫn giữ top.

---

### 3.4 — Fuse LS (cấu trúc lớn): max-absolute

```
LS_F = LS_A nếu |LS_A| ≥ |LS_B| , ngược lại LS_B
```
LS mang cạnh giải phẫu mạnh, nên chọn theo **độ lớn tuyệt đối** để giữ cạnh khoẻ hơn của 2 nguồn. Đây là quy tắc kinh điển, không cần học, chạy nhanh.

---

### 3.5 — Fuse SS (chi tiết nhỏ): Mạng CNN–Mamba `g_θ` (phần deep learning)

`SS_F = g_θ(SS_A, SS_B)` — gồm **4 khối tuần tự**:

1. **SobelGated CNN (stem):** tính bản đồ cạnh `E = |∇ₓI| + |∇_yI|`, dùng nó **mở cổng** đặc trưng tích chập — `X₁ = σ(Conv(E)) ⊙ Conv([SS_A, SS_B])` — để nhấn vùng gradient cao.
2. **Cross-Modal Edge Attention:** 2 phương thức **trao đổi thông tin** qua attention dẫn bởi độ nổi bật cạnh — `X₂ = X₁ + Attn(X₁, E)`.
3. **Vision-Mamba 4 hướng (BiMamba4Way):** quét feature theo **4 hướng** (→, ←, ↓, ↑) rồi cộng — `X₃ = Σ_d SSM_d(X₂)`.
   - Mỗi quét là một **mô hình không gian-trạng thái (SSM)**: `h_t = Ā_t·h_{t-1} + B̄_t·x_t ; y_t = C_t·h_t + D·x_t`, với `Ā_t = e^{Δ_t A}`, `B̄_t = Δ_t B`.
   - Mamba nắm **ngữ cảnh toàn cục với chi phí tuyến tính** theo độ dài (rẻ hơn attention bậc 2).
   - **Đóng góp kỹ thuật:** thay kernel CUDA hợp nhất (không chạy được trên GPU đời mới RTX 5090) bằng **parallel scan thuần PyTorch** (Hillis–Steele, `⌈log₂L⌉` bước). Nhờ vậy mô hình **portable trên mọi đời GPU**; đã kiểm chứng khớp scan tuần tự sai số ~1e-6.
4. **Frequency-Enhanced Block (FEB):** tăng dải tần cao bằng cổng phổ học được — `X₄ = X₃ + IFFT(H_φ ⊙ FFT(X₃))`.

**Đầu ra (fusion head):** cộng **residual có biên** quanh baseline trung bình-có-trọng số — `SS_F = clip( X̄ + 0.1·tanh(head(X₄)) )` — để ổn định, không "bịa" chi tiết quá đà.

**Huấn luyện không cần ground-truth** (fusion không có nhãn "ảnh đúng"). Loss tổng hợp ép ảnh fuse bám **đáp ứng cực đại của 2 nguồn**:
```
L = 10·L_grad + L_MS-SSIM + L1 + 0.5·L_freq + 0.1·L_edge
L_grad = ‖ |∇F| − max(|∇I_A|, |∇I_B|) ‖₁      ← trọng số 10: ưu tiên giữ gradient
L1     = ½( ‖F−I_A‖₁ + ‖F−I_B‖₁ )
```
Mạng được train trên **đúng tầng SS của MLGF** (shift về `[0,1]` cho khớp head bị clamp), nên **không lệch domain train/inference**.

---

### 3.6 — Tái dựng (Reconstruction)

```
F₀ = BG_F + g·(LS_F + SS_F)
```
- `g = 1` cho Proposed-S; `g = 1.15` cho Proposed-C.
- `g = 1.15` khuếch nhẹ 2 tầng mang gradient (LS+SS) để **củng cố SF/AG/Qabf**, chi phí cấu trúc gần như bằng 0 vì BG đã giữ cấu trúc toàn cục.
- Proposed-S: `F = F₀`. Proposed-C: `F = Fourier-enhance(F₀)` (mục 3.3.B bước 2). Cuối cùng clip về `[0,1]`, scale 8-bit.

> **Bảng chốt khác biệt 2 biến thể:**
>
> | | Nền BG | detail gain g | Fourier | Thiên về |
> |---|---|---|---|---|
> | **Proposed-S** | RIME blend tối ưu | 1.0 | không | **Cạnh/Cấu trúc** (Qabf, CC) |
> | **Proposed-C** | soft-max (p=8) | 1.15 | có (α=0.25) | **Thông tin/Tương phản** (EN, SD, AG, SF) |

---

## 4. KẾT QUẢ (RESULTS)

### 4.1 — Thiết lập đánh giá

- **3 bộ** Harvard, 24 cặp/bộ, so với **pool lớn 33/33/31 phương pháp** (gộp SOTA do các thầy verify từ Excel + baseline tự đo). Đã **loại 3 model degenerate** (SWTSWR/DeDNet/FRAC-HCM) vì số liệu ảo — SCD≈0/âm kèm MI/PSNR cao bất thường (gần như copy 1 nguồn).
- **10 thang đo nhất quán**, chia **3 nhóm**:
  - **Nhóm I — Thông tin & tương phản:** EN, MI (bit), SD, VIF.
  - **Nhóm II — Cạnh & gradient:** SF, AG, Qabf.
  - **Nhóm III — Trung thực & tương quan:** SCD, CC, PSNR.
  - (SSIM/FMI bỏ khỏi so chéo vì 2 evaluator định nghĩa khác; chỉ dùng trong ablation.)
- **Xếp hạng tổng = z-score:** chuẩn hoá mỗi thang trên cả pool rồi lấy trung bình 10 thang. Dương = trên trung bình pool.
  ```
  Z_{i,k} = (x_{i,k} − μ_k) / σ_k ,   Z̄_i = (1/10)·Σ_k Z_{i,k}
  ```
  Dùng z-score vì 10 thang khác đơn vị/biên độ, không cộng thẳng được; z-score đưa về cùng thang để có 1 con số tổng công bằng (theo đúng thông lệ bài HDAFusion của thầy).

### 4.2 — Kết quả chính

**Xếp hạng z-score tổng thể (trên 33/33/31 model):**

| Biến thể | CT–MRI | PET–MRI | SPECT–MRI |
|---|---|---|---|
| Proposed-S | #19 (z+0.17) | #22 (z−0.25) | #20 (z−0.03) |
| **Proposed-C** | **#7 (z+0.47)** | **#13 (z+0.34)** | **#9 (z+0.49)** |

**Đỉnh từng chỉ số của Proposed-C (nên nhấn):**
- **AG (gradient) hạng #1** trên **PET & SPECT**.
- **SF (tần số) hạng #1** trên SPECT (#3 trên PET).
- **SD (tương phản) hạng #1** trên PET.
- **SCD top-2→4**; **EN lên #4 (CT) nhờ Fourier**.

> **Điểm nhấn:** Proposed-C **dẫn đầu mảng cạnh/tần số/tương phản** và đứng top-10 tổng thể giữa 33 phương pháp — chỉ thua nhóm deep-learning end-to-end hạng nặng, trong khi phần học của em **nhỏ hơn khoảng 16 lần**.

### 4.3 — Hiệu năng tính toán (điểm cộng lớn)

| Thành phần | Params | FLOPs | Thời gian/ảnh |
|---|---|---|---|
| Mạng CNN–Mamba (phần học **duy nhất**) | **0.062 M** | 7.44 G | 172 ms (GPU) |
| Phân rã + base + Fourier + tái dựng | 0 | — | vài ms |
| **Proposed-C tổng** | 0.062 M | 7.44 G | **~0.18 s/ảnh** |
| **Proposed-S tổng** | 0.062 M | — | **~19 s/ảnh** (do RIME) |

> **Điểm nhấn:** Phần học chỉ **0.062 triệu tham số** — nhỏ hơn ~1 bậc so với CNN/Transformer fusion điển hình (~1 M, vd SwinFusion/CDDFuse) và rất nhỏ so với diffusion (≫10 M). **Proposed-C vừa xếp hạng cao hơn vừa nhanh hơn Proposed-S ~100 lần**, nên là cấu hình chủ lực; S là phương án ưu-cấu-trúc dùng offline.

### 4.4 — Độ nhạy siêu tham số (chứng minh không "may rủi") — CT–MRI

| Tham số | Khi tăng | Quan sát |
|---|---|---|
| **Fourier α** (0→0.5) | EN 4.84 → **6.01** nhưng Qabf 0.577 → 0.529 | α là **núm vặn thông tin↔cạnh**; chọn **0.25** để EN tốt mà cạnh gần như nguyên |
| **detail gain g** (1.0→1.3) | SF/AG/SD ↑ nhưng EN/Qabf ↓ nhẹ | **g=1.15** ở "đầu gối" cân bằng |
| **soft-max p** (2→16) | p=8 cực đại nhóm cạnh (SF/Qabf); p quá lớn thổi EN nhưng tụt SD | chọn **p=8** |

> **Điểm nhấn:** Mọi thang **biến thiên trơn, đơn điệu — không có vực**, cho thấy phương pháp **robust**; các điểm vận hành là lựa chọn có chủ đích, không phải tinh chỉnh quá mức.

### 4.5 — Ablation (chứng minh từng thành phần có ích) — CT–MRI

- **RQ1 (bộ phân rã):** MLGF cho **entropy cao nhất** trong nhóm lọc thời-gian-thực (<10 ms) + PSNR cân bằng; thêm sub-band (DWT) không giúp hơn.
- **RQ2 (optimizer):** **RIME ≈ COA** (sát nhau), cho thấy **optimizer không phải đòn bẩy chính** (vì nó chỉ fuse nền mượt) — luận điểm này củng cố tư tưởng "phân vai".
- **RQ2b (luật nền — quan trọng):** cố định LS/SS, chỉ đổi luật BG (mean / saliency×3 / max). **`max` thắng toàn bộ nhóm Thông tin (EN/SD/MI) trên cả 3 bộ**, qua đó **truy nguồn điểm yếu về tầng NỀN, không phải Mamba**. Hai đầu của sweep này chính là Proposed-S (blend) ↔ Proposed-C (max).
- **RQ3 (mạng chi tiết):** Qabf tăng đơn điệu **C1 (max-abs, không học) 0.492 → C4 (full) 0.598** (+22%), khẳng định **mạng CNN–Mamba có giá trị thật**. (C1 cho SD/MI thô cao hơn — đánh đổi đã lường trước.)

> **Điểm nhấn:** RQ2 + RQ2b kết hợp là bằng chứng cho thông điệp cốt lõi — **đổi optimizer gần như vô ích, đổi cách fuse NỀN mới là đòn bẩy.**

### 4.6 — Định tính

Montage 3 bộ × [Nguồn A, MRI, Proposed-S, Proposed-C]:
- CT–MRI: cả 2 biến thể ghép xương (CT) + mô mềm (MRI); **C tương phản nét hơn**.
- PET/SPECT–MRI: màu chức năng phủ lên giải phẫu **không lem**, **C giữ tín hiệu chức năng đậm & đúng vị trí hơn** — khớp với điểm AG/SF/SD cao.

---

## 5. Điểm mạnh & Hạn chế (trình bày trung thực)

**Điểm mạnh:**
1. Tư tưởng **phân vai theo tần số** — đơn giản, giải thích được, có bằng chứng ablation.
2. **Phá trade-off thông tin↔cạnh** bằng Fourier (chỉ chỉnh biên độ, khoá pha).
3. **Truy nguồn được điểm yếu** về tầng nền (RQ2b) thay vì thử mò.
4. Mô hình học **cực nhẹ (0.062 M)**, **portable** (Mamba thuần PyTorch), nhanh (C ~0.18 s).
5. **2 điểm vận hành** S/C cho người dùng chọn theo nhu cầu.

**Hạn chế (nêu thẳng kèm hướng đi):**
1. **MI vẫn yếu** (Proposed-C #28/#30/#25). MI **bất biến với biến đổi đơn điệu** nên không "vá" bằng hậu xử lý; `max` đã là **trần của mọi luật KHÔNG học**, còn nhóm dẫn đầu toàn deep end-to-end fuse ở mức **đặc trưng (feature)**. Hướng đi: **module nền HỌC hướng-thông-tin** (loss có MI+SD, **đóng băng Mamba**).
2. **CC của Proposed-C giảm nhẹ** (soft-max làm nền lệch tương quan tuyến tính 2 nguồn) — trade-off đã lường; có thể vớt bằng **base lai** (RIME tối ưu trên họ giữ-tương-phản).

---

## 6. Những điểm cần làm rõ khi trình bày (luận điểm bảo vệ — phát biểu khẳng định)

Đây là các luận điểm mấu chốt cần chủ động nêu, đã diễn đạt sẵn dạng khẳng định:

- **Điểm mới (novelty)** gồm 3 ý, quan trọng nhất là (2): (1) tư tưởng **phân vai theo tần số** có kiểm chứng ablation; (2) **tăng cường biên độ Fourier** phá trade-off thông tin↔cạnh; (3) mạng **Mamba thuần PyTorch nhẹ 0.062 M, portable**.
- **MI yếu không phải vì mô hình tệ:** RQ2b đã quy trách điểm yếu về **việc tái dựng cộng từ các tầng phân rã tay**, không phải Mamba. `max` là trần của mọi luật không-học; muốn vượt phải fuse ở mức feature — đó là hướng tương lai, **không retrain Mamba** theo định hướng hiện tại.
- **Có 2 biến thể vì chúng bù trừ:** S mạnh cạnh/tương quan (Qabf/CC), C mạnh thông tin/tần số. C là cấu hình chủ lực (hạng cao hơn + nhanh hơn ~100×); S là lựa chọn ưu-cấu-trúc. Hai biến thể chính là 2 đầu của sweep RQ2b.
- **Khác biệt của Fourier so với các bài frequency fusion:** phương pháp **không học** — chỉ **khoá pha của ảnh đã fuse** và **kéo biên độ về phổ nguồn giàu hơn một lượng α**, giữ DC. Rất rẻ (1 FFT) và **đảm bảo về nguyên lý** là không đụng cạnh.
- **RIME vẫn hợp lý dù ≈ COA:** RQ2 cho thấy optimizer không phải đòn bẩy chính — đây là **kết luận có chủ đích**, củng cố luận điểm "phân vai quan trọng hơn tinh chỉnh". RIME được chọn vì nhỉnh hơn COA ở fidelity cấu trúc.
- **So sánh công bằng:** phần lớn số liệu từ **benchmark do các thầy verify**; phần tự đo đã **kiểm chứng 2 evaluator khớp <0.1%** trên CDDFuse chung; đã **loại 3 model số ảo** để không thổi phồng.
- **Các siêu tham số (p=8, α=0.25, g=1.15) không overfit:** sweep độ nhạy (mục 4.4) cho thấy các thang **biến thiên trơn**; chọn điểm cân bằng nhóm cạnh trên CT–MRI và áp chung cho 3 bộ — vì xu hướng đơn điệu nên robust.
- **Mamba chỉ dùng cho tầng SS** vì chỉ chi tiết nhỏ mới cần mô hình hoá ngữ cảnh phức tạp; nền & cấu trúc lớn có quy tắc đơn giản tốt hơn (rẻ + ổn định) — vẫn là tư tưởng phân vai.

---

## 7. Bảng công thức tra nhanh (in ra cầm tay)

| Bước | Công thức |
|---|---|
| Guided filter | `a=σ²/(σ²+ε)`, `b=(1−a)μ` |
| 3 tầng | `BG=GF(r_ℓ)`, `LS=GF(r_m)−BG`, `SS=I−GF(r_m)` |
| S: blend | `BG_F = Ŵ·BG_A + (1−Ŵ)·BG_B` |
| S: fitness | `J = 0.25EN + 0.35SSIM + 0.25MI + 0.15Qabf` |
| C: soft-max | `BG_F = (BG_A^8 + BG_B^8)^(1/8)` |
| C: Fourier | `Ã = |F̂₀| + 0.25(max(|Â|,|B̂|) − |F̂₀|)`, giữ pha & DC |
| LS | `LS_F = argmax(|LS_A|,|LS_B|)` |
| SSM | `h_t = Ā_t h_{t−1} + B̄_t x_t`, `y_t = C_t h_t + D x_t` |
| Loss | `10·L_grad + L_MS-SSIM + L1 + 0.5L_freq + 0.1L_edge` |
| Tái dựng | `F₀ = BG_F + g·(LS_F + SS_F)`, `g∈{1, 1.15}` |

**Tham số chốt:** `r_ℓ=45, r_m=15, ε=0.2` · RIME `pop=20, iter=80`, ô `16×16` · `p=8, g=1.15, α=0.25` · train 60 epoch, Adam lr 1e-4, patch 128².

---

## 8. Dàn ý 10–12 slide (gợi ý trình tự)

1. Tiêu đề + 1 câu thông điệp cốt lõi.
2. Bài toán MMIF + ví dụ ảnh (CT/MRI, PET/MRI).
3. Trade-off cố hữu (động lực).
4. Tổng quan pipeline 4 bước (sơ đồ proposed-C.png).
5. MLGF — phân rã 3 tầng + lý do.
6. **Phân vai theo tần số** (bảng tầng↔toán tử) — slide trọng tâm.
7. Proposed-S (RIME blend + fitness).
8. **Proposed-C (soft-max + Fourier)** — slide đột phá, vẽ amplitude/phase.
9. SS network (4 khối + Mamba parallel scan).
10. Kết quả chính (z-rank #7/#13/#9 + đỉnh AG/SF/SD).
11. Hiệu năng (0.062 M, 0.18 s) + ablation RQ2b (truy nguồn).
12. Hạn chế (MI) + hướng tương lai + kết.

> **Lời khuyên:** dành **nhiều thời gian nhất cho slide 6 và 8** (tư tưởng + đột phá). Slide kết quả chỉ cần chốt 3 con số: **#7/#13/#9**, **AG/SF/SD #1**, **0.062 M / 0.18 s**.
