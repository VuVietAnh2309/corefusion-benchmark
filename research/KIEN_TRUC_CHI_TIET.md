# Kiến trúc chi tiết — 3 thành phần (bản kỹ thuật để hiểu ngay)

> Mục tiêu: đọc xong hiểu **chính xác từng tensor đi qua đâu, biến đổi thế nào, vì sao**.
> Ký hiệu: `(...)` là shape tensor. Ảnh đầu vào 256×256, grayscale, float [0,1].

---

## 0. Luồng dữ liệu end-to-end (nhìn 1 phát hiểu tổng thể)

```
A (CT/PET/SPECT)  (256,256)            B (MRI)  (256,256)
        │                                   │
        ▼                                   ▼
┌──────────────────────────────────────────────────────┐
│  THÀNH PHẦN 1 — MLGF decompose (numpy/cv2, CPU)        │
│  A → BG_A, LS_A, SS_A    B → BG_B, LS_B, SS_B          │  mỗi cái (256,256) float64
│  bất biến: A = BG_A+LS_A+SS_A  (cộng tính chính xác)    │
└──────────────────────────────────────────────────────┘
        │ BG            │ LS              │ SS
        ▼               ▼                 ▼
┌───────────────┐ ┌──────────────┐ ┌────────────────────────────┐
│ TP2: RIME/COA │ │  max-abs     │ │ TP3: CNN–Mamba (GPU, torch) │
│ tối ưu W (CPU)│ │  (chọn)      │ │  shift[0,1]→net→unshift     │
│ BG_F          │ │  LS_F        │ │  SS_F                       │
└───────────────┘ └──────────────┘ └────────────────────────────┘
        │               │                 │
        └───────────────┴─────────────────┘
                        ▼
            F = BG_F + LS_F + SS_F   → clip[0,1] → uint8  (256,256)
```

**3 toán tử khác nhau cho 3 thành phần** = ý tưởng "phân vai theo tần số". File điều phối: [pipeline.py](../experiment/pipeline.py) hàm `fuse()`.

> TP2 (nền) có **2 chế độ** `base_rule`: `blend` → **Proposed-S**, `max` → **Proposed-C**; tái dựng tổng quát `F = BG_F + g·(LS_F+SS_F)` với g=1 (S) hoặc 1.15 (C). Xem §2.6 & §3.5.

---

# THÀNH PHẦN 1 — Phân rã MLGF
📂 [experiment/decomp/mlgf.py](../experiment/decomp/mlgf.py)

## 1.1 Viên gạch nền: Guided Filter (He et al. 2013)

Guided filter làm mượt **bảo toàn cạnh**. Với ảnh dẫn `g`, ảnh vào `s`, bán kính `r`, hệ số `ε`:

```
Trong mỗi cửa sổ ω_k (kích thước (2r+1)²):
   a_k = cov(g,s) / (var(g) + ε)
   b_k = mean(s) − a_k · mean(g)
Output:  q_i = mean(a)_i · g_i + mean(b)_i
```

Cài đặt O(N) bằng **box filter** (tích phân ảnh), độc lập với `r` — [mlgf.py:21-55](../experiment/decomp/mlgf.py#L21):
```python
mean_g = box(g); mean_s = box(s)
cov_gs = box(g*s) − mean_g*mean_s        # hiệp phương sai cục bộ
var_g  = box(g*g) − mean_g*mean_g        # phương sai cục bộ
a = cov_gs / (var_g + eps)
b = mean_s − a*mean_g
return box(a)*g + box(b)                 # làm mượt a,b để khử block
```

**Biến thể tự dẫn (self-guided):** ta dùng `g = s = I` ⇒ `cov = var` ⇒
```
a_k = var(I) / (var(I) + ε)          ← CHÌA KHÓA hiểu eps
```
- `ε` nhỏ (vd 0.01): `a_k ≈ 1` → `q ≈ I` (gần như không mượt) → giữ gần hết cấu trúc.
- `ε` lớn (vd 0.2): `a_k` nhỏ → `q → mean` (mượt mạnh) → tách được nền thật.

## 1.2 Phân rã 3 mức — [mlgf.py:74-103](../experiment/decomp/mlgf.py#L74)

```python
BG     = GF(I, r_large=45, eps=0.2)      # nền rất mượt (low-freq)
BG_LS  = GF(I, r_med =15, eps=0.2)       # mượt vừa
LS = BG_LS − BG                          # cấu trúc lớn (band-pass)
SS = I − BG_LS                           # chi tiết nhỏ (high-pass)
# ⇒ I = BG + LS + SS  (tái dựng cộng, không cần biến đổi ngược)
```

## 1.3 Vì sao chọn & vì sao eps=0.2 (bài học từ thực nghiệm)

| Lựa chọn | Lý do |
|---|---|
| Guided filter (không phải DWT/NSCT) | Bảo toàn cạnh + O(N) nhanh; RQ1 cho thấy EN cao nhất nhóm <10ms |
| 3 thành phần (không phải 2) | Tách LS vs SS → dùng 2 toán tử fusion khác nhau (max-abs vs mạng học) |
| **eps=0.2** (không phải 0.01) | Với eps=0.01, `a_k≈0.87` → **BG≈ảnh gốc**, LS/SS ≈ rỗng → phân rã "giả". eps=0.2 đẩy cấu trúc vào LS/SS đúng nghĩa. Đo thực tế (CT): std BG/LS/SS = 69/2/5 (eps cũ) → **36/18/34** (eps mới) |

**Số đo phân rã (ảnh CT 16009, std×255):** BG=36, LS=18, SS=34 — cân bằng, mỗi tầng mang thông tin thật.

---

# THÀNH PHẦN 2 — Tối ưu nền bằng Metaheuristic (RIME/COA)
📂 [base/rime.py](../experiment/base/rime.py) · [base/coa.py](../experiment/base/coa.py) · [base/fitness.py](../experiment/base/fitness.py)

## 2.1 Bài toán tối ưu: tìm bản đồ trọng số

Không fuse từng pixel (256×256 = 65k biến, quá lớn) mà fuse **theo khối**:
```
Ảnh 256×256, block 16×16  →  lưới 16×16 = 256 khối  →  vector W ∈ [0,1]²⁵⁶
```
Decode vector → weight map đầy đủ — [coa.py:129-154](../experiment/base/coa.py#L129):
```python
block_map = W.reshape(16,16)                       # (16,16)
W_full = cv2.resize(block_map, (256,256), LINEAR)  # nội suy → (256,256)
W_full = GaussianBlur(W_full, sigma=8)             # khử artifact khối
BG_F   = W_full*BG_A + (1−W_full)*BG_B             # blend mềm
```

## 2.2 Hàm thích nghi (mục tiêu tối ưu) — [fitness.py:44-68](../experiment/base/fitness.py#L44)

```
J(W) = 0.25·EN + 0.35·SSIM + 0.25·MI + 0.15·Qabf      (maximize)
```
- Tất cả chuẩn hoá [0,1] (EN/8, MI/4) để cộng được.
- SSIM = trung bình SSIM(F,A) và SSIM(F,B) — đo "giống cả hai nguồn".
- Dùng **SSIM box-filter nhanh (~0.5ms)** thay scipy (118ms) vì phải gọi **20×80 = 1600 lần/ảnh**.

## 2.3 RIME — 2 pha băng giá — [rime.py:48-101](../experiment/base/rime.py#L48)

Quần thể `X` gồm 20 cá thể (mỗi cá thể là 1 vector W 256 chiều). Mỗi vòng `t` (tổng 80):

**Pha 1 — Soft-rime (thăm dò toàn cục):**
```
E = (w/max_iter)·√t                       # cường độ băng, tăng dần theo t
X_soft = X + rand · E · (best − X)        # cả quần thể dịch về best, biên độ rộng
```
**Pha 2 — Hard-rime (khai thác cục bộ):**
```
với mỗi chiều j của cá thể i:
   nếu rand < F_norm[i]:  X[i,j] ← best[j]   # "đâm xuyên" về best
# cá thể tốt (F_norm cao) đâm xuyên nhiều hơn
```
**Greedy select:** chỉ giữ cá thể mới nếu fitness cao hơn → cập nhật `best`.

## 2.4 COA — 2 pha sinh học — [coa.py:51-124](../experiment/base/coa.py#L51)

**Pha 1 — Đuổi kỳ nhông (exploration):** chọn "iguana" theo rank-selection; nửa đầu vòng lặp đuổi trực tiếp `iguana−2X`, nửa sau nhảy vồ `iguana−X`.
**Pha 2 — Né thú săn (exploitation):** đi bộ ngẫu nhiên Lévy quanh `best`:
```
X_new = best + (1−2·rand)·Lévy(d)·(ub−lb)·(1−t/max_iter)   # biên co dần
```
Lévy flight (Mantegna) — [coa.py:117](../experiment/base/coa.py#L117): bước nhảy đuôi nặng để thoát cực trị địa phương.

## 2.5 Vì sao & lưu ý quan trọng

| Lựa chọn | Lý do |
|---|---|
| Metaheuristic (per-image) | Trọng số tối ưu khác nhau từng cặp ảnh → tốt hơn quy tắc cố định |
| Block 16×16 (không per-pixel) | Giảm 65k→256 biến; Gaussian smooth khử artifact khối |
| **CHỈ fuse BG** (không LS/SS) | ⚠️ Bài học cốt lõi: blend mềm = trung bình → giết tương phản. Chỉ an toàn cho nền mượt. LS/SS phải dùng toán tử giữ tương phản |

> **Đây là điểm sửa quan trọng nhất** (Hướng 1): ban đầu RIME fuse cả BG+LS → ảnh nhạt, thua SOTA. Chuyển LS sang max-abs → tương phản nhảy std 53→72.

## 2.6 Hai chế độ nền — Proposed-S vs Proposed-C ([pipeline.py](../experiment/pipeline.py) cờ `base_rule`)

Ngay cả khi tối ưu, blend vẫn = **trung bình hoá nền** (BG mang phần lớn năng lượng) → tụt EN/SD/MI. Pipeline cung cấp **2 chế độ nền**:

| `base_rule` | Công thức BG_F | Biến thể | Mạnh | Yếu |
|---|---|---|---|---|
| `"blend"` | `Ŵ·BG_A + (1−Ŵ)·BG_B` (RIME tối ưu) | **Proposed-S** | Qabf/CC/SSIM (fidelity cạnh/cấu trúc) | EN/SD/MI (nhóm thông tin) |
| `"max"` | `max(BG_A, BG_B)` | **Proposed-C** | EN/SD/SF/AG (**AG #1 cả 3 dataset**) | CC (lệch tương quan tuyến tính) |

> Vì BG **đã mượt** nên `max` theo pixel **không tạo artifact cạnh** → nâng tương phản/thông tin mà Qabf vẫn giữ. Thí nghiệm quy trách **RQ2b** ([exp_base_all.py](../experiment/exp_base_all.py)) sweep 5 luật nền (mean / saliency×3 / max) xác nhận: **`max` thắng nhóm thông tin trên cả 3 dataset, và là TRẦN MI của mọi luật không-train**. Đây là bằng chứng điểm yếu thông tin **nằm ở tầng NỀN, không phải Mamba** (RQ3: C1 max-abs *không*-Mamba còn cho SD/MI thô cao hơn C4 có-Mamba). Hệ quả: muốn vượt MI phải có **nền HỌC hướng-thông-tin** (đóng băng Mamba), không phải retrain Mamba.

---

# THÀNH PHẦN 3 — Mạng CNN–Mamba cho chi tiết SS
📂 [detail/network.py](../experiment/detail/network.py) · [detail/modules.py](../experiment/detail/modules.py) · [detail/mamba_torch.py](../experiment/detail/mamba_torch.py)

## 3.0 Forward tổng thể — [network.py:85-105](../experiment/detail/network.py#L85)

```python
# SS_A, SS_B đã shift về [0,1] (xem 3.6), mỗi cái (1,1,256,256)
alpha    = sigmoid(self.alpha)                 # vô hướng học được
baseline = alpha·SS_A + (1−alpha)·SS_B         # đường nền = trung bình có trọng số
x = concat([SS_A, SS_B], dim=1)                # (1,2,256,256)
x = SobelGatedCNN(x)                           # (1,32,256,256)  ← stem
x = CrossModalEdgeAttn(x)                      # (1,32,256,256)  [C4 only]
x = BiMamba4Way(x)                             # (1,32,256,256)  [C3,C4]
x = FreqEnhancedBlock(x)                       # (1,32,256,256)  [C4 only]
residual = head(x)                             # (1,1,256,256), Tanh ∈[−1,1]
SS_F = clamp(baseline + 0.1·residual, 0, 1)    # mạng chỉ tinh chỉnh quanh baseline
```
**Ý tưởng residual:** mạng không dự đoán SS_F từ đầu mà **hiệu chỉnh nhẹ (±0.1)** quanh trung bình có trọng số → ổn định, dễ train.

`base_ch=32`. Các biến thể bật/tắt module — [network.py:130](../experiment/detail/network.py#L130):

| Biến thể | SobelCNN | EdgeAttn | BiMamba | FEB | #params |
|---|---|---|---|---|---|
| C2 `c2_sobel` | ✓ | ✗ | ✗ | ✗ | 7,633 |
| C3 `c3_sobel_mamba` | ✓ | ✗ | ✓ | ✗ | 48,465 |
| C4 `full` | ✓ | ✓ | ✓ | ✓ | 61,625 |

> Module bị tắt được **bỏ hẳn** (không phải Identity) → state_dict khớp đúng từng biến thể.

## 3.1 SobelGatedCNN (stem) — [modules.py:28-102](../experiment/detail/modules.py#L28)

Hai nhánh + cổng theo biên:
```
Nhánh a: conv3×3 chuẩn(x)                      → fa  (1,32,H,W)
Nhánh b: Sobel∂x,∂y(x) → conv3×3               → fb  (1,32,H,W)
Cổng   : magnitude = √(∂x² + ∂y²)              # độ lớn biên
         gate = sigmoid(conv1×1(magnitude))    → (1,32,H,W) ∈[0,1]
Output : fuse(fa + gate·fb)                    # vùng nhiều biên → khuếch đại nhánh Sobel
```
- **Sobel kernel cố định** (buffer, không học) — [modules.py:71-79](../experiment/detail/modules.py#L71): kx=[[1,0,-1],[2,0,-2],[1,0,-1]], ky=transpose. Áp depthwise (`groups=in_ch`).
- **Vì sao:** "khóa" mạng vào cạnh mảnh ngay từ đầu — đúng bản chất thành phần SS (chi tiết/cạnh).

## 3.2 CrossModalEdgeAttn — [modules.py:109-169](../experiment/detail/modules.py#L109)

Attention **kênh kiểu SE** (O(C²), không phải O(N²) như self-attention → tiết kiệm bộ nhớ ở 256×256) + **cổng không gian theo biên**:
```
ca = SE_channel_attention(x)          # (1,32,1,1)  trọng số theo kênh
edge_mag = √(Sobel_x(x̄)² + Sobel_y(x̄)²)   # x̄ = mean theo kênh
spatial_gate = sigmoid(conv(x)) · sigmoid(edge_mag)   # (1,1,H,W)
out = norm( proj(x · ca · spatial_gate) + x )   # residual + GroupNorm
```
- **Vì sao SE thay vì self-attention:** ảnh 256×256 → self-attention 65k×65k token = nổ bộ nhớ. SE attention rẻ, vẫn nắm tương tác chéo phương thức tại vùng biên.

## 3.3 BiMamba4Way — trái tim "Mamba" — [modules.py:206-261](../experiment/detail/modules.py#L206)

Quét ảnh như **4 chuỗi 1D** rồi tổng hợp:
```
x: (1,32,H,W) → flatten (1, H·W, 32)            # L = H·W = 65536
h_fwd = SSM(seq)                  # quét hàng trái→phải
h_bwd = SSM(seq.flip).flip        # phải→trái
w_fwd = SSM(seq theo cột)         # trên→dưới (rearrange (w h))
w_bwd = SSM(...).flip             # dưới→lên
out = proj(h_fwd + h_bwd + w_fwd + w_bwd) + shortcut    # gộp 4 hướng
```
- **Vì sao 4 hướng:** ảnh là 2D nhưng SSM là 1D → quét 4 chiều để mỗi pixel "thấy" ngữ cảnh mọi phía (giống Vision-Mamba/VMamba).

### 3.3.1 SelectiveSSM — bản PyTorch thuần (điểm kỹ thuật khó nhất)
📂 [mamba_torch.py](../experiment/detail/mamba_torch.py) — cài đặt **PyTorch thuần** (không phụ thuộc CUDA-kernel ngoài) để **portable** trên mọi GPU và dễ kiểm soát/sửa.

Mỗi SSM xử lý chuỗi `(B, L, d_model=32)`:
```
xz = in_proj(x)                  → tách xin(64), z(64)      # d_inner = expand·32 = 64
xin = SiLU(Conv1d_causal(xin))                              # trộn cục bộ theo thời gian
Δ,B,C = split(x_proj(xin))       # Δ=delta (input-dependent step), B,C
Δ = softplus(dt_proj(Δ))         → (B,L,64)
y = selective_scan(xin, Δ, A, B, C, D)                      # ← lõi
y = y · SiLU(z)                  → out_proj → (B,L,32)       # cổng nhân
```
**Phương trình SSM chọn lọc (S6):**
```
hₜ = Āₜ·hₜ₋₁ + B̄ₜ·xₜ        (trạng thái ẩn, mỗi vị trí có d_inner×d_state = 64×16 = 1024 số)
yₜ = Cₜ·hₜ + D·xₜ
với  Āₜ = exp(Δₜ·A),   A = −exp(A_log) < 0  → Āₜ ∈ (0,1)
```
`A,B,C,Δ` **phụ thuộc đầu vào** (selective) — đó là điểm khác RNN tuyến tính thường.

### 3.3.2 Parallel scan (vì sao nhanh) — [mamba_torch.py:_hillis_steele_scan](../experiment/detail/mamba_torch.py)
Đệ quy `hₜ = Āₜhₜ₋₁ + X̄ₜ` là **tuyến tính bậc 1** → kết hợp được bằng toán tử:
```
(A_L,H_L) ∘ (A_R,H_R) = (A_R·A_L,  A_R·H_L + H_R)
```
Dùng **Hillis–Steele inclusive scan**: thay vì lặp L=65536 bước tuần tự (rất chậm), chỉ cần `⌈log₂ L⌉ ≈ 16` bước vector hoá:
```
shift = 1,2,4,...,L/2:
   A_prev, H_prev = dịch (A,H) đi `shift` (pad đầu: A=1,H=0)
   H = A·H_prev + H ;  A = A·A_prev
```
- **Ổn định số:** làm việc trực tiếp trên `Ā∈(0,1)` (tích co lại), không vào log-space → không tràn.
- **Bộ nhớ:** train bọc `gradient checkpoint` (tính lại lúc backward) để vừa GPU.
- **Đã kiểm chứng** khớp scan tuần tự tham chiếu, sai số ~1e-6.
- Tốc độ: 5.7s → **1.2s/step** (so loop ngây thơ).

## 3.4 FreqEnhancedBlock (FEB) — [modules.py:268-295](../experiment/detail/modules.py#L268)

Tăng cường tần số cao bằng conv (không FFT):
```
sp = conv3×3(x)                                  # nhánh không gian
hf = x − AvgPool(x, k=7)                          # high-pass = ảnh − bản mượt
hf_feat = conv(hf) · sigmoid(hp_scale)            # khuếch đại HF học được
out = fuse(sp + hf_feat) + x                      # residual
```
- **Vì sao:** SS là chi tiết → nhấn thêm dải cao giúp giữ texture/cạnh mảnh.

## 3.5 Fusion head + tái dựng
`head`: conv3×3 → GELU → conv1×1 → **Tanh** (∈[−1,1]) → residual `0.1·` quanh baseline → clamp[0,1].

**Tái dựng cuối:** `F = BG_F + g·(LS_F + SS_F)` với `detail_gain` g — **Proposed-S g=1**, **Proposed-C g=1.15** (khuếch nhẹ 2 tầng gradient LS+SS → củng cố SF/AG/Qabf, chi phí cấu trúc nhỏ vì BG đã giữ cấu trúc toàn cục). Đây là lý do số Proposed-C ở RQ4 (g=1.15) khác bảng sweep RQ2b (g=1).

## 3.6 Chuẩn hoá SS train/inference (fix B — đừng quên!)
Mạng train trên SS **shift về [0,1]** (`SS·0.5+0.5`), head clamp [0,1]. Nên **inference phải shift y hệt rồi unshift**:
```python
# pipeline._fuse_detail
t = clip(SS·0.5 + 0.5, 0, 1)        # vào đúng miền đã train
ssf = net(tA, tB)                    # ∈[0,1]
return (ssf − 0.5)·2                 # unshift về ~0-centered
```
> Nếu quên (đưa SS thô): clamp giết chi tiết âm → SS_F std≈0.001 (mạng vô dụng). Đây là 1 trong 2 lỗi của vòng 1.

## 3.7 Hàm loss huấn luyện — [detail/loss.py](../experiment/detail/loss.py)
```
L = 10·L_grad + 1·L_MS-SSIM + 1·L_L1 + 0.5·L_freq + 0.1·L_edge
```
| Thành phần | Công thức | Mục đích |
|---|---|---|
| L_grad (×10) | ‖∇F − max(∇A,∇B)‖₁ | **trọng số lớn nhất** — ép giữ gradient mạnh nhất của 2 nguồn |
| L_MS-SSIM | 1−SSIM đa tỉ lệ (3 scale) | cấu trúc |
| L_L1 | ½(‖F−A‖₁+‖F−B‖₁) | trung thực cường độ |
| L_freq | ‖HF(F)−max(HF(A),HF(B))‖₁ | giữ tần số cao |
| L_edge | ‖edge(F)−max(edge(A),edge(B))‖₁ | giữ biên |

Tất cả **không giám sát** (so trực tiếp F với A,B, không cần ground-truth) — vì fusion không có nhãn "ảnh đúng".

---

## 4. Bảng tổng hợp shapes (1 cặp ảnh, biến thể full C4)

| Bước | Tensor | Shape | Thiết bị |
|---|---|---|---|
| Input A,B | grayscale | (256,256) | CPU |
| Decompose | BG/LS/SS ×2 | (256,256) ×6 | CPU |
| BG_F (RIME) | weight blend | (256,256) | CPU |
| LS_F (max-abs) | select | (256,256) | CPU |
| SS→net input | concat shifted | (1,2,256,256) | GPU |
| stem out | features | (1,32,256,256) | GPU |
| BiMamba flatten | sequence | (1,65536,32) | GPU |
| SSM state (ẩn) | per scan | (1,65536,64,16) | GPU |
| head out | residual | (1,1,256,256) | GPU |
| SS_F | unshift | (256,256) | CPU |
| F | BG_F+LS_F+SS_F | (256,256) | CPU |

## 5. "Tại sao" gói gọn 1 bảng (để trả lời thầy)

| Câu hỏi | Trả lời ngắn |
|---|---|
| Vì sao 3 thành phần? | Mỗi tầng tần số có thống kê khác → cần toán tử fusion khác (blend / chọn / học) |
| Vì sao guided filter? | Bảo toàn cạnh + O(N), nhanh hơn WLS/BLF (RQ1) |
| Vì sao metaheuristic cho BG? | Trọng số tối ưu per-image; nhưng chỉ an toàn cho nền mượt |
| Vì sao LS = max-abs? | Giữ tương phản cấu trúc; blend sẽ làm nhạt (bài học vòng 1) |
| Vì sao Mamba cho SS? | Ngữ cảnh toàn cục chi phí tuyến tính (rẻ hơn attention bậc 2) — novelty |
| Vì sao residual 0.1? | Mạng chỉ hiệu chỉnh nhẹ quanh baseline → ổn định, dễ hội tụ |
| Vì sao 2 biến thể S/C? | Nền `blend` mạnh fidelity cạnh/cấu trúc (S); nền `max` mạnh thông tin/tương phản (C, AG #1 cả 3 dataset) — chọn theo nhu cầu, cùng 1 framework |
| Điểm yếu MI nằm ở đâu? | Ở tầng NỀN (RQ2b), KHÔNG phải Mamba; `max` đã là trần không-train → cần nền HỌC để vượt (gap tới SOTA +0.7→+1.1, toàn deep end-to-end) |
| Vì sao pure-PyTorch Mamba? | Không phụ thuộc CUDA-kernel ngoài → portable mọi GPU, dễ kiểm soát; parallel-scan vẫn nhanh |
