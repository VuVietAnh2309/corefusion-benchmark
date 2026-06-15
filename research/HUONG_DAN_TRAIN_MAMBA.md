# Huấn luyện mạng chi tiết (CNN–Mamba) — bài toán KHÔNG NHÃN

> Trọng tâm: vì sao fusion **không có ground-truth** mà vẫn train được? "Tín hiệu giám sát" đến từ đâu, và làm sao biết mạng học đúng?
> Code: [train.py](../experiment/train.py) · [detail/loss.py](../experiment/detail/loss.py) · [detail/network.py](../experiment/detail/network.py) · [data/dataset.py](../experiment/data/dataset.py)

---

## 1. Bản chất: vì sao "không nhãn"?

Với phân loại/segmentation, ta có **nhãn đúng** (label) để mạng học theo. Với **image fusion thì KHÔNG**:
> Không tồn tại "ảnh hợp nhất lý tưởng" do con người tạo ra. Không ai biết chính xác ảnh CT+MRI hợp nhất *đúng* phải trông thế nào.

⇒ Không thể train kiểu **supervised** (so output với nhãn). Phải dùng **self-supervised / unsupervised**: ta **tự định nghĩa thế nào là "fusion tốt"** thông qua các tính chất của ảnh ra `F` **so với chính 2 nguồn `A, B`**. Hàm loss chính là "định nghĩa toán học" của fusion tốt.

```
Supervised:    loss = khác_biệt( output , NHÃN )          ← cần nhãn
Fusion (ta):   loss = khác_biệt( F , {tính chất của A, B} ) ← KHÔNG cần nhãn
```

Mạng chỉ học fusion cho thành phần **SS** (chi tiết nhỏ); BG dùng RIME/COA, LS dùng max-abs (không train).

---

## 2. Ý tưởng cốt lõi: "giữ được điều tốt nhất của cả hai nguồn"

Một ảnh fused tốt phải đồng thời:

| Nhóm ràng buộc | Đo bằng | Mục tiêu | Toán tử |
|---|---|---|---|
| **(a) Giữ chi tiết mạnh nhất** | gradient, cạnh, tần số cao | F phải sắc như **nguồn sắc hơn** | so với **max(A,B)** |
| **(b) Trung thực với nguồn** | SSIM, L1 cường độ | F không lệch khỏi **cả hai** nguồn | so với **A và B** |

- **(a)** ép F **không được mượt/nhạt hơn** nguồn mạnh: lấy `max(detail(A), detail(B))` làm "đích" → nghĩa là *union* chi tiết của 2 modality.
- **(b)** neo F vào nội dung thật của 2 nguồn để không "bịa" thông tin.

Hai nhóm này **mâu thuẫn có chủ đích** (sắc nét hơn ↔ trung thực hơn); **trọng số** giữa chúng định nghĩa "gu" fusion.

---

## 3. Hàm loss chi tiết — 5 thành phần ([loss.py](../experiment/detail/loss.py))

```
L = 10·L_grad  +  1·L_MS-SSIM  +  1·L_L1  +  0.5·L_freq  +  0.1·L_edge
```

| # | Loss | Công thức (F = output, A,B = nguồn) | Target | Ý nghĩa | Trọng số |
|---|---|---|---|---|---|
| 1 | **L_grad** | `‖ ∇F − max(∇A, ∇B) ‖₁`, với `∇x = √(Sobel_x² + Sobel_y²)` | **max** | Giữ **gradient mạnh nhất** của 2 nguồn → F sắc nét | **10** (lớn nhất) |
| 2 | **L_MS-SSIM** | `Σ_scale 0.5·[(1−SSIM(F,A)) + (1−SSIM(F,B))]`, 3 tỉ lệ | mean (A&B) | Giống **cấu trúc** cả hai nguồn (đa tỉ lệ) | 1 |
| 3 | **L_L1** | `0.5·(‖F−A‖₁ + ‖F−B‖₁)` | mean (A&B) | Neo **cường độ pixel**, không lệch xa | 1 |
| 4 | **L_freq** | `‖ |HP(F)| − max(|HP(A)|,|HP(B)|) ‖₁`, `HP(x)=x−AvgPool₇(x)` | **max** | Giữ **dải tần số cao** mạnh nhất | 0.5 |
| 5 | **L_edge** | `‖ edge(F) − max(edge(A),edge(B)) ‖₁` (Sobel magnitude) | **max** | Giữ **biên** mạnh nhất | 0.1 |

**Vì sao `max` cho (1,4,5) nhưng `mean` cho (2,3)?**
- Chi tiết/cạnh/tần số: ta muốn **lấy cái mạnh hơn** trong 2 modality (CT có xương sắc, MRI có mô) → `max` = *union* chi tiết. Nếu dùng `mean` sẽ ra trung bình → **nhạt** (đúng lỗi của blend mềm).
- Cấu trúc/cường độ: phải **trung thực với cả hai** để không bịa → `mean` (so cả A lẫn B).

**Vì sao `L_grad` nặng nhất (×10)?** Trong fusion y tế, **bảo toàn cạnh/gradient** là quan trọng nhất về thị giác (Qabf, AG). Đặt trọng số lớn để ưu tiên mục tiêu này; các term khác là ràng buộc phụ trợ.

> Tất cả đều **không cần nhãn** — chỉ dùng `F, A, B`. Đây chính là cách "không nhãn" mà vẫn có gradient để backprop.

---

## 4. Dữ liệu huấn luyện (cũng không nhãn) — [dataset.py](../experiment/data/dataset.py)

- Input mạng = **MLGF-SS** của A và B (đúng thành phần pipeline tạo lúc suy luận): decompose ảnh đầy đủ → lấy SS → cắt patch 128×128 → augment (lật ngang/dọc).
- **Không có file nhãn riêng** — "đích" nằm ngay trong loss (chính là A, B).
- SS được **shift về `[0,1]`** (`SS·0.5+0.5`) trước khi vào mạng, vì head mạng clamp `[0,1]`. Lúc suy luận unshift lại. → train & inference **cùng miền** (rất quan trọng để mạng không "lạc miền").

---

## 5. Vòng lặp huấn luyện — [train.py](../experiment/train.py)

```python
for epoch in range(1, 61):                       # 60 epoch
    for batch in loader:                         # batch=4
        SS_A = (batch["SS_A"]·0.5 + 0.5).clamp(0,1)   # shift [0,1]
        SS_B = (batch["SS_B"]·0.5 + 0.5).clamp(0,1)
        SS_F = model(SS_A, SS_B)                 # forward
        loss = 10·L_grad + L_ssim + L_l1 + 0.5·L_freq + 0.1·L_edge   # so với SS_A, SS_B
        loss.backward()
        clip_grad_norm_(model.parameters(), 1.0) # ổn định
        optimizer.step()                          # Adam, lr=1e-4
    scheduler.step()                              # cosine → eta_min=1e-6
    # lưu best theo avg_loss thấp nhất + checkpoint mỗi 10 epoch
```

- **Optimizer:** Adam (lr=1e-4, weight_decay=1e-4).
- **LR schedule:** CosineAnnealingLR (giảm mượt về ~1e-6) → hội tụ êm cuối train.
- **Clip grad norm = 1.0:** chặn gradient nổ (an toàn cho Mamba scan).
- **Gradient checkpointing** quanh Mamba scan → tiết kiệm bộ nhớ (tính lại lúc backward).
- **Best loss:** full=0.500, C3=0.507, C2=0.562 (60 epoch).

---

## 6. Thiết kế giúp train dễ & ổn định (không nhãn nên càng cần)

**Residual quanh baseline** — [network.py:90-105](../experiment/detail/network.py#L90):
```
baseline = α·SS_A + (1−α)·SS_B          # α học được (sigmoid) — trung bình có trọng số
SS_F = clamp( baseline + 0.1·residual , 0, 1 )   # mạng chỉ học HIỆU CHỈNH NHỎ
```
- Lúc khởi tạo, `residual≈0` → output ≈ trung bình 2 nguồn (đã là kết quả **hợp lý**, không phải nhiễu).
- Mạng chỉ cần học **±0.1 hiệu chỉnh** quanh baseline → **dễ hội tụ**, không phải "dựng ảnh từ số 0".
- `Tanh` ở residual giữ trong `[−1,1]`; `clamp[0,1]` giữ output hợp lệ.

---

## 7. ⭐ Làm sao biết train "đúng" khi KHÔNG có nhãn?

Đây là câu hỏi quan trọng nhất khi trình bày:

1. **Loss giảm ≠ chất lượng tuyệt đối.** Loss chỉ nói "mạng đang tối ưu **proxy** mà ta định nghĩa". Vì proxy do ta đặt ra, loss thấp **không tự động** = ảnh đẹp.
2. **Thước đo thật = 12 metric chuẩn khách quan trên test set** (RQ4; bộ **8 lõi** để z-score: EN, SD, SF, AG, MI, VIF, Qabf, SSIM) — đo bằng code chuẩn port MMIF-CDDFuse, so với SOTA. Đây là "validation" thực sự thay cho nhãn.
3. **Ablation RQ3 là bằng chứng then chốt:** so **C4 (mạng học)** với **C1 (max-abs, không học)**:
   - Qabf: 0.492 (C1) → **0.598 (C4)**, tăng đơn điệu C1<C2<C3<C4.
   - ⇒ chứng minh **loss tự giám sát thực sự dạy được điều có ích** — mạng học vượt quy tắc cố định, không chỉ "khớp proxy vô nghĩa".

> Tóm lại: **loss self-supervised** dạy mạng *trong lúc train*; **metric khách quan + ablation** kiểm chứng *sau khi train* — thay thế vai trò của nhãn.

---

## 8. Tóm tắt 1 hình

```
        ┌─────────── KHÔNG có nhãn ───────────┐
SS_A,SS_B ─► [CNN–Mamba] ─► SS_F
                              │
              loss = 10·grad + ssim + l1 + 0.5·freq + 0.1·edge
                              │   (so SS_F với SS_A, SS_B; max cho chi tiết, mean cho cấu trúc)
                              ▼ backprop
                         cập nhật mạng
   ── sau train ──► eval 12 metric chuẩn trên test (RQ4) + ablation C1↔C4 (RQ3) = "nhãn gián tiếp"
```

**3 ý chốt để trả lời thầy:**
1. Fusion **không nhãn** → train **self-supervised**: loss so F với chính 2 nguồn.
2. "Fusion tốt" = **max(chi tiết A,B)** + **trung thực(A,B)**; trọng số (grad×10) định hình mục tiêu.
3. Vì không có nhãn, **chất lượng được kiểm chứng bằng metric khách quan + ablation**, không phải bằng giá trị loss.

---

## 9. Train MỘT lần — hai biến thể KHÔNG train lại

Câu hỏi thầy hay hỏi: *"Proposed-S và Proposed-C có phải train 2 mạng khác nhau không?"* → **KHÔNG.**

- Mạng CNN–Mamba (SS) **train đúng 1 lần** rồi **đóng băng**. Cả hai biến thể **dùng chung 1 checkpoint** (`detail_full_best.pth`).
- Hai biến thể **chỉ khác ở phần KHÔNG học**: luật nền (`base_rule` = `blend`/`max`) + hệ số tái dựng `g` (1 / 1.15) — toán tử numpy, đổi tức thì, **không đụng mạng**.

**Vì sao nâng điểm yếu EN/SD/MI mà KHÔNG cần train lại Mamba?** Vì các chỉ số đó do **tầng NỀN** quyết định (thí nghiệm RQ2b), còn Mamba chỉ lo **tầng chi tiết SS** (cao-tần, năng-lượng nhỏ). Bằng chứng: RQ3 cho thấy C1 (max-abs, *không* Mamba) còn cho SD/MI **thô cao hơn** C4 (có Mamba) → retrain Mamba không kéo được nhóm thông tin. Nên ta **giữ nguyên Mamba đã train tốt**, chỉ chỉnh nền → ra Proposed-C.

**Khi nào MỚI cần train tiếp (tương lai)?** Để nhích **MI** thực chất (hiện `max` đã là trần không-train, gap tới SOTA +0.7→+1.1), cần một **module NỀN học được** với loss hướng-thông-tin (MI + SD) — **Mamba vẫn đóng băng**. Đây là hướng để ngỏ, ngoài phạm vi hiện tại.
