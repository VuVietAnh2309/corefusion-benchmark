# Kịch bản thuyết trình (văn nói) — Phương pháp & Kết quả

> Lời nói liền mạch để em đọc/nhớ, đi theo từng slide. Các cụm trong ngoặc `(thuật ngữ / ký hiệu)` là để bám sát chữ trên slide — em có thể đọc hoặc lướt qua tuỳ nhịp. Phần `[Trên slide: …]` không đọc. (Bản chi tiết đầy đủ ở `THUYET_TRINH_METHOD.md`.)

---

## Mở đầu

Em chào thầy cô ạ. Hôm nay em xin trình bày phương pháp của em về bài toán **ghép ảnh y khoa đa phương thức** (multimodal medical image fusion — MMIF). Nếu cần tóm gọn cả bài trong một câu, thì ý tưởng của em là: thay vì dùng một quy tắc chung để ghép cả tấm ảnh, em **tách ảnh ra thành ba tầng theo tần số, rồi ghép mỗi tầng bằng đúng một toán tử phù hợp với tính chất của tầng đó**. Em gọi đây là tư tưởng "phân vai theo tần số" (role assignment by frequency). Toàn bộ phần sau chỉ là làm rõ: mỗi tầng dùng toán tử gì, và vì sao chọn như vậy.

---

## Slide 1 — Bài toán và động lực

[Trên slide: ví dụ CT–MRI, PET–MRI]

Ghép ảnh, tức là từ hai ảnh nguồn (ký hiệu `I_A` và `I_B`) chụp bổ trợ cho nhau, em tạo ra một ảnh duy nhất (ảnh fused, ký hiệu `F`) chứa thông tin của cả hai. Ví dụ, ảnh CT cho thấy rõ xương, còn ảnh MRI cho thấy rõ mô mềm; ghép lại em có một ảnh nhìn được cả hai. Tương tự, ảnh chức năng (PET hoặc SPECT) là ảnh màu, còn MRI là ảnh giải phẫu; ghép lại thì màu chức năng được đặt đúng vào vị trí giải phẫu.

Em làm thí nghiệm trên ba bộ dữ liệu não của Harvard (CT–MRI, PET–MRI, SPECT–MRI), mỗi bộ hai mươi tư cặp ảnh để kiểm thử.

Điều khiến bài toán này khó là có một **sự đánh đổi cố hữu** (trade-off). Nếu em ghép theo kiểu trộn trung bình (blend) thì ảnh giữ được cấu trúc tốt, nhưng lại bị nhạt tương phản, làm tụt các chỉ số về lượng thông tin (entropy EN, thông tin tương hỗ MI, độ lệch chuẩn SD). Ngược lại, nếu ghép theo kiểu giữ tương phản thật mạnh thì giàu thông tin hơn, nhưng lại dễ mất cạnh và chi tiết. Đóng góp chính của em, mà em sẽ chứng minh ở phần sau, là **tách được sự đánh đổi này ra**, để cải thiện nhóm chỉ số đang yếu mà không phải hi sinh nhóm đang mạnh.

---

## Slide 2 — Tổng quan pipeline

[Trên slide: sơ đồ 4 bước]

Quy trình của em gồm bốn bước nối tiếp. Bước một, em dùng phép **phân rã đa mức bằng bộ lọc dẫn hướng** (Multi-Level Guided Filter — viết tắt **MLGF**) để tách mỗi ảnh thành ba tầng: tầng nền mượt (background — `BG`), tầng cấu trúc lớn (large-scale — `LS`), và tầng chi tiết nhỏ (small-scale — `SS`). Bước hai, em ghép tầng nền (`BG`), và chính ở bước này em đưa ra hai phương án, tạo thành hai biến thể là **Proposed-S** và **Proposed-C**. Bước ba, em ghép tầng cấu trúc (`LS`) bằng một quy tắc đơn giản, và ghép tầng chi tiết (`SS`) bằng một mạng học sâu. Bước bốn, em cộng ba tầng lại để dựng ra ảnh cuối.

Một điểm em nhấn ngay từ đầu: vì ba tầng cộng lại đúng bằng ảnh gốc (`BG + LS + SS = I`), nên em **không cần một phép biến đổi ngược** (inverse transform) nào cả. Điều này giúp phương pháp ổn định và không sinh ra sai số tái dựng.

---

## Slide 3 — Phân rã đa mức bằng bộ lọc dẫn hướng (MLGF)

[Trên slide: công thức guided filter + 3 tầng]

Phép phân rã của em tên là **MLGF** (Multi-Level Guided Filter — bộ lọc dẫn hướng đa mức), và viên gạch xây nên nó là **bộ lọc dẫn hướng** (guided filter — viết tắt `GF`). Đây là một bộ lọc đặc biệt ở chỗ nó làm mượt ảnh nhưng vẫn giữ được cạnh (edge-preserving), và chạy rất nhanh. Cách nó hoạt động thể hiện ở hệ số `a` trong công thức (`a = σ² / (σ² + ε)`): ở vùng phẳng, phương sai nhỏ nên `a` tiến về không, bộ lọc trả về giá trị trung bình, tức là làm mượt; còn ở vùng có cạnh, phương sai lớn nên `a` tiến về một, bộ lọc giữ gần như nguyên ảnh. Tham số chính quy hoá (epsilon — `ε`) điều khiển mức độ mượt: `ε` càng lớn thì ảnh ra càng mượt.

Chính vì em lọc ở **nhiều mức** độ mượt khác nhau nên phương pháp mang tên "đa mức" (multi-level). Cụ thể, như Algorithm 1 trên slide, em lọc ảnh gốc `I` ở hai mức, dùng cùng ảnh đó làm hướng dẫn (self-guided). Mức thứ nhất dùng bán kính lớn `r_ℓ = 45`, cho ra **tầng nền** `BG = GF(I; r_ℓ, ε)` — một nền rất mượt. Mức thứ hai dùng bán kính nhỏ hơn `r_m = 15`, cho ra một ảnh trung gian mượt vừa, em ký hiệu là `M`.

Từ hai ảnh lọc này em định nghĩa ba tầng cộng được: **tầng nền** `BG` chính là ảnh lọc rất mượt vừa nói; **tầng cấu trúc lớn** `LS = M − BG`; và **tầng chi tiết nhỏ** `SS = I − M`. Vì `r_ℓ` lớn hơn `r_m`, ba tầng này cộng lại đúng bằng ảnh gốc — `I = BG + LS + SS` một cách chính xác — nên em không cần phép biến đổi ngược nào. Về mặt trực giác, nền mượt `BG` giữ độ sáng và tương phản tổng thể, còn **toàn bộ cấu trúc giải phẫu dồn vào hai tầng `LS` và `SS`**.

Em chọn bộ lọc này thay vì biến đổi sóng con (wavelet — DWT) vì nó vừa giữ cạnh tốt, vừa nhanh dưới mười mili-giây, lại cho entropy cao hơn — điều này em có kiểm chứng trong phần phân tích (ablation, thí nghiệm RQ1). Em cũng để `ε` ở mức tương đối lớn (`ε = 0.2`) để tầng nền thật sự mượt; nếu để quá nhỏ thì tầng nền gần như trùng ảnh gốc (`BG ≈ I`), làm hai tầng kia gần như bằng không, mất hết ý nghĩa phân tầng.

---

## Slide 4 — Tư tưởng cốt lõi: phân vai theo tần số

[Trên slide: bảng tầng ↔ toán tử]

Bảng trên tóm tắt tư tưởng phân vai: nền `BG` ghép bằng tối ưu hoặc max mềm, cấu trúc `LS` bằng max-abs, chi tiết `SS` bằng mạng học. Em chỉ xin lưu ý một điểm sẽ chứng minh ở phần thực nghiệm: **đòn bẩy chất lượng nằm ở cách ghép tầng nền, không phải ở thuật toán tối ưu** (ablation RQ2 và RQ2b).

---

## Slide 5 — Ghép tầng nền, phương án một: Proposed-S

[Trên slide: công thức blend + fitness RIME]

Em có hai phương án ghép tầng nền, bù trừ cho nhau. Phương án thứ nhất, Proposed-S, thiên về giữ cấu trúc (structure-favouring).

Cách làm là em chia tầng nền thành các ô mười sáu nhân mười sáu, rồi đi tìm một **bản đồ trọng số** (weight map — ký hiệu `Ŵ`), tức mỗi vùng ảnh trộn hai nguồn theo một tỉ lệ riêng, theo công thức `BG_F = Ŵ·BG_A + (1−Ŵ)·BG_B`. Bản đồ trọng số này được tìm sao cho tối ưu một **hàm chất lượng** (fitness — `J`) gồm bốn thành phần: entropy, độ tương đồng cấu trúc, thông tin tương hỗ và chất lượng truyền cạnh, với trọng số lần lượt là `0.25, 0.35, 0.25, 0.15`. Em giải bằng thuật toán tối ưu **RIME** (Rime Optimization Algorithm — một metaheuristic lấy cảm hứng từ hiện tượng băng giá đóng, công bố năm 2023), với quần thể hai mươi cá thể và tám mươi vòng lặp.

Một chi tiết quan trọng: em **chỉ dùng cách trộn (blend) này cho tầng nền, không dùng cho hai tầng kia**. Lý do là trộn tức là lấy trung bình, mà lấy trung bình chỉ an toàn với tầng nền mượt; nếu đem trộn các tầng mang cạnh thì làm nhạt cạnh. Nhờ giam thuật toán tối ưu trong tầng nền như vậy, biến thể Proposed-S giữ được độ trung thực về cạnh và cấu trúc tốt nhất (mạnh ở Qabf và hệ số tương quan CC).

---

## Slide 6 — Ghép tầng nền, phương án hai: Proposed-C — phần đột phá

[Trên slide: công thức soft-max + minh hoạ biên độ/pha Fourier]

Phương án thứ hai, Proposed-C, là phần em tâm đắc nhất, vì nó giải quyết đúng cái đánh đổi em nói ở đầu.

Vấn đề là: dù tối ưu kiểu gì, việc trộn trung bình vẫn kéo tương phản của hai ảnh nền về khoảng giữa, làm tụt các chỉ số thông tin. Cho nên em thay cách trộn bằng một phép gọi là **max mềm** (soft-max, hay chuẩn p — p-norm, với `p = 8`), theo công thức `BG_F = (BG_A⁸ + BG_B⁸)^(1/8)`. Thay vì lấy trung bình, em lấy giá trị lớn hơn của hai nền, nhưng theo công thức mềm này để cho ra histogram mượt và giàu entropy hơn so với lấy max cứng. Vì tầng nền vốn đã mượt, nên lấy max kiểu này **không tạo ra cạnh giả**, nhờ đó nâng được thông tin và tương phản mà chất lượng cạnh vẫn giữ.

Nhưng điểm thật sự mới nằm ở bước thứ hai: **tăng cường biên độ trong miền Fourier** (Fourier amplitude enhancement). Em xin giải thích. Khi biến đổi một ảnh sang miền tần số bằng biến đổi Fourier (`F̂ = FFT(F)`), ảnh được tách thành hai thành phần độc lập: một là **biên độ** (amplitude — `|F̂|`), ứng với năng lượng và độ tương phản, tức lượng thông tin; hai là **pha** (phase — `∠F̂`), ứng với vị trí các cạnh, tức cấu trúc. Điểm mấu chốt là hai thành phần này độc lập với nhau.

Cho nên em làm thế này: em **giữ nguyên phần pha** (`∠F̂₀`) của ảnh đã ghép, để cạnh không bị động đến; rồi em chỉ **kéo phần biên độ** tiến về phía phổ giàu hơn của hai nguồn, tức về `max(|Â|, |B̂|)`, với mức kéo là hai mươi lăm phần trăm (hệ số `α = 0.25`); đồng thời giữ nguyên thành phần một chiều (DC, tức `(0,0)`) để không đổi độ sáng trung bình.

Ý nghĩa của bước này, em xin nhấn mạnh: **một toán tử làm trong miền không gian (spatial) thì luôn vướng đánh đổi — cứ muốn thêm thông tin là đụng vào cạnh. Nhưng trong miền Fourier, thông tin (biên độ) và cạnh (pha) tách rời nhau, nên em chỉ chỉnh biên độ và khoá pha lại, nhờ vậy nâng được thông tin mà không làm hỏng cạnh.** Đây chính là cách em phá được đánh đổi mà các phương pháp xử lý trong miền không gian không tránh nổi. Kết quả cụ thể: riêng nhờ bước Fourier này, chỉ số entropy (EN) trên bộ CT của em nhảy từ khoảng hạng hai mươi ba lên hạng tư, trong khi các chỉ số cạnh vẫn ở nhóm dẫn đầu.

---

## Slide 7 — Ghép tầng cấu trúc và tầng chi tiết

[Trên slide: công thức max-abs + sơ đồ mạng 4 khối]

Với tầng cấu trúc lớn (`LS`), vì nó mang cạnh giải phẫu mạnh, em ghép bằng cách **chọn giá trị có độ lớn tuyệt đối cao hơn** (max-absolute, max-abs) giữa hai nguồn. Đây là quy tắc kinh điển, đơn giản, không cần học, giúp giữ cạnh khoẻ hơn.

Với tầng chi tiết nhỏ (`SS`), em dùng một **mạng kết hợp CNN và Mamba** (`SS_F = g_θ(SS_A, SS_B)`), gồm bốn khối. Khối đầu là mạng tích chập có cổng theo cạnh (Sobel-gated CNN), để nhấn vùng có gradient cao. Khối thứ hai là attention chéo giữa hai phương thức (cross-modal edge attention), để hai ảnh trao đổi thông tin tại các điểm cạnh. Khối thứ ba là khối Vision-Mamba quét bốn hướng (BiMamba), giúp mạng nắm ngữ cảnh toàn cục với chi phí chỉ tuyến tính theo kích thước — rẻ hơn nhiều so với attention thường (vốn bậc hai). Mỗi lần quét là một mô hình không gian-trạng thái (state-space model — SSM), với hồi quy dạng `h_t = Ā_t·h_{t−1} + B̄_t·x_t`. Khối thứ tư tăng cường dải tần số cao (frequency-enhanced block — FEB).

Ở khối Mamba này em có một đóng góp kỹ thuật. Cài đặt gốc của Mamba dùng một nhân CUDA đặc biệt (fused kernel), mà nhân đó **không chạy được trên dòng GPU đời mới như RTX 5090**. Cho nên em **viết lại bằng PyTorch thuần** theo thuật toán quét song song (parallel scan, kiểu Hillis–Steele), vừa chạy được trên mọi đời GPU, vừa được kiểm chứng khớp với bản tuần tự đến sai số một phần triệu (`~10⁻⁶`).

Một điểm nữa: mạng của em **học mà không cần ảnh nhãn** (không có ground-truth), vì bài toán ghép vốn không có đáp án đúng. Em thiết kế hàm mất mát (loss) ép ảnh ghép bám theo đáp ứng lớn nhất của hai nguồn, đặc biệt ưu tiên giữ gradient (số hạng `L_grad` có trọng số 10). Và em huấn luyện mạng trên đúng tầng chi tiết mà nó gặp lúc suy luận, nên không bị lệch miền dữ liệu giữa lúc học và lúc dùng.

---

## Slide 8 — Tái dựng ảnh

[Trên slide: công thức tái dựng]

Cuối cùng, em cộng ba tầng đã ghép lại, với một hệ số khuếch đại nhẹ cho hai tầng mang chi tiết (detail gain — `g`), theo công thức `F₀ = BG_F + g·(LS_F + SS_F)`. Với Proposed-S thì `g = 1`; với Proposed-C em để `g = 1.15`, tức khuếch đại nhẹ phần chi tiết để củng cố các chỉ số cạnh và tần số (SF, AG, Qabf), mà gần như không tốn gì về cấu trúc, vì cấu trúc toàn cục đã nằm ở tầng nền. Với Proposed-C, sau khi cộng xong em mới áp bước tăng cường Fourier đã nói.

Tóm lại, hai biến thể khác nhau ở tầng nền: Proposed-S dùng cách trộn tối ưu (RIME blend) nên thiên về cạnh và cấu trúc; còn Proposed-C dùng max mềm cộng Fourier nên thiên về thông tin và tương phản. Hai biến thể cho người dùng lựa chọn theo nhu cầu.

---

## Slide 9 — Kết quả chính

[Trên slide: bảng z-score #7/#13/#9]

Bây giờ em xin sang phần kết quả. Em so sánh với một sân lớn gồm khoảng ba mươi ba phương pháp gần đây, trong đó phần lớn số liệu do các thầy đã kiểm chứng sẵn. Để có một con số tổng, em chuẩn hoá mười chỉ số về cùng một thang rồi lấy trung bình, gọi là điểm z-score (`Z = (x − μ) / σ`); điểm dương nghĩa là trên mức trung bình của cả sân.

Kết quả: biến thể Proposed-C của em đứng **hạng bảy trên bộ CT, hạng mười ba trên bộ PET, và hạng chín trên bộ SPECT** (`#7 / #13 / #9`), trong tổng số hơn ba mươi phương pháp. Xét riêng từng chỉ số thì còn ấn tượng hơn: Proposed-C **đứng hạng nhất về gradient (AG) trên cả PET và SPECT, hạng nhất về tần số (SF) trên SPECT, và hạng nhất về độ tương phản (SD) trên PET**. Riêng entropy (EN), nhờ bước Fourier, em vươn lên hạng tư trên bộ CT.

Em xin nhấn mạnh: Proposed-C **dẫn đầu hẳn ở mảng cạnh, tần số và tương phản**, đứng trong nhóm mười phương pháp tốt nhất giữa ba mươi ba phương pháp; những phương pháp xếp trên đều là mô hình học sâu hạng nặng, trong khi phần học của em nhỏ hơn họ khoảng mười sáu lần.

---

## Slide 10 — Hiệu năng tính toán

[Trên slide: bảng params / thời gian]

Về độ nhẹ, đây cũng là một điểm mạnh. Phần học duy nhất trong cả pipeline là mạng chi tiết, chỉ có **không phẩy không sáu hai triệu tham số** (0.062 M params, khoảng 7.44 GFLOPs). Để so sánh, các mạng ghép ảnh dùng CNN hay Transformer (như SwinFusion, CDDFuse) thường nặng khoảng một triệu tham số, còn các mô hình diffusion thì hơn cả chục triệu. Tức mô hình của em nhẹ hơn khoảng một bậc.

Về tốc độ, biến thể Proposed-C chạy hết khoảng **không phẩy mười tám giây cho mỗi ảnh** (`~0.18 s`), đủ nhanh để dùng tương tác. Còn Proposed-S chậm hơn nhiều, khoảng mười chín giây, do phải chạy thuật toán tối ưu (RIME). Vì vậy em coi Proposed-C là cấu hình chủ lực: vừa xếp hạng cao hơn, lại vừa nhanh hơn Proposed-S khoảng một trăm lần; còn Proposed-S là phương án cho trường hợp ưu tiên cấu trúc và chạy ngoại tuyến.

---

## Slide 11 — Thực nghiệm phân tích (ablation)

[Trên slide: bảng RQ1–RQ3 + RQ2b]

Để chứng minh từng quyết định thiết kế đều có cơ sở, em làm một loạt thí nghiệm phân tích (ablation), đánh số từ RQ1 đến RQ3.

Thí nghiệm RQ1 khẳng định bộ lọc của em (MLGF) cho entropy cao nhất trong nhóm bộ lọc chạy thời gian thực, và thêm nhiều tầng kiểu wavelet cũng không giúp tốt hơn.

Thí nghiệm RQ2 cho thấy hai thuật toán tối ưu — RIME và **COA** (Coati Optimization Algorithm, lấy cảm hứng từ tập tính con coati) — cho kết quả gần như nhau. Điều này nghe có vẻ là điểm yếu, nhưng thực ra **củng cố đúng thông điệp của em**: thuật toán tối ưu không phải đòn bẩy chính, vì nó chỉ ghép tầng nền mượt.

Thí nghiệm quan trọng nhất là RQ2b: em giữ nguyên hai tầng kia, chỉ thay đổi cách ghép tầng nền (mean, các kiểu saliency, và max). Kết quả cho thấy phép lấy max thắng toàn bộ nhóm chỉ số thông tin (EN, SD, MI) trên cả ba bộ. Nhờ đó em **truy ra rằng điểm yếu về thông tin nằm ở cách ghép tầng nền, chứ không phải ở mạng Mamba**. Hai đầu của thí nghiệm này chính là hai biến thể Proposed-S (blend) và Proposed-C (max).

Thí nghiệm RQ3 khẳng định mạng học của em có giá trị thật: chất lượng truyền cạnh (Qabf) tăng đều khi thêm từng khối vào mạng, từ `0.492` (chỉ max-abs, không học) lên `0.598` (mạng đầy đủ).

---

## Slide 12 — Hạn chế và kết luận

[Trên slide: điểm mạnh / hạn chế / hướng phát triển]

Em cũng xin nói thẳng về hạn chế. Chỉ số còn yếu nhất của em là thông tin tương hỗ (mutual information — MI). Lý do là chỉ số này bất biến với các phép biến đổi đơn điệu, nên không thể cải thiện bằng hậu xử lý; và phép lấy max đã là trần của mọi quy tắc không học, trong khi các phương pháp dẫn đầu đều ghép ở mức đặc trưng (feature-level). Hướng phát triển là thay tầng nền bằng một module học có định hướng thông tin (loss có số hạng MI và SD), mà vẫn giữ nguyên mạng Mamba (đóng băng, không huấn luyện lại).

Tóm lại, đóng góp của em gồm ba điểm. Một là tư tưởng phân vai theo tần số, đơn giản và có bằng chứng thực nghiệm. Hai, cũng là điểm tâm đắc nhất, là kỹ thuật tăng cường biên độ Fourier, giúp phá được đánh đổi giữa thông tin và cạnh. Ba là một mạng Mamba thuần PyTorch rất nhẹ (0.062 M tham số) và chạy được trên mọi GPU. Em xin hết, và rất mong nhận được góp ý của thầy cô ạ.

---

## Phụ lục — Câu chuyển slide tự nhiên (nối mạch cho mượt)

- Vào method: *"Sau khi đã thấy bài toán, em xin đi vào chi tiết phương pháp ạ."*
- Sau MLGF, vào phân vai: *"Có ba tầng (BG, LS, SS) rồi, thì câu hỏi tiếp theo là ghép mỗi tầng thế nào — và đây là phần cốt lõi."*
- Vào Proposed-C: *"Phương án vừa rồi (Proposed-S) giữ cấu trúc tốt, nhưng còn một điểm yếu, và đây là cách em khắc phục."*
- Vào kết quả: *"Đó là toàn bộ phương pháp. Bây giờ em xin trình bày nó hoạt động tốt đến đâu."*
- Vào hạn chế: *"Bên cạnh điểm mạnh, em cũng xin thẳng thắn về một hạn chế còn lại."*

---

## Ba con số phải nhớ (nếu quên hết thì nhớ ba cái này)
1. Thứ hạng tổng (z-score): **hạng 7 / 13 / 9** trên ba bộ (CT / PET / SPECT).
2. Đỉnh chỉ số: **hạng nhất về gradient (AG), tần số (SF), tương phản (SD)**.
3. Độ nhẹ và nhanh: **0,062 triệu tham số (params), 0,18 giây mỗi ảnh.**

---

## Bảng thuật ngữ & ký hiệu nhanh (phòng khi thầy hỏi)

**Tên phương pháp / thuật toán:**
| Viết tắt | Tên đầy đủ |
|---|---|
| **MMIF** | Multimodal Medical Image Fusion — ghép ảnh y khoa đa phương thức |
| **MLGF** | Multi-Level Guided Filter — bộ lọc dẫn hướng đa mức (phép phân rã) |
| **GF** | Guided Filter — bộ lọc dẫn hướng (viên gạch của MLGF) |
| **RIME** | Rime Optimization Algorithm — tối ưu cảm hứng băng giá (Proposed-S) |
| **COA** | Coati Optimization Algorithm — tối ưu so sánh ở RQ2 |
| **CNN** | mạng tích chập (khối stem có cổng Sobel) |
| **SSM** | State-Space Model — mô hình không gian-trạng thái (lõi Mamba) |
| **BiMamba** | Vision-Mamba quét 2 chiều / 4 hướng |
| **FEB** | Frequency-Enhanced Block — khối tăng cường tần số cao |
| **FFT** | biến đổi Fourier nhanh |
| **Proposed-S / -C** | hai biến thể: S = structure (RIME blend), C = contrast (soft-max + Fourier) |

**Ký hiệu toán:**
| Ký hiệu | Nghĩa |
|---|---|
| `I_A, I_B` / `F` | hai ảnh nguồn / ảnh ghép (fused) |
| `BG / LS / SS` | tầng nền / cấu trúc lớn / chi tiết nhỏ |
| `ε = 0.2`, `r_ℓ=45, r_m=15` | tham số chính quy hoá & 2 bán kính của MLGF |
| `Ŵ` | bản đồ trọng số (Proposed-S) |
| `p = 8` | bậc của max mềm (Proposed-C) |
| `|F̂|, ∠F̂` | biên độ, pha trong miền Fourier |
| `α = 0.25` | mức tăng cường biên độ Fourier |
| `g` (1 hoặc 1.15) | hệ số khuếch đại chi tiết |

**Chỉ số (10 thang, chia 3 nhóm):**
| Nhóm | Chỉ số |
|---|---|
| I — Thông tin/Tương phản | EN, SD, MI, VIF |
| II — Cạnh/Gradient | SF, AG, Qabf |
| III — Trung thực/Tương quan | SCD, CC, PSNR |
