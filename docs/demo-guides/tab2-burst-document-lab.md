# Tab 2 — `Burst Document Lab`: Hướng dẫn trực quan Step-by-Step, Kịch bản Demo & Use Cases

Tài liệu hướng dẫn trình diễn **Tab 2 (`Burst Document Lab`)** của ứng dụng **Document Denoising & X-Ray Studio** (`app/tabs/burst_lab.py`).

- **Live Demo:** https://ocr-filter-studio.streamlit.app/ *(bấm mục `Burst Document Lab` trên Top Navigation Header)*
- **Chạy cục bộ:** `uv run streamlit run app/main.py`
- **Bản Word đầy đủ ảnh (để in / nộp báo cáo):** [`tab2-burst-document-lab.docx`](tab2-burst-document-lab.docx)
- **Tài liệu liên quan:** [`docs/demo-guides/README.md`](README.md) · [`tab1-document-studio-xray.md`](tab1-document-studio-xray.md) · [`docs/spec.md`](../spec.md)

---

## 1. Mục tiêu & Đối tượng sử dụng của Tab 2

Tab 2 chuyên phục hồi **chuỗi 3–7 ảnh chụp tài liệu cầm tay liên tiếp trong điều kiện thiếu sáng và rung tay**, dựa trên 2 nguyên lý xử lý ảnh cổ điển:

1. **Giảm nhiễu đa khung (Multi-Frame Averaging):** Khi đăng ký khớp các khung hình bằng **`ORB + RANSAC Homography`** (`burst_orb_homography`), phép lấy trung bình giúp triệt tiêu nhiễu cảm biến Gaussian ngẫu nhiên theo quy luật xấp xỉ $\sqrt{N}$, giữ lại nét chữ sắc nét hơn hẳn lọc đơn khung.
2. **Cơ chế Fallback 3 tầng an toàn:**
   - Nếu có `3–7` khung đủ đặc trưng → **`burst_orb_homography`**.
   - Nếu thiếu keypoint / quá mờ → tự động fallback sang **`burst_phase_correlation`**.
   - Nếu người dùng cung cấp **`< 3` khung** → tự động fallback sang **`burst_fallback_single_frame`** (xử lý trực tiếp `Frame #1`, không crash).
3. **Chuẩn hóa sáng sau gộp khung:** `M2 Illumination Norm` và `CLAHE` luôn chạy **sau** bước `burst_merged` để không khuếch đại nhiễu cảm biến ở vùng tối.

---

## 2. Hướng dẫn cầm tay chỉ việc từng bước (7 ảnh Infographic tiếng Việt chi tiết)

Mỗi ảnh đều có **thanh tiêu đề**, **khung/oval/mũi tên đỏ đánh số**, và **bảng chú thích 2 cột tiếng Việt ngay dưới ảnh** giải thích **(a) Tên thành phần**, **(b) Chức năng là gì**, và **(c) Khi thay đổi / bấm thì kết quả ra sao**.

### Step 1 — Tổng quan Tab 2, chọn Preset & Nguồn khung hình (`①` → `⑧`)
- **`①` Top Nav `Burst Document Lab`:** Chuyển sang Tab 2 mà không mất trạng thái từ Tab 1.
- **`②` `Burst Demo Preset`:** 3 kịch bản dựng sẵn (`Hand-Held Dark Receipt (5 Frames)`, `Heavy Shake + Low Light (7 Frames)`, `Fallback Demo (<3 Frames)`). Chỉnh tay slider tự đổi sang `Custom`.
- **`③` `Reset to Preset`:** Khôi phục ngay toàn bộ tham số về đúng preset đang chọn.
- **`④` `Burst Source`:** Chọn `Synthetic Burst Generator` (tự sinh chuỗi rung tay) hoặc `Upload Frames (3–7)`.
- **`⑤` `Optional Base Image Override`:** Tải ảnh sạch riêng để sinh chuỗi Burst trên ảnh của chính bạn.
- **`⑥` `Sample Base Image`:** Chọn hóa đơn mẫu EN/VI có sẵn (tự nạp `Ground-Truth Text`).
- **`⑦` Banner `Multi-Frame Alignment Active`:** Xác nhận đã đăng ký thành công 5 khung bằng `burst_orb_homography`.
- **`⑧` 4 thẻ KPI nhanh:** `burst_orb_homography` | `Frames = 5` | **`Residual Sigma = 5.76`** (giảm từ `σ = 20.0`) | **`Latency = 400.4 ms`**.

![Step 1: Tổng quan Tab 2, chọn Preset và Nguồn khung hình](images/tab2/step01-overview-presets.png)

---

### Step 2 — Toàn bộ thanh trượt giả lập Burst & Tùy chọn hậu kỳ (`①` → `⑧`)
- **`①` `Number of Frames (N = 1–7)`:** Từ `3–7` bật căn chỉnh đa khung; `< 3` tự fallback về đơn khung.
- **`②` `Sensor Noise Strength σ (0–50)`:** Nhiễu hạt Gaussian độc lập bơm vào từng khung.
- **`③` `Hand-Shake Max Shift (0–8 px)`:** Độ lệch rung tay tối đa giữa các khung.
- **`④` `Low-Light Brightness Scale (0.3–1.0)`:** Giả lập chụp thiếu sáng (`< 1.0` làm tối đều).
- **`⑤` `Burst Seed`:** Giữ cố định (`42`) để so sánh công bằng giữa `2`, `5` và `7` khung.
- **`⑥` `Illumination Norm (M2)`:** Bật/tắt chuẩn hóa sáng nền **sau** `burst_merged`.
- **`⑦` `Contrast Boost (CLAHE)`:** `auto` / `off` / `on`.
- **`⑧` `How Multi-Frame Burst Alignment Works`:** Hộp giải thích nguyên lý `ORB + RANSAC → Phase Correlation → Single-Frame` ngay trong app.

![Step 2: Toàn bộ thanh trượt giả lập Burst và tùy chọn hậu kỳ](images/tab2/step02-controls-all.png)

---

### Step 3 — So sánh 3 cột (`Frame #1` | `Merged Burst` | `Final`) & Xuất ảnh (`①` → `⑦`)
- **`①`–`③` Thông báo, 4 KPI & `Applied Filters`:** `burst_orb_homography → wiener → illumination_normalize → sharpen_unsharp_mask` (nhờ `σ` giảm còn **`5.76`**, pipeline tự chọn `wiener` nhẹ thay vì `nlm` nặng).
- **`④` Cột 1 — `Frame #1 (Input)`:** Ảnh chụp đơn tối (`0.65`) và nhiễu hạt nặng (`σ = 20.0`).
- **`⑤` Cột 2 — `Merged Burst`:** Sau căn chỉnh & lấy trung bình 5 khung — hạt nhiễu gần như biến mất.
- **`⑥` Cột 3 — `Final Pipeline Output`:** Sau `Wiener`, `M2 Illumination` và `Unsharp Mask` — nền giấy sáng trắng đều, chữ sắc rõ.
- **`⑦` `Download PNG` / `JPG` / `PDF`:** Tải ngay ảnh `Final Pipeline Output` về máy.

![Step 3: So sánh 3 cột Frame #1, Merged Burst, Final và xuất ảnh](images/tab2/step03-3col-and-export.png)

---

### Step 4 — Kịch bản nặng: Rung tay `5.5 px` & tối `50%` (`7 Frames`, `①` → `④`)
- **`①` Preset `Heavy Shake + Low Light (7 Frames)`:** Tự đặt `N = 7`, `σ = 28.0`, `Max Shift = 5.5 px`, `Brightness = 0.50`, `Seed = 42`.
- **`②` & `③` Kết quả căn chỉnh:** `burst_orb_homography` đăng ký thành công cả **7 khung**; nhiễu hạt giảm hơn **4×** (`σ: 28.0 → 6.39`) chỉ trong **`378.0 ms`**.
- **`④` So sánh 3 cột:** Từ ảnh cực tối/nhòe hạt đến đầu ra sáng trắng sắc nét.

![Step 4: Kịch bản nặng 7 Frames rung tay 5.5 px và tối 50%](images/tab2/step04-heavy-shake-7frames.png)

---

### Step 5 — Xử lý an toàn khi thiếu khung (`Fallback < 3 Frames`, `①` → `⑤`)
- **`①` Preset `Fallback Demo (<3 Frames)`:** Đặt `N = 2` (dưới ngưỡng tối thiểu 3 khung).
- **`②` & `③` Cảnh báo vàng + banner xanh dương:** Thông báo thân thiện `Only 2 frame(s) provided (< 3). Falling back to single-frame denoising mode.` và `Single-Frame Fallback Active` — không crash.
- **`④` KPI `burst_fallback_single_frame`:** **`Residual Sigma = 20.01`** (cao gấp ~**3,5×** so với bản 5 khung `5.76`!), buộc pipeline tự chuyển sang **`nlm`** nặng hơn (`408.8 ms`).
- **`⑤` Cột giữa:** Ghi rõ `burst_merged skipped because < 3 frames`, cột phải vẫn xuất đầy đủ ảnh đầu ra.

![Step 5: Xử lý an toàn Fallback khi có ít hơn 3 khung hình](images/tab2/step05-fallback-under3.png)

---

### Step 6 — Kính lúp 4x so sánh pixel (`Frame #1` vs `Final Burst`, `①` → `⑤`)
- **`①`–`③` `Bottom Text` + `Patch Size = 128` + `Zoom = 4x` (`64px view`):** Cắt & phóng đại pixel thật bằng `INTER_NEAREST`.
- **`④` `ROI Locator (77:141, 152:216)`:** Khung xanh đánh dấu đúng vùng đang phóng to.
- **`⑤` `Before vs After (4x)`:** Bên trái tối và nhiễu nặng `σ = 20`; bên phải nền trắng mịn và cạnh ký tự sắc nét.

![Step 6: Kính lúp 4x so sánh pixel Frame #1 vs Final Burst](images/tab2/step06-loupe-4x.png)

---

### Step 7 — Đánh giá OCR (`Frame #1` vs `Final`) & Xuất văn bản (`①` → `⑥`)
- **`①` `OCR Model Profile`:** Chọn `ch_v4` (EN/ZH) hoặc `vi_v6` (tiếng Việt có dấu).
- **`②` & `③` Kết quả định lượng thật trên `Hand-Held Dark Receipt (5 Frames)`:**
  - `Frame #1 Conf`: **`0.986`** | `Final Conf`: **`0.985` (`-0.001`)**
  - **`CER`: `0.011 → 0.005` (`-0.005` — giảm ĐÚNG MỘT NỬA lỗi ký tự!)**
  - **`WER`: `0.065 → 0.032` (`-0.032` — giảm ĐÚNG MỘT NỬA lỗi từ!)**
- **`④` `Token Diff (Before → After)`:** Đánh dấu trực tiếp lỗi đã sửa (`Customer. → Customer:`).
- **`⑤` & `⑥` `Quick Copy OCR Result` + `Download TXT / Markdown / Word (.docx)`:** Kết hợp cùng 3 nút `PNG/JPG/PDF` ở Step 3 tạo đủ **6 định dạng xuất**.

![Step 7: Đánh giá OCR Frame #1 vs Final và xuất văn bản](images/tab2/step07-ocr-diff-and-export.png)

---

## 3. Năm Use Cases chi tiết (`UC-1` → `UC-5`)

| Use Case | Cấu hình / Kịch bản | Số liệu thực nghiệm đã kiểm chứng |
|---|---|---|
| **UC-1: Chụp cầm tay thiếu sáng (5 khung)** | `Hand-Held Dark Receipt (5 Frames)` (`σ=20`, `shift=3.0px`, `brightness=0.65`) | `burst_orb_homography`, `σ: 20.0 → 5.76`, `400.4 ms`, `wiener`, `CER: 0.011 → 0.005`, `WER: 0.065 → 0.032` |
| **UC-2: Rung tay mạnh & tối 50% (7 khung)** | `Heavy Shake + Low Light (7 Frames)` (`σ=28`, `shift=5.5px`, `brightness=0.50`) | `burst_orb_homography`, `σ: 28.0 → 6.39` (giảm **> 4×**), `378.0 ms`, `wiener` |
| **UC-3: Thiếu khung (`< 3` khung)** | `Fallback Demo (<3 Frames)` (`N=2`, `σ=20`) | `burst_fallback_single_frame`, `σ = 20.01`, tự đổi sang `nlm`, `408.8 ms`, không crash |
| **UC-4: Upload 3–7 ảnh thật (`Upload Frames`)** | Tải nhiều ảnh cùng kích thước | Tự cắt tối đa **7** khung đầu kèm cảnh báo nếu upload `> 7`; lệch shape hoặc ảnh `< 2×2 px` báo lỗi thân thiện |
| **UC-5: Kiểm tra vi mô & xuất tài liệu** | Loupe `4x` (`128px`) + OCR Diff + Export | `ROI Locator (77:141, 152:216)`, `Quick Copy` + xuất đủ `PNG/JPG/PDF/TXT/MD/DOCX` |

---

## 4. Danh mục đầy đủ nút bấm & điều khiển → Kết quả thực tế

| Nhóm | Điều khiển | Phạm vi / Tùy chọn | Tác động thực tế |
|---|---|---|---|
| **Preset & Nguồn** | `Burst Demo Preset` | 3 preset + `Custom` | Nạp nhanh 5 Frames / 7 Frames / Fallback `<3`. |
| | `Reset to Preset` | Button | Đưa toàn bộ slider về đúng giá trị preset. |
| | `Burst Source` | `Synthetic` / `Upload Frames (3–7)` | Chọn giả lập rung tay hoặc tải ảnh thật. |
| | `Optional Base Image Override` | File uploader | Đè ảnh sạch riêng làm nền sinh Burst. |
| | `Sample Base Image` | Selectbox | Chọn ảnh mẫu EN/VI (tự nạp `Ground-Truth Text`). |
| **Giả lập Burst** | `Number of Frames (N)` | `1–7` | `3–7` gộp đa khung; `< 3` fallback đơn khung. |
| | `Sensor Noise Strength (σ)` | `0–50` | Nhiễu hạt Gaussian độc lập từng khung. |
| | `Hand-Shake Max Shift (px)` | `0.0–8.0 px` | Biên độ rung tay giữa các khung liên tiếp. |
| | `Low-Light Brightness Scale` | `0.30–1.00` | Mức độ thiếu sáng (`0.50` = tối một nửa). |
| | `Burst Seed` | Số nguyên | Giữ cố định để tái lập chính xác cùng chuỗi rung/nhiễu. |
| **Hậu kỳ & Giải thích** | `Illumination Norm (M2)` | Toggle ON/OFF | Chuẩn hóa sáng nền **sau** `burst_merged`. |
| | `Contrast Boost (CLAHE)` | `auto` / `off` / `on` | Tăng tương phản cục bộ cho mực in mờ. |
| | `How Multi-Frame Burst Alignment Works` | Expander | Tóm tắt nguyên lý `ORB → Phase Correlation → Single-Frame`. |
| **Phân tích & Xuất** | `Download PNG/JPG/PDF` | 3 nút | Xuất ảnh `Final Pipeline Output`. |
| | `Loupe` (`Bottom Text`, `Patch`, `Zoom`) | `32–256 px`, `2x`/`4x` | Phóng pixel `INTER_NEAREST` giữa `Frame #1` và `Final`. |
| | `OCR Model Profile` & Export | `ch_v4`/`vi_v6`, `TXT`/`MD`/`DOCX` | So sánh `Frame #1` vs `Final`, `Quick Copy` & tải file. |

---

## 5. Kịch bản thuyết trình trực tiếp (Bấm giờ)

### Bản nhanh 3 phút
| Mốc thời gian | Thao tác bấm | Lời thoại gợi ý |
|---|---|---|
| **0:00 – 0:40** | Mở Tab 2 mặc định (`5 Frames`) *(Step 1 & 3)* | *"Với 5 khung chụp tối rung tay `σ=20`, thuật toán `ORB + Homography` căn chỉnh và gộp trung bình kéo `σ` xuống còn `5.76` rồi mới chạy `wiener` + `M2` sáng đều."* |
| **0:40 – 1:20** | Đổi preset **`Heavy Shake + Low Light (7 Frames)`** *(Step 4)* | *"Khi tăng lên 7 khung rung mạnh `5.5 px` và tối 50% (`σ=28`), hệ thống vẫn căn chỉnh khớp hoàn toàn và giảm nhiễu hơn 4 lần xuống `6.39` trong `378 ms`."* |
| **1:20 – 2:00** | Đổi preset **`Fallback Demo (<3 Frames)`** *(Step 5)* | *"Nếu người dùng chỉ có 2 khung, hệ thống cảnh báo thân thiện và tự fallback về đơn khung (`σ=20.01`, đổi sang `nlm`) thay vì crash."* |
| **2:00 – 3:00** | Quay lại `5 Frames` → Loupe `4x` *(Step 6)* → OCR Diff *(Step 7)* | *"Nhìn cận cảnh pixel `4x` thấy nền giấy mịn hẳn, và OCR giảm đúng một nửa lỗi: `CER 0.011 → 0.005`, `WER 0.065 → 0.032`."* |

---

## 6. Q&A phản biện thường gặp

1. **Hỏi:** *Tại sao cần tối thiểu `3` khung hình mới bật gộp Burst?*
   - **Đáp:** Để đảm bảo tính ổn định thống kê và loại nhiễu tốt hơn so với 2 khung (với 2 khung, bất kỳ sai số căn chỉnh nhỏ nào cũng dễ gây bóng mờ kép). Dưới 3 khung, hệ thống tự fallback an toàn sang `burst_fallback_single_frame`.
2. **Hỏi:** *Nếu ảnh chụp bị nhòe nặng, `ORB` không đủ keypoint thì sao?*
   - **Đáp:** Thuật toán tự động fallback sang **`burst_phase_correlation`** (tương quan pha miền tần số sub-pixel) để vẫn đăng ký được độ lệch tịnh tiến giữa các khung.
3. **Hỏi:** *Tại sao `M2 Illumination Norm` chạy **sau** `burst_merged` chứ không chạy trên từng khung trước?*
   - **Đáp:** Phép chia bản đồ ánh sáng ở vùng tối sẽ khuếch đại nhiễu Gaussian. Chạy `burst_merged` trước để hạ `σ` từ `20.0 → 5.76` (hoặc `28.0 → 6.39`) giúp `M2` làm sáng đều nền giấy mà không kéo nhiễu lên, đồng thời nhanh hơn `N` lần vì chỉ chạy `M2` 1 lần duy nhất.
4. **Hỏi:** *Upload quá 7 ảnh hoặc ảnh khác kích thước thì ứng dụng xử lý thế nào?*
   - **Đáp:** Quá 7 ảnh sẽ tự cắt lấy 7 khung đầu kèm cảnh báo vàng; ảnh khác kích thước (`frame.shape != ref_shape`) hoặc `< 2×2 px` sẽ hiển thị thông báo lỗi thân thiện trên UI, không văng traceback.
