# Tab 1 — `Document Studio & X-Ray`: Hướng dẫn trực quan Step-by-Step, Kịch bản Demo & Use Cases

Tài liệu hướng dẫn trình diễn **Tab 1 (`Document Studio & X-Ray`)** của ứng dụng **Document Denoising & X-Ray Studio** (`app/tabs/studio_xray.py`).

- **Live Demo:** https://ocr-filter-studio.streamlit.app/
- **Chạy cục bộ:** `uv run streamlit run app/main.py` *(Tab 1 là trang mặc định khi mở app)*
- **Bản Word đầy đủ ảnh (để in / nộp báo cáo):** [`tab1-document-studio-xray.docx`](tab1-document-studio-xray.docx)
- **Tài liệu liên quan:** [`docs/demo-guides/README.md`](README.md) · [`docs/spec.md`](../spec.md) · [`docs/demo-spec.md`](../demo-spec.md)

---

## 1. Mục tiêu & Đối tượng sử dụng của Tab 1

Tab 1 là phòng thí nghiệm tương tác cho **1 ảnh tài liệu (hoặc ảnh thường)**, phục vụ 4 mục tiêu cốt lõi:

1. **Chứng minh tính thích nghi (Adaptive):** Tự phát hiện loại nhiễu (`clean`, `salt_pepper`, `gaussian`, `mixed`) và tự chọn đúng chuỗi bộ lọc — **tự bỏ qua hoàn toàn** khi ảnh sạch để không làm mờ nét chữ.
2. **Minh bạch hóa thuật toán (X-Ray):** Cho xem từng ảnh trung gian (`intermediates`), mặt nạ xung `sp_mask`, lý do chạy/bỏ qua của từng tầng xử lý (`Stage-by-Stage Reasoning`), và telemetry JSON.
3. **Kiểm tra vi mô (Pixel-Accurate Loupe):** Soi sát từng nét chữ và hạt nhiễu với kính lúp `2x`/`4x`, vùng cắt `32–256 px`, và 4 nút nhảy nhanh theo mật độ chữ thực tế.
4. **Đo lường tác động thật lên OCR:** So sánh trực tiếp OCR **Trước vs Sau** phục hồi (`Input Conf`, `Final Conf`, `CER`, `WER`, inline Token Diff) trên cả mô hình mặc định **`ch_v4`** (`PP-OCRv4 ch`) và mô hình tiếng Việt có dấu **`vi_v6`** (`PP-OCRv6 vi`), kèm Quick Copy và xuất **6 định dạng**.

**Phù hợp với:**
- Sinh viên / nhóm đồ án khi **bảo vệ trực tiếp trước giảng viên** (chứng minh từng thuật toán DIP hoạt động thật).
- Kỹ sư thị giác máy tính cần **debug/ablation** nhanh từng tầng (`adaptive_median`, `gaussian`, `illumination`, `clahe`, `sharpening`, `perspective`, `deskew`).
- Người dùng cuối muốn **làm sạch nhanh 1 ảnh hóa đơn/tài liệu** rồi sao chép hoặc tải văn bản OCR (`TXT`, `MD`, `DOCX`).

---

## 2. Hướng dẫn cầm tay chỉ việc từng bước (10 ảnh infographic chú thích tiếng Việt chi tiết)

Mỗi ảnh bên dưới đều tích hợp sẵn **thanh tiêu đề**, **khung/oval/mũi tên đỏ đánh số**, và **bảng chú thích 2 cột tiếng Việt ngay dưới ảnh** giải thích rõ **(a) Tên thành phần**, **(b) Chức năng là gì**, và **(c) Khi thay đổi / bấm thì kết quả ra sao**.

### Step 1 — Mở Tab 1, chọn Preset & Nguồn ảnh (`①` → `⑦`)
- **`①` Top Nav `Document Studio & X-Ray`:** Chuyển nhanh giữa 4 tab mà không mất ảnh/trạng thái.
- **`②` `Pipeline YAML Config` (Sidebar):** Đổi file cấu hình tham số lõi (`configs/default.yaml`).
- **`③` `Quick Start Guide (3 Steps)`:** Hướng dẫn ngắn, mặc định thu gọn để vùng ảnh nằm sát đầu màn hình.
- **`④` `Instructor Demo Preset`:** 4 kịch bản mẫu 1-click; chỉnh tay slider bất kỳ sẽ tự chuyển sang `Custom`.
- **`⑤` `Reset to Preset`:** Khôi phục ngay toàn bộ tham số về đúng giá trị ban đầu của preset.
- **`⑥` `Input Source`:** Chọn `Sample Image` (ảnh EN/VI có sẵn) hoặc `Upload Image` (tải file riêng).
- **`⑦` Hero Status Banner:** Tóm tắt tức thời loại nhiễu, `σ`, số bộ lọc, thứ tự chạy và độ trễ (`ms`).

![Step 1: Tổng quan Tab 1, chọn Preset và Nguồn ảnh](images/tab1/step01-overview-presets.png)

---

### Step 2 — Chứng minh tự bảo vệ ảnh sạch (`Clean Document — Auto-Skip`, `①` → `⑤`)
- **`①` `Detected Noises = clean`** | **`②` `Estimated Sigma = 0.00`** | **`③` `Filters Run = 0` (`Latency = 178.7 ms`):** Khẳng định pipeline không lọc mù, không làm mờ chữ hay tốn CPU vô ích.
- **`④` `Stage-by-Stage Reasoning`:** Cả 5 thẻ đều hiện **`Skipped`** kèm lý do rõ ràng.
- **`⑤` `1. Input` vs `Final Output`:** Giống hệt nguyên bản 100%.

![Step 2: Chứng minh tự bảo vệ ảnh sạch (Auto-Skip)](images/tab1/step02-clean-autoskip.png)

---

### Step 3A — Giải thích toàn bộ bảng điều khiển bên trái (Nhiễu & Pipeline, `①` → `⑨`)
- **`①` `Sample Document / Image`:** Chọn từng ảnh mẫu EN/VI (tự nạp `Ground-Truth Text`).
- **`②` `Salt & Pepper Impulse Ratio` (`0.00–0.30`):** Bơm đốm nhiễu xung trắng/đen; ảnh thật đã nhiễu sẵn thì để `0.00`.
- **`③` `Sensor Noise Strength σ` (`0–50`):** Bơm nhiễu hạt mịn Gaussian (thang `0–255`).
- **`④` `Uneven Lighting / Shadow` & `Noise Seed`:** Chọn `off`/`diagonal`/`radial` (`off` sẽ bỏ qua `M2`); giữ `Seed=42` để so sánh công bằng.
- **`⑤` `Auto-Restore v0.2.0`:** Công tắc tổng; tắt sẽ chạy `0` bộ lọc để đo baseline thô ngay trên ảnh nhiễu.
- **`⑥` `Gaussian Strategy` & `Contrast Boost (CLAHE)`:** Tự định tuyến hoặc ép cứng `wiener`/`bilateral`/`nlm` và `CLAHE` (`auto`/`off`/`on`).
- **`⑦` `Overlay Salt & Pepper Mask on Input`:** Phủ màu lên đúng **`21,735 px`** nhiễu xung bị `M1` gắn cờ.
- **`⑧` `Perspective Crop` & `Deskew (±15°)`:** 2 công tắc hiệu chỉnh hình học cổ điển opt-in (mặc định tắt, có fallback an toàn trên ảnh phẳng).
- **`⑨` `Advanced 7-Step Overrides` & `Ground-Truth Text`:** Ép `Auto`/`Force On`/`Off` từng bước (ablation) và nhập văn bản chuẩn tính `CER`/`WER`.

![Step 3A: Giải thích toàn bộ bảng điều khiển bên trái (nhiễu & pipeline)](images/tab1/step03a-controls-degradation-pipeline.png)

---

### Step 3B — Chế độ kéo trượt `Split Comparison`, lớp phủ `S&P Mask` & Xuất ảnh (`①` → `⑤`)
- **`①` `Split Comparison`:** Chuyển từ `Side-by-Side` sang 1 khung kéo trượt chồng lớp.
- **`②` `Overlay Salt & Pepper Mask on Input`:** Bật để hiện nhãn **`Before (Input — S&P mask: 21735 px)`**.
- **`③` Khung so sánh `Before vs After`:** Nửa trái chứa đốm nhiễu & bóng đèn bàn; nửa phải đã sáng đều và sạch hạt.
- **`④` Tay cầm tròn xanh `↔`:** Kéo trực tiếp bằng chuột (hoặc phím `←`/`→`, `Home`/`End`) để rà soát từng dòng chữ.
- **`⑤` `Download PNG` / `JPG` / `PDF`:** Xuất ngay ảnh đã phục hồi về máy.

![Step 3B: Chế độ Split Comparison, lớp phủ S&P Mask và xuất ảnh](images/tab1/step03b-split-spmask-export.png)

---

### Step 3C — Mở bung `Advanced Per-Step Overrides (Ablation)` & ép từng tầng lọc (`①` → `⑦`)
- **`①` Expander `Advanced Per-Step Overrides (Ablation)`:** Mở bung toàn bộ 7 tầng lọc; mỗi tầng có 3 chế độ **`Auto`** (tự quyết), **`Force On`** (ép luôn chạy), **`Off`** (ép bỏ qua).
- **`②` `0a. Perspective Correction` & `0b. Document Deskew`:** Hiệu chỉnh hình học cổ điển opt-in (nắn phối cảnh 4 góc & xoay thẳng trang nghiêng ±15°, có fallback an toàn trên ảnh phẳng).
- **`③` `1. Adaptive Median (M1)` & `2. Gaussian Denoiser`:** Tầng xóa xung S&P (bảo vệ nét chữ) và tầng khử nhiễu hạt mịn (Wiener / Bilateral / NLM).
- **`④` `3. Illumination Norm (M2)`:** Chuẩn hóa ánh sáng nền và khử bóng đèn bàn.
- **`⑤` `4. CLAHE Contrast (M3)` = `Force On`:** Ghi đè tự động để ép chèn bước `clahe` (`reason=manual_on`) ngay trước `sharpen_unsharp_mask`.
- **`⑥` `5. Unsharp Sharpening`:** Làm sắc cạnh ký tự sau khi khử nhiễu.
- **`⑦` Hero Status Banner cập nhật tức thì:** Số bộ lọc tăng từ **`4 → 5`** (`adaptive_median → bilateral → illumination_normalize → clahe → sharpen_unsharp_mask`, `Latency: 390.2 ms`).

![Step 3C: Mở bung 7-step Overrides (Ablation) và ép CLAHE Force On](images/tab1/step03c-ablation-overrides-open.png)

---

### Step 4 — Soi pixel cận cảnh bằng Kính lúp thông minh (`Loupe 4x`, `128px`)
- **Mục tiêu:** Phóng sát vào vùng nét chữ nhỏ bằng nội suy `INTER_NEAREST` để chứng minh nền giấy sạch hạt nhưng cạnh chữ vẫn sắc nét.
- **Thao tác theo số trên ảnh:**
  - **`①`** Cuộn xuống **`Pixel-Accurate Magnifier Loupe`**, bấm nút **`Bottom Text`** (hệ thống tự nhảy tới `ROI Center X = 13%`, `Y = 32%` theo mật độ nét chữ thực tế). *(Các nút khác: `Auto Text Focus`, `Top Text`, `Paper Background`.)*
  - **`②`** Chọn **`Patch Size (px)` = `128`**.
  - **`③`** Chọn **`Zoom` = `4x`** (thu hẹp vùng cắt còn một nửa theo công thức `effective_crop_px = max(16, round(patch_px * 2 / zoom_scale))`).
  - **`④`** Quan sát khung xanh trên **`ROI Locator (77:141, 147:211)`** — khung tự thu nhỏ đúng theo vùng đang soi.
  - **`⑤`** Đối chiếu **`Before (4x, 128px patch) · 64px view`** vs **`After (4x, 128px patch) · 64px view`**.

![Step 4: Kính lúp thông minh 4x (Patch 128px, vùng 64px view)](images/tab1/step04-loupe-4x.png)

- **Kết quả quan sát được:** Các hạt nhiễu muối tiêu và nhiễu hạt Gaussian dày đặc ở ảnh trái đã biến mất hoàn toàn ở ảnh phải; nền giấy mịn và cạnh ký tự vẫn giữ độ tương phản cao.

---

### Step 5 — Giải thích `Pipeline X-Ray & Telemetry` (Từng tầng lọc)
- **Mục tiêu:** Minh bạch hóa lý do chạy/bỏ qua và đầu ra ảnh trung gian của từng tầng thuật toán.
- **Thao tác & Đọc kết quả theo số trên ảnh:**
  - **`①`** Xem 4 thẻ KPI: **`Detected Noises: salt_pepper, gaussian, mixed`**, **`Estimated Sigma: 9.64`**, **`Latency: 467.8 ms`**, **`Filters Run: 4`** (`adaptive_median → bilateral → illumination_normalize → sharpen_unsharp_mask`).
  - **`②`** Ảnh **`1. Input (S&P mask: 21735 px)`** — đầu vào gốc kèm lớp phủ mặt nạ S&P.
  - **`③`** Ảnh **`3. Adaptive Median (M1)`** và **`4. Gaussian Denoised`** — thấy rõ bước `M1` xóa sạch đốm trắng/đen trước khi `bilateral` làm mịn nhiễu hạt.
  - **`④`** Hàng dưới hiển thị **`5. Illumination Norm (M2)`**, **`7. Sharpened`**, và **`Final Output`** (nền giấy đã đều sáng và sắc nét).

![Step 5: Pipeline X-Ray, Stage-by-Stage Reasoning và ảnh trung gian](images/tab1/step05-xray-telemetry.png)

- **Mẹo khi phản biện:** Cuộn xuống thêm 1 chút để mở **`> Pipeline Telemetry (JSON)`** nếu giảng viên muốn xem thông số kỹ thuật thô.

---

### Step 6 — So sánh OCR tiếng Anh (`ch_v4`), `Quick Copy` & Xuất file (`TXT`/`MD`/`DOCX`)
- **Mục tiêu:** Chứng minh định lượng rằng khử nhiễu giúp mô hình OCR đọc chính xác hơn, sau đó sao chép hoặc tải văn bản kết quả.
- **Thao tác & Đọc kết quả theo số trên ảnh:**
  - **`①`** Ở mục **`OCR Comparison & Token Diff (Input vs Final)`**, kiểm tra **`OCR Model Profile`** đang là **`Default (PP-OCRv4 ch — EN/ZH)`**.
  - **`②`** Đọc 4 chỉ số KPI:
    - `Input Conf`: **`0.960`** → `Final Conf`: **`0.985` (`+0.025`)**
    - `CER`: **`0.016` (`-0.016`, giảm từ `0.032` → `0.016`)**
    - `WER`: **`0.065` (`-0.097`, giảm từ `0.161` → `0.065`)**
  - **`③`** Xem khối **`Token Diff (Before → After)`**: tô màu và gắn ký hiệu `− / + / →` chuẩn dễ đọc giữa văn bản trước và sau lọc.
  - **`④`** Rê chuột vào ô **`Quick Copy OCR Result`** rồi bấm biểu tượng copy để dán nhanh văn bản.
  - **`⑤`** Bấm **`Download TXT`**, **`Download Markdown`**, hoặc **`Download Word (.docx)`** để xuất tài liệu.

![Step 6: So sánh OCR tiếng Anh (ch_v4), Token Diff, Quick Copy và Export](images/tab1/step06-ocr-diff-en-export.png)

---

### Step 7 — Đổi sang OCR tiếng Việt có dấu (`vi_v6`) trên `doc_vi_invoice_01.png`
- **Mục tiêu:** Chứng minh lý do cần chọn hồ sơ **`PP-OCRv6 vi`** cho tài liệu tiếng Việt thay vì mô hình mặc định `ch_v4`.
- **Thao tác:** Cuộn lên trên → đặt **`Instructor Demo Preset` = `Clean Document (Auto-Skip)`** → đổi **`Sample Document / Image` = `doc_vi_invoice_01.png`** → cuộn xuống **`OCR Comparison & Token Diff`**.
- **Thao tác & Đọc kết quả theo số trên ảnh:**
  - **`①`** Đổi **`OCR Model Profile`** sang **`Vietnamese Diacritics (PP-OCRv6 vi)`**.
  - **`②`** **`CER`** đạt **`0.082`** *(so với `0.212` khi đọc cùng ảnh này bằng `ch_v4` — giảm gần **2,6×** lỗi ký tự!)*, `Conf = 0.938`, `WER = 0.656`.
  - **`③`** Văn bản nhận diện giữ đầy đủ dấu thanh & dấu phụ tiếng Việt: **`HÓA ĐƠNBÁNLẺ CỘNGHÒAXÃ HỘI CHỦNGHĨA VIỆTNAM Cửa hàng: Thiết bịQuang học MinhKhang Sản phẩm:Bộ lọc ánh sáng số lượng2 Tổngtiền:125.000đ`**.
  - **`④`** Dùng **`Quick Copy OCR Result`** hoặc 3 nút tải **`TXT` / `Markdown` / `Word (.docx)`** bên dưới để lưu kết quả.

![Step 7: OCR tiếng Việt có dấu bằng PP-OCRv6 vi (CER 0.082)](images/tab1/step07-ocr-vi-v6.png)

---

### Step 7B — Đối chứng trực tiếp `ch_v4` (mất dấu) vs `vi_v6` (đủ dấu) trên cùng hóa đơn tiếng Việt (`①` → `④`)
- **`①` & `②` Trên (`ch_v4` mặc định):** Dù **`Conf = 0.962`** nhưng mất sạch dấu tiếng Việt (`CER = 0.212`, `WER = 0.812`) → đọc thành `'HOA DON BAN LE CONG HOA XA HOI CHU NGHIA VIET NAM Cura hang:Thiet bi Quang hoc Minh Khang...'`.
- **`③` & `④` Dưới (`vi_v6` tiếng Việt):** Đổi sang **`PP-OCRv6 vi`** giúp **`CER` giảm gần 2,6× (`0.212 → 0.082`)**, **`WER` giảm (`0.812 → 0.656`)** và đọc đầy đủ dấu thanh tiếng Việt (`'HÓA ĐƠNBÁNLẺ CỘNGHÒAXÃ HỘI CHỦNGHĨA VIỆTNAM Cửa hàng: Thiết bịQuang học MinhKhang...'`).

![Step 7B: Đối chứng trực tiếp ch_v4 mất dấu vs vi_v6 đủ dấu trên doc_vi_invoice_01.png](images/tab1/step07b-vi-chv4-vs-viv6.png)

---

## 3. Sáu Use Cases chi tiết (UC-1 → UC-6)

### UC-1: Chứng minh tự bảo vệ ảnh sạch (`Auto-Skip`)
- **Preset:** **`Clean Document (Auto-Skip)`** (xem **Step 2**).
- **Số liệu thực nghiệm:** `Detected Noises: clean`, `σ = 0.00`, `Filters Run: 0` (`none`), `Latency = 166.4–178.7 ms`, `Conf: 0.971 → 0.971` trên hóa đơn EN (`CER = 0.053`, `WER = 0.613`).
- **Thông điệp chốt:** Cơ chế `stroke_guard` tránh nhận nhầm nét chữ mảnh là nhiễu Salt & Pepper, nên ảnh sạch giữ nguyên 100%.

### UC-2: Phục hồi nhiễu hỗn hợp + bóng đèn bàn (`Mixed Noise + Shadow`)
- **Preset:** **`Demo: Mixed Noise + Shadow`** (xem **Step 3** & **Step 5**).
- **Số liệu thực nghiệm:** `salt_pepper, gaussian, mixed`, `σ = 9.64`, `4` filters (`adaptive_median → bilateral → illumination_normalize → sharpen_unsharp_mask`), `S&P mask: 21,735 px`, `Conf: 0.960 → 0.985`, `CER: 0.032 → 0.016`, `WER: 0.161 → 0.065`.
- **2 preset đối chứng bổ sung:**
  - **`Demo: Heavy S&P + Gaussian`:** `σ = 7.41`, `377.7 ms`, `3` filters (`adaptive_median → wiener → sharpen_unsharp_mask`), `Input Conf 0.918 → Final Conf 0.982`, `CER = 0.019`, `WER = 0.091`.
  - **`Demo: Low-Light Receipt`:** `σ = 5.93`, `492.4 ms`, `4` filters (`adaptive_median → wiener → illumination_normalize → sharpen_unsharp_mask`), `Input Conf 0.969 → Final Conf 0.985`, `CER = 0.006`, `WER = 0.077`.

### UC-3: Thí nghiệm Ablation thủ công & 7-step Overrides
- Tắt **`Auto-Restore v0.2.0`** → `Filters Run: 0` (`none`), `σ = 18.53`, `141.6 ms`, `Conf = 0.960`, `CER = 0.032`, `WER = 0.161`.
- Đổi **`Uneven Lighting / Shadow`** sang **`off`** → bỏ qua `illumination_normalize` (`adaptive_median → wiener → sharpen_unsharp_mask`). Bật **`diagonal`** hoặc **`radial`** → kích hoạt lại `illumination_normalize`.
- Đổi **`Gaussian Denoiser Strategy`**: `auto` (`bilateral`), `wiener`, `bilateral`, `nlm`.
- Đổi **`Contrast Boost (CLAHE)`**: `auto` (`triggered=False, reason=None`), `off`, hoặc `on` (`triggered=True, reason=manual_on`).
- Mở **`Advanced Per-Step Overrides (Ablation)`** để ép `Auto` / `Force On` / `Off` độc lập 7 bước (`0a. Perspective`, `0b. Deskew`, `1. Adaptive Median`, `2. Gaussian`, `3. Illumination`, `4. CLAHE`, `5. Sharpening`).
- Chỉnh bất kỳ slider nào (ví dụ `sp_ratio = 0.12`) → Preset tự chuyển **`Custom`**; bấm **`Reset to Preset`** để khôi phục.

### UC-4: Nắn phối cảnh & Xoay thẳng trang nghiêng (Opt-in + Safe Fallback)
- Mặc định `enabled: false` trong `configs/default.yaml` để giữ tương thích ngược tuyệt đối với `v0.1.0`/`v0.2.0`.
- Trên ảnh phẳng thẳng hàng không có khung 4 góc rõ ràng, thuật toán **fallback an toàn**, giữ nguyên ảnh gốc.
- `Perspective Crop` chạy ở bước `0a`; `Deskew (±15°)` chạy **sau** `adaptive_median` (bước `0b`) để nội suy `INTER_CUBIC` không làm nhòe xung S&P.

### UC-5: Soi pixel cận cảnh bằng Kính lúp thông minh (`2x`/`4x`, `32–256 px`)
- Tọa độ nhảy nhanh đã kiểm chứng trên `doc_en_invoice_01.png`:
  - **`Auto Text Focus`** → `(24%, 13%)` | **`Top Text`** → `(24%, 13%)`
  - **`Bottom Text`** → `(31%, 33%)` *(hoặc `(13%, 32%)` với `Patch Size = 128`, `Zoom = 4x` như ảnh Step 4)*
  - **`Paper Background`** → `(76%, 6%)` (`blank_notice=True`)
- Kiểm chứng Zoom thật với `Patch Size = 128`: `2x` → `128px view`; `4x` → `64px view` (khung xanh `ROI Locator` thu nhỏ theo đúng vùng nhìn).

### UC-6: OCR tiếng Việt có dấu (`ch_v4` vs `vi_v6`), Quick Copy & Export 6 định dạng

| `OCR Model Profile` | Mean Conf | CER ↓ | WER ↓ | Mẫu văn bản nhận diện |
|---|---:|---:|---:|---|
| **`Default (PP-OCRv4 ch — EN/ZH)`** (`ch_v4`) | `0.962` | `0.212` | `0.812` | `'HOA DON BAN LE CONG HOA XA HOI CHU NGHIA VIET NAM Cura hang:Thiet bi Quang hoc Minh Khang...'` |
| **`Vietnamese Diacritics (PP-OCRv6 vi)`** (`vi_v6`) | `0.938` | **`0.082`** | **`0.656`** | `'HÓA ĐƠNBÁNLẺ CỘNGHÒAXÃ HỘI CHỦNGHĨA VIỆTNAM Cửa hàng: Thiết bịQuang học MinhKhang...'` |

- **6 định dạng xuất trên Tab 1:** Ảnh (`PNG`, `JPG`, `PDF`) và OCR (`TXT`, `Markdown`, `Word .docx`) + ô `Quick Copy OCR Result`.

---

## 4. Danh mục đầy đủ nút bấm & điều khiển → Kết quả thực tế

### 4.1. Header & Sidebar (dùng chung)
| Điều khiển | Loại | Kết quả khi tương tác |
|---|---|---|
| Top Navigation Header | `st.navigation(..., position="top")` | Chuyển nhanh giữa 4 trang mà không mất trạng thái. |
| `Quick Start Guide (3 Steps)` | `st.expander(expanded=False)` | Mở/đóng 3 bước nhanh. |
| `Pipeline YAML Config` (Sidebar) | Dropdown | Chọn file cấu hình lõi (`configs/default.yaml`). |
| Chú giải `M1`/`M2`/`M3` (Sidebar) | Panel | Tóm tắt kiến trúc & lưu ý `EN vs VI OCR`. |

### 4.2. Input, Presets & Synthetic Degradation
| Điều khiển | Phạm vi | Kết quả khi tương tác |
|---|---|---|
| `Instructor Demo Preset` | 4 preset + `Custom` | Nạp nhanh kịch bản mẫu 1-click. |
| `Reset to Preset` | Button | Khôi phục slider/công tắc về đúng preset. |
| `Input Source` | `Sample Image` / `Upload Image` | Chọn ảnh mẫu EN/VI hoặc tải ảnh cá nhân (`PNG/JPG/BMP/WEBP/TIFF`). |
| `Sample Document / Image` | Selectbox | Chọn từng ảnh mẫu cụ thể (ví dụ `doc_vi_invoice_01.png`). |
| `Salt & Pepper Impulse Ratio` | `0.00–0.30` | Bơm đốm nhiễu xung trắng/đen. |
| `Sensor Noise Strength (σ)` | `0–50` | Bơm nhiễu Gaussian theo thang `0–255`. |
| `Uneven Lighting / Shadow` | `off` / `diagonal` / `radial` | Bơm bóng đổ giả lập. |
| `Noise Seed` | Số nguyên | Giữ cố định để tái lập chính xác cùng mẫu nhiễu. |

### 4.3. Adaptive Pipeline Controls, Hero, Loupe, X-Ray & OCR
| Điều khiển | Loại / Phạm vi | Kết quả khi tương tác |
|---|---|---|
| `Auto-Restore v0.2.0` | Toggle ON/OFF | Bật tự phân loại & lọc; tắt chạy `0` bộ lọc. |
| `Gaussian Denoiser Strategy` | `auto` / `wiener` / `bilateral` / `nlm` | Tự chọn theo $\hat{\sigma}$ hoặc ép cứng. |
| `Contrast Boost (CLAHE)` | `auto` / `off` / `on` | `on` ép chạy với `reason=manual_on`. |
| `Overlay Salt & Pepper Mask on Input` | Toggle ON/OFF | Phủ màu lên `sp_mask` ở Hero `Before` và X-Ray `1. Input`. |
| `Perspective Crop` & `Deskew (±15°)` | 2 Toggle (opt-in) | Nắn phối cảnh & xoay thẳng trang nghiêng (có fallback an toàn). |
| `Advanced Per-Step Overrides (Ablation)` | 7 dropdown | Ép `Auto` / `Force On` / `Off` từng bước. |
| `Ground-Truth Text` | Text area | Văn bản chuẩn tính `CER`/`WER` (lõi khử nhiễu không đọc). |
| `Side-by-Side` ↔ `Split Comparison` | Segmented control | Đổi kiểu xem; kéo `↔` trực tiếp trên ảnh. |
| `Download PNG` / `JPG` / `PDF` | 3 nút tải | Xuất ảnh phục hồi. |
| `Auto Text Focus` / `Top Text` / `Bottom Text` / `Paper Background` | 4 nút Loupe | Nhảy nhanh ROI theo mật độ nét chữ; `Paper Background` bật `blank_notice`. |
| `Patch Size (px)` & `Zoom` | `32–256 px` & `2x`/`4x` | Cắt và phóng pixel `INTER_NEAREST`. |
| `OCR Model Profile` | `ch_v4` / `vi_v6` | Đổi mô hình EN/ZH hoặc tiếng Việt có dấu. |
| `Quick Copy OCR Result` & `TXT`/`MD`/`DOCX` | Copy + 3 nút tải | Sao chép/tải văn bản OCR kết quả. |

---

## 5. Kịch bản thuyết trình trực tiếp (Bấm giờ)

### 5.1. Bản nhanh 3 phút (Bảo vệ đồ án tiêu chuẩn)

| Mốc thời gian | Thao tác bấm trên màn hình | Lời thoại gợi ý ngắn gọn |
|---|---|---|
| **0:00 – 0:20** | Chọn **`Clean Document (Auto-Skip)`** *(Step 2)* | *"Đầu tiên em chứng minh hệ thống không lọc mù. Với hóa đơn sạch, M1 nhận diện `clean`, `σ = 0.00` và tự động chạy `0` bộ lọc để bảo vệ nguyên vẹn nét chữ."* |
| **0:20 – 1:05** | Chọn **`Demo: Mixed Noise + Shadow`** → bật **`Split Comparison`** kéo `↔` → bật **`Overlay Salt & Pepper Mask on Input`** *(Step 3)* | *"Khi hóa đơn dính đồng thời S&P, Gaussian và bóng đổ chéo, pipeline bắt được `21,735 px` đốm xung mà không xóa mất nét chữ mảnh, rồi chạy tuần tự 4 tầng lọc."* |
| **1:05 – 1:35** | Cuộn xuống Loupe → **`Bottom Text`** → **`Patch Size = 128`** → **`Zoom` `2x` → `4x`** *(Step 4)* | *"Kính lúp 4x thu nhỏ vùng nhìn còn `64px view` giúp soi rõ từng pixel: nền giấy mịn hẳn và cạnh ký tự vẫn rõ."* |
| **1:35 – 2:05** | Cuộn xuống **`Pipeline X-Ray & Telemetry`** → đổi thử `Gaussian Denoiser Strategy` *(Step 5)* | *"Toàn bộ chuỗi X-Ray hiển thị đúng thứ tự `adaptive_median → bilateral → illumination_normalize → sharpen_unsharp_mask` và cho phép ép đổi bộ lọc ngay tại chỗ."* |
| **2:05 – 3:00** | Chỉ OCR Diff EN (`Conf 0.960 → 0.985`, `CER 0.032 → 0.016`) *(Step 6)* → đổi **`doc_vi_invoice_01.png`** → **`vi_v6`** *(Step 7)* | *"Trên hóa đơn tiếng Anh, CER giảm một nửa. Với hóa đơn tiếng Việt, khi chuyển từ `ch_v4` sang `vi_v6`, CER giảm từ `0.212` xuống `0.082` và đọc đầy đủ dấu thanh. Có thể Quick Copy hoặc xuất thẳng PNG/JPG/PDF/TXT/MD/DOCX."* |

### 5.2. Bản mở rộng 5 phút (Chuyên sâu phản biện kỹ thuật)

| Mốc thời gian | Thao tác bổ sung sau bản 3 phút | Điểm nhấn kỹ thuật |
|---|---|---|
| **3:00 – 3:45** | Mở **`Advanced Per-Step Overrides`**: ép `CLAHE = on` (`reason=manual_on`), tắt **`Shadow`**, thử **`Demo: Heavy S&P + Gaussian`** | Chứng minh mọi tầng độc lập, phản ánh tức thời trên X-Ray và OCR. |
| **3:45 – 4:25** | Bật **`Perspective Crop`** và **`Deskew (±15°)`** trên ảnh mẫu phẳng, giải thích thứ tự `0a → Adaptive Median → 0b` | Chứng minh tính **opt-in** tương thích ngược và **safe fallback**. |
| **4:25 – 5:00** | Bấm **`Paper Background`** (`blank_notice=True`) và mở **`Pipeline Telemetry (JSON)`** | Chứng minh chẩn đoán nền giấy phẳng và kiểm vết JSON. |

---

## 6. Q&A phản biện thường gặp từ giảng viên

1. **Hỏi:** *Project này có dùng AI / Deep Learning để khử nhiễu không?*
   - **Đáp:** **Không.** Toàn bộ lõi khử nhiễu, phân loại nhiễu, hiệu chỉnh hình học và xử lý ánh sáng trong `src/noise_filter_cv/` dùng **0 mô hình AI/DL** (100% xử lý ảnh số cổ điển — Classical DIP). Chỉ riêng phần **đo lường OCR** mới dùng **1 họ mô hình OCR** (`PaddleOCR PP-OCRv4`, tùy chọn `PP-OCRv6 vi` cho tiếng Việt), đóng gói chạy trên CPU qua `RapidOCR` (`rapidocr-onnxruntime`).

2. **Hỏi:** *Tại sao trên hóa đơn mẫu tiếng Anh, chữ `INVOICE` có lúc bị OCR đọc thành `1NV0ICE` dù đã khử nhiễu?*
   - **Đáp:** Đã kiểm chứng thực nghiệm trực tiếp trên `doc_en_invoice_01.png` (`sp=0.05, sigma=15, shadow=diagonal, seed=42`): thay đổi `sharpening.amount` qua toàn dải **`0.0, 0.4, 0.7, 0.8, 1.0, 1.2, 1.5`** thì **`PP-OCRv4 ch` đều đọc `'1NV0ICE'`** (trong khi `0.4/0.7/1.5` giúp `CER` tổng thể giảm còn `0.0107`, `WER` còn `0.0323`). Nguyên nhân đến từ việc làm mềm biên nhẹ + phân loại hình dạng ký tự của `PP-OCRv4 ch` không kèm từ điển kiểm tra chính tả, không phải lỗi riêng của một ngưỡng sharpening cố định.

3. **Hỏi:** *Bật `Perspective Crop` hoặc `Deskew (±15°)` trên ảnh đã phẳng thì có làm méo chữ không?*
   - **Đáp:** **Không.** Hai bước này mặc định `enabled: false` trong `configs/default.yaml`. Khi bật thủ công trên ảnh phẳng không có đường bao tứ giác 4 góc rõ ràng, hệ thống tự **fallback an toàn** giữ nguyên ảnh gốc. Riêng `Deskew` đặt **sau** `adaptive_median` để tránh nội suy `INTER_CUBIC` làm loang đốm xung S&P thành vệt.

4. **Hỏi:** *Khi đổi `Zoom` từ `2x` sang `4x` trên Kính lúp, ứng dụng chỉ phóng ảnh mờ hơn hay thực sự zoom vào vùng nhỏ hơn?*
   - **Đáp:** Thực sự thu hẹp vùng cắt theo công thức `effective_crop_px = max(16, round(patch_px * 2 / zoom_scale))`. Với `Patch Size = 128`: ở `2x` xem vùng `128px view`; ở `4x` cắt vùng tâm `64px view` rồi phóng to bằng `INTER_NEAREST` để nhìn rõ từng pixel, đồng thời khung xanh `ROI Locator` thu nhỏ đúng theo vùng đó.
