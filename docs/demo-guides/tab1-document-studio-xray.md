# Tab 1 — `Document Studio & X-Ray`: Kịch bản Demo & Use Cases chi tiết

Tài liệu hướng dẫn trình diễn **Tab 1 (`Document Studio & X-Ray`)** của ứng dụng **Document Denoising & X-Ray Studio** (`app/tabs/studio_xray.py`).

- **Live Demo:** https://ocr-filter-studio.streamlit.app/
- **Chạy cục bộ:** `uv run streamlit run app/main.py` *(Tab 1 là trang mặc định khi mở app)*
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

## 2. Sáu Use Cases chi tiết (UC-1 → UC-6)

### UC-1: Chứng minh tự bảo vệ ảnh sạch (`Auto-Skip`)
- **Tình huống:** Người dùng đưa vào 1 ảnh hóa đơn sạch, không muốn bộ lọc làm nhòe nét chữ hoặc tốn tài nguyên.
- **Thao tác:** Chọn `Instructor Demo Preset` → **`Clean Document (Auto-Skip)`**.
- **Kết quả thực nghiệm đã kiểm chứng:**
  - `Detected Noises`: **`clean`**
  - `Estimated Sigma`: **`0.00`**
  - `Latency`: **`166.4 ms`**
  - `Filters Run`: **`0`** (`none`)
  - `Input Conf`: **`0.971`** → `Final Conf`: **`0.971`** (`CER = 0.053`, `WER = 0.613`)
- **Thông điệp chốt:** Pipeline **không lọc mù** — có cơ chế `stroke_guard` tránh nhận nhầm nét chữ mảnh là nhiễu Salt & Pepper, nên ảnh sạch giữ nguyên 100%.

### UC-2: Phục hồi nhiễu hỗn hợp + bóng đèn bàn (`Mixed Noise + Shadow`)
- **Tình huống:** Ảnh hóa đơn chụp bằng điện thoại bị đồng thời đốm nhiễu xung S&P, nhiễu hạt Gaussian và bóng đổ chéo.
- **Thao tác:** Chọn **`Demo: Mixed Noise + Shadow`** (mặc định khi mở app), chuyển Hero View sang **`Split Comparison`** và bật **`Overlay Salt & Pepper Mask on Input`**.
- **Kết quả thực nghiệm đã kiểm chứng:**
  - `Detected Noises`: **`salt_pepper, gaussian, mixed`**
  - `Estimated Sigma`: **`9.64`**
  - `Latency`: **`395.8 ms`**
  - `Filters Run`: **`4`** theo đúng thứ tự: `adaptive_median → bilateral → illumination_normalize → sharpen_unsharp_mask`
  - `sp_mask` overlay: bắt chính xác **`21,735 px`** nhiễu xung trên ảnh `Before` và `1. Input` trong X-Ray mà không xóa mất nét chữ.
  - OCR (`ch_v4`): `Input Conf` **`0.960`** → `Final Conf` **`0.985`**, `CER` **`0.032 → 0.016`**, `WER` **`0.161 → 0.065`**.
- **2 preset đối chứng bổ sung:**
  - **`Demo: Heavy S&P + Gaussian`:** `salt_pepper, gaussian, mixed`, `σ = 7.41`, `377.7 ms`, `3` filters (`adaptive_median → wiener → sharpen_unsharp_mask`), `Input Conf 0.918 → Final Conf 0.982`, `CER = 0.019`, `WER = 0.091`.
  - **`Demo: Low-Light Receipt`:** `salt_pepper, gaussian, mixed`, `σ = 5.93`, `492.4 ms`, `4` filters (`adaptive_median → wiener → illumination_normalize → sharpen_unsharp_mask`), `Input Conf 0.969 → Final Conf 0.985`, `CER = 0.006`, `WER = 0.077`.

### UC-3: Thí nghiệm Ablation thủ công & 7-step Overrides
- **Tình huống:** Giảng viên hỏi *"Nếu tắt hết bộ lọc / tắt illumination / ép dùng NLM / ép bật CLAHE thì chuyện gì xảy ra?"*.
- **Thao tác & Kết quả thực nghiệm đã kiểm chứng:**
  - Tắt **`Auto-Restore v0.2.0`** → `Filters Run: 0` (`none`), `σ = 18.53`, `141.6 ms`, `Input/Final Conf = 0.960`, `CER = 0.032`, `WER = 0.161`.
  - Đổi **`Uneven Lighting / Shadow`** sang **`off`** → bỏ qua `illumination_normalize`, chuỗi rút gọn còn `adaptive_median → wiener → sharpen_unsharp_mask`. Bật **`diagonal`** hoặc **`radial`** → kích hoạt lại `illumination_normalize`.
  - Đổi **`Gaussian Denoiser Strategy`**:
    - `auto` → định tuyến `bilateral` (trên preset Mixed Noise + Shadow)
    - `wiener` → ép `wiener`
    - `bilateral` → ép `bilateral`
    - `nlm` → ép `nlm`
  - Đổi **`Contrast Boost (CLAHE)`**:
    - `auto` → `triggered=False`, `reason=None` (khi độ tương phản/sáng đã đạt ngưỡng)
    - `off` → `triggered=False`, `reason=None`
    - `on` → `triggered=True`, `reason=manual_on` (chèn thêm bước `clahe` trước `sharpen_unsharp_mask`)
  - Mở **`Advanced Per-Step Overrides (Ablation)`** để ép `Auto` / `Force On` / `Off` độc lập từng bước trong 7 bước (`0a. Perspective`, `0b. Deskew`, `1. Adaptive Median`, `2. Gaussian`, `3. Illumination`, `4. CLAHE`, `5. Sharpening`).
  - Kéo bất kỳ slider nào (ví dụ `sp_ratio = 0.12`) → Preset tự chuyển sang **`Custom`**; bấm **`Reset to Preset`** để khôi phục đúng preset trước đó (`sp = 0.05`).

### UC-4: Nắn phối cảnh & Xoay thẳng trang nghiêng (Opt-in + Safe Fallback)
- **Tình huống:** Ảnh hóa đơn chụp hơi nghiêng hoặc chụp lệch góc.
- **Thao tác:** Bật công tắc **`Perspective Crop`** và/hoặc **`Deskew (±15°)`** (hoặc ép qua `Advanced Per-Step Overrides`).
- **Hành vi thực nghiệm đã kiểm chứng:**
  - Cả hai bước mặc định `enabled: false` trong `configs/default.yaml` để giữ tương thích ngược tuyệt đối với `v0.1.0`/`v0.2.0`.
  - Khi chạy trên ảnh mẫu phẳng, thẳng hàng (không có đường bao tứ giác 4 góc rõ ràng), thuật toán **fallback an toàn**, giữ nguyên ảnh gốc và không phát sinh lỗi hay biến dạng.
  - Thứ tự kiến trúc: `Perspective Crop` chạy đầu vào (bước `0a`), còn `Deskew (±15°)` chạy **sau** `adaptive_median` (bước `0b`) để nội suy `INTER_CUBIC` không làm nhòe các đốm xung S&P.

### UC-5: Soi pixel cận cảnh bằng Kính lúp thông minh (`2x`/`4x`, `32–256 px`)
- **Tình huống:** Chứng minh bộ lọc làm sạch nền giấy nhưng vẫn giữ sắc cạnh của ký tự nhỏ và số tiền.
- **Thao tác & Tọa độ thực nghiệm đã kiểm chứng trên `doc_en_invoice_01.png`:**
  - **`Auto Text Focus`** → tự nhảy tới **`(24%, 13%)`**
  - **`Top Text`** → nhảy tới **`(24%, 13%)`**
  - **`Bottom Text`** → nhảy tới **`(31%, 33%)`** (dựa trên mật độ nét chữ dọc thực tế của trang)
  - **`Paper Background`** → nhảy tới **`(76%, 6%)`** và bật thông báo **`blank_notice=True`** (chủ đích soi nền giấy phẳng để kiểm tra độ mịn nền sau lọc)
- **Kiểm chứng Zoom thật (`Patch Size = 128`):**
  - `Zoom = 2x` (mặc định) → hiển thị **`(2x, 128px patch) · 128px view`**
  - `Zoom = 4x` → thu vùng cắt hiệu dụng còn một nửa để phóng gần gấp đôi: **`(4x, 128px patch) · 64px view`** (khung xanh `ROI Locator` thu nhỏ theo đúng vùng đang nhìn)
- Khi đổi `Patch Size` (`32–256 px`), hệ thống tự căn lại tâm theo `focus_mode` đang chọn.

### UC-6: OCR tiếng Việt có dấu (`ch_v4` vs `vi_v6`), Quick Copy & Export 6 định dạng
- **Tình huống:** Đọc hóa đơn tiếng Việt (`doc_vi_invoice_01.png` sạch) và xuất kết quả ra file báo cáo.
- **Thao tác:** Đổi `Sample Image` sang `doc_vi_invoice_01.png`, sau đó gạt dropdown **`OCR Model Profile`** giữa **`ch_v4`** và **`vi_v6`**.
- **Kết quả thực nghiệm đã kiểm chứng:**

| `OCR Model Profile` | Mean Conf | CER ↓ | WER ↓ | Mẫu văn bản nhận diện |
|---|---:|---:|---:|---|
| **`Default (PP-OCRv4 ch — EN/ZH)`** (`ch_v4`) | `0.962` | `0.212` | `0.812` | `'HOA DON BAN LE CONG HOA XA HOI CHU NGHIA VIET NAM Cura hang:Thiet bi Quang hoc Minh Khang...'` |
| **`Vietnamese Diacritics (PP-OCRv6 vi)`** (`vi_v6`) | `0.938` | **`0.082`** | **`0.656`** | `'HÓA ĐƠNBÁNLẺ CỘNGHÒAXÃ HỘI CHỦNGHĨA VIỆTNAM Cửa hàng: Thiết bịQuang học MinhKhang...'` |

- **Sao chép & Xuất file trong Tab 1 (6 định dạng):**
  - Nhóm ảnh (ngay dưới Hero Preview): **`Download PNG`**, **`Download JPG`**, **`Download PDF`**.
  - Nhóm OCR (ngay dưới Token Diff): **`Quick Copy OCR Result`** + **`Download TXT`**, **`Download Markdown`**, **`Download Word (.docx)`**.

---

## 3. Danh mục đầy đủ nút bấm & điều khiển → Kết quả thực tế

### 3.1. Header & Sidebar (dùng chung)
| Điều khiển | Loại | Kết quả khi tương tác |
|---|---|---|
| Top Navigation Header | `st.navigation(..., position="top")` | Chuyển nhanh giữa 4 trang (`Document Studio & X-Ray`, `Burst Document Lab`, `Benchmark & Ablation Viewer`, `Batch & Multi-Page PDF`) mà không mất ảnh/trạng thái đã cấu hình. |
| `Quick Start Guide (3 Steps)` | `st.expander(expanded=False)` | Mặc định thu gọn để vùng ảnh `Before vs After` nằm sát đầu màn hình; bấm mở để xem 3 bước nhanh. |
| `Pipeline YAML Config` (Sidebar) | Dropdown / Text | Chọn file cấu hình lõi (mặc định `configs/default.yaml`). |
| Chú giải `M1`/`M2`/`M3` (Sidebar) | Panel thông tin | Giải thích tóm tắt kiến trúc phân loại nhiễu, chuẩn hóa sáng, CLAHE/sharpening và lưu ý `EN vs VI OCR`. |

### 3.2. Input & Presets
| Điều khiển | Loại | Kết quả khi tương tác |
|---|---|---|
| `Instructor Demo Preset` | Selectbox | 4 kịch bản mẫu 1-click (`Demo: Mixed Noise + Shadow`, `Demo: Heavy S&P + Gaussian`, `Demo: Low-Light Receipt`, `Clean Document (Auto-Skip)`). Chỉnh tay bất kỳ slider/toggle nào sẽ tự chuyển sang **`Custom`**. |
| `Reset to Preset` | Button | Đưa toàn bộ slider và công tắc pipeline về đúng giá trị gốc của preset đang chọn. |
| `Input Source` | Radio | `Sample Image` (chọn từ `data/raw/documents/` hoặc ảnh tự nhiên, tự nạp `Ground-Truth Text`) hoặc `Upload Image` (tải `PNG/JPG/BMP/WEBP/TIFF`; khi chưa upload sẽ hiện thông báo hướng dẫn thân thiện, không crash). |

### 3.3. Synthetic Degradation (Bơm nhiễu thử nghiệm)
| Điều khiển | Giá trị | Kết quả khi tương tác |
|---|---|---|
| `Salt & Pepper Impulse Ratio` | `0.00–0.30` | Bơm đốm nhiễu xung trắng/đen. Khi tải ảnh đã nhiễu sẵn, để `0.00`. |
| `Sensor Noise Strength (σ)` | `0–50` | Bơm nhiễu Gaussian theo thang `0–255`. |
| `Uneven Lighting / Shadow` | `off` / `diagonal` / `radial` | Bơm bóng đổ giả lập để demo `illumination_normalize`. |
| `Noise Seed` | Số nguyên | Giữ cố định để tái lập chính xác cùng mẫu nhiễu khi so sánh trước/sau. |

### 3.4. Adaptive Pipeline Controls & 7-Step Overrides
| Điều khiển | Giá trị | Kết quả khi tương tác |
|---|---|---|
| `Auto-Restore v0.2.0` | Toggle ON/OFF | **ON:** Tự phân loại & định tuyến. **OFF:** Bỏ qua toàn bộ các bước (`Filters Run: 0`, `none`). |
| `Gaussian Denoiser Strategy` | `auto` / `wiener` / `bilateral` / `nlm` | Tự chọn theo $\hat{\sigma}$ hoặc ép cứng 1 bộ lọc để so sánh. |
| `Contrast Boost (CLAHE)` | `auto` / `off` / `on` | `auto` chỉ bật khi ảnh tối/tương phản thấp; `on` ép chạy với `reason=manual_on`. |
| `Overlay Salt & Pepper Mask on Input` | Toggle ON/OFF | Phủ màu nổi bật lên các pixel S&P bị `M1` gắn cờ ngay trên Hero `Before` và X-Ray `1. Input` (ví dụ `21,735 px` trên preset mặc định). |
| `Perspective Crop` | Toggle ON/OFF | Nắn phối cảnh 4 góc (mặc định tắt; fallback an toàn nếu không có khung 4 góc rõ). |
| `Deskew (±15°)` | Toggle ON/OFF | Căn thẳng trang nghiêng sau `adaptive_median` (mặc định tắt). |
| `Advanced Per-Step Overrides (Ablation)` | Expander (7 dropdown) | Ép `Auto` / `Force On` / `Off` từng bước: `0a. Perspective`, `0b. Deskew`, `1. Adaptive Median`, `2. Gaussian`, `3. Illumination`, `4. CLAHE`, `5. Sharpening`. |
| `Ground-Truth Text` | Text area | Văn bản chuẩn tùy chọn để tính `CER`/`WER` trong OCR Diff. Pipeline khử nhiễu **tuyệt đối không** đọc ô này. |

### 3.5. Hero Preview & Image Export
| Điều khiển | Loại | Kết quả khi tương tác |
|---|---|---|
| `Hero View` | `Side-by-Side` ↔ `Split Comparison` | Xem 2 ảnh song song hoặc kéo trực tiếp tay cầm tròn `↔` trên 1 khung ảnh (hỗ trợ bàn phím `←`/`→`, `Home`/`End`, không còn thanh trượt phụ thừa ở dưới). |
| `Download PNG` / `Download JPG` / `Download PDF` | 3 nút tải | Xuất ngay ảnh phục hồi (`final`) về máy. |

### 3.6. Pixel-Accurate Magnifier Loupe
| Điều khiển | Loại / Phạm vi | Kết quả khi tương tác |
|---|---|---|
| `Auto Text Focus` / `Top Text` / `Bottom Text` / `Paper Background` | 4 nút nhảy nhanh | Tự định vị ROI dựa trên mật độ nét chữ thực tế; `Paper Background` bật `blank_notice=True`. |
| `ROI Center X (%)` / `ROI Center Y (%)` | Slider `0–100%` | Kéo thủ công tâm kính lúp. |
| `Patch Size (px)` | Select / `32–256 px` | Tự kẹp theo kích thước ảnh; khi đổi kích thước sẽ tự căn lại tâm theo `focus_mode`. |
| `Zoom` | `2x` / `4x` | `2x` hiển thị full `patch_px`; `4x` cắt vùng hiệu dụng nhỏ hơn một nửa (`effective_crop_px = max(16, round(patch_px * 2 / zoom_scale))`) để phóng gần gấp đôi thật. |

### 3.7. Pipeline X-Ray & Telemetry
| Thành phần | Hiển thị |
|---|---|
| 4 thẻ KPI | `Detected Noises`, `Estimated Sigma`, `Latency`, `Filters Run`. |
| `Stage-by-Stage Reasoning` | Giải thích lý do chạy hoặc bỏ qua từng tầng. |
| Lưới ảnh trung gian | Hiển thị đúng thứ tự thực thi của `result.intermediates` (kèm phủ `sp_mask` trên `1. Input` nếu đang bật). |
| `Pipeline Telemetry (JSON)` | Dữ liệu thô phục vụ debug & báo cáo kỹ thuật. |

### 3.8. OCR Comparison & Token Diff
| Điều khiển | Loại | Kết quả khi tương tác |
|---|---|---|
| `OCR Model Profile` | Selectbox (`ch_v4` / `vi_v6`) | `ch_v4` (`PP-OCRv4 ch`) tối ưu EN/ZH; `vi_v6` (`PP-OCRv6 vi`) đọc đủ dấu tiếng Việt. |
| KPI OCR | Metrics + Delta | `Input Conf`, `Final Conf`, `CER`, `WER` kèm mũi tên tăng/giảm. |
| `Token Diff (Before → After)` | Inline HTML diff | Đánh dấu thêm/xóa/thay thế bằng cả màu lẫn ký hiệu `+ / − / →` dễ đọc. |
| `Quick Copy OCR Result` | Code box | Rê chuột và bấm biểu tượng copy 1-click. |
| `Download TXT` / `Markdown` / `Word (.docx)` | 3 nút tải | Xuất nội dung OCR phục hồi ra tệp văn bản/tài liệu. |
| `Recognized Text Details` | Expander | Xem song song toàn văn bản `Input OCR Text` và `Final OCR Text`. |

---

## 4. Kịch bản thuyết trình trực tiếp (Bấm giờ)

### 4.1. Bản nhanh 3 phút (Bảo vệ đồ án tiêu chuẩn)

| Mốc thời gian | Thao tác bấm trên màn hình | Lời thoại gợi ý ngắn gọn |
|---|---|---|
| **0:00 – 0:20** | Chọn `Instructor Demo Preset` → **`Clean Document (Auto-Skip)`** | *"Đầu tiên em chứng minh hệ thống không lọc mù. Với hóa đơn sạch, M1 nhận diện `clean`, `σ = 0.00` và tự động chạy `0` bộ lọc để bảo vệ nguyên vẹn nét chữ."* |
| **0:20 – 1:05** | Chọn **`Demo: Mixed Noise + Shadow`** → bật **`Split Comparison`** kéo tay cầm `↔` → bật **`Overlay Salt & Pepper Mask on Input`** | *"Khi hóa đơn dính đồng thời S&P, Gaussian và bóng đổ chéo, pipeline bắt được `21,735 px` đốm xung đỏ/tím mà không xóa mất nét chữ mảnh, rồi chạy tuần tự 4 tầng lọc."* |
| **1:05 – 1:35** | Cuộn xuống Loupe → bấm **`Bottom Text`** → chọn **`Patch Size = 128`** → đổi **`Zoom` `2x` → `4x`** | *"Kính lúp 4x cho phép soi trực tiếp vùng chữ và số tiền `$125.00`: nền giấy mịn hẳn và cạnh ký tự vẫn rõ."* |
| **1:35 – 2:05** | Cuộn xuống **`Stage-by-Stage Reasoning`** và thử đổi **`Gaussian Denoiser Strategy`** (`auto → wiener / nlm`) | *"Toàn bộ chuỗi X-Ray hiển thị đúng thứ tự thực thi `adaptive_median → bilateral → illumination_normalize → sharpen_unsharp_mask` và cho phép giảng viên ép đổi bộ lọc ngay tại chỗ."* |
| **2:05 – 3:00** | Chỉ OCR Diff EN (`Conf 0.960 → 0.985`, `CER 0.032 → 0.016`, `WER 0.161 → 0.065`) → đổi sang `doc_vi_invoice_01.png` → đổi **`OCR Model Profile`** từ `ch_v4` sang **`vi_v6`** → chỉ **`Download Word (.docx)`** | *"Trên hóa đơn tiếng Anh, CER giảm một nửa. Với hóa đơn tiếng Việt, khi chuyển từ `ch_v4` sang `vi_v6`, CER giảm từ `0.212` xuống `0.082` và đọc đầy đủ dấu thanh. Người dùng có thể Quick Copy hoặc xuất thẳng PNG/JPG/PDF/TXT/MD/DOCX."* |

### 4.2. Bản mở rộng 5 phút (Chuyên sâu cho phản biện kỹ thuật)

| Mốc thời gian | Thao tác bổ sung sau bản 3 phút | Điểm nhấn kỹ thuật |
|---|---|---|
| **3:00 – 3:45** | Mở **`Advanced Per-Step Overrides (Ablation)`**: đổi `CLAHE` sang **`on`** (chỉ `reason=manual_on`), tắt **`Shadow`** (chỉ `illumination_normalize` biến mất), thử **`Demo: Heavy S&P + Gaussian`** | Chứng minh mọi tầng độc lập, minh bạch, tắt/bật phản ánh ngay trên X-Ray và chỉ số OCR. |
| **3:45 – 4:25** | Bật **`Perspective Crop`** và **`Deskew (±15°)`** trên ảnh mẫu phẳng, rồi giải thích thứ tự `0a → Adaptive Median → 0b` | Chứng minh cơ chế **opt-in** bảo toàn tương thích ngược và **safe fallback** không làm hỏng ảnh phẳng. |
| **4:25 – 5:00** | Bấm **`Paper Background`** trên Loupe (`blank_notice=True`) và mở **`Pipeline Telemetry (JSON)`** | Chứng minh khả năng chẩn đoán nền giấy phẳng sau lọc và khả năng kiểm vết toàn bộ tham số qua JSON. |

---

## 5. Q&A phản biện thường gặp từ giảng viên

1. **Hỏi:** *Project này có dùng AI / Deep Learning để khử nhiễu không?*
   - **Đáp:** **Không.** Toàn bộ lõi khử nhiễu, phân loại nhiễu, hiệu chỉnh hình học và xử lý ánh sáng trong `src/noise_filter_cv/` dùng **0 mô hình AI/DL** (100% xử lý ảnh số cổ điển — Classical DIP: `Adaptive Median`, `Wiener`, `Bilateral`, `NLM`, `Haar Wavelet MAD`, `Illumination Normalization`, `CLAHE`, `Unsharp Mask`, `Canny/Homography`, `Deskew`). Chỉ riêng phần **đo lường OCR** mới dùng **1 họ mô hình OCR** (`PaddleOCR PP-OCRv4`, tùy chọn `PP-OCRv6 vi` cho tiếng Việt), đóng gói chạy trên CPU qua `RapidOCR` (`rapidocr-onnxruntime`).

2. **Hỏi:** *Tại sao trên hóa đơn mẫu tiếng Anh, chữ `INVOICE` có lúc bị OCR đọc thành `1NV0ICE` dù đã khử nhiễu?*
   - **Đáp:** Đã kiểm chứng thực nghiệm trực tiếp trên `doc_en_invoice_01.png` (`sp=0.05, sigma=15, shadow=diagonal, seed=42`): thử thay đổi `sharpening.amount` qua toàn dải **`0.0, 0.4, 0.7, 0.8, 1.0, 1.2, 1.5`** thì **`PP-OCRv4 ch` đều đọc `'1NV0ICE'`** (trong khi các mức `0.4/0.7/1.5` giúp `CER` tổng thể giảm còn `0.0107` và `WER` còn `0.0323`). Nguyên nhân đến từ việc làm mềm biên nhẹ + phân loại hình dạng ký tự của `PP-OCRv4 ch` không kèm từ điển kiểm tra chính tả, không phải lỗi riêng của một ngưỡng sharpening cố định.

3. **Hỏi:** *Bật `Perspective Crop` hoặc `Deskew (±15°)` trên ảnh đã phẳng thì có làm méo chữ không?*
   - **Đáp:** **Không.** Hai bước này mặc định `enabled: false` trong `configs/default.yaml`. Khi người dùng bật thủ công trên ảnh phẳng không có đường bao tứ giác 4 góc rõ ràng, hệ thống tự **fallback an toàn** giữ nguyên ảnh gốc. Riêng `Deskew` được đặt **sau** `adaptive_median` để tránh nội suy `INTER_CUBIC` làm loang đốm xung S&P thành vệt.

4. **Hỏi:** *Khi đổi `Zoom` từ `2x` sang `4x` trên Kính lúp, ứng dụng chỉ phóng ảnh mờ hơn hay thực sự zoom vào vùng nhỏ hơn?*
   - **Đáp:** Thực sự thu hẹp vùng cắt theo công thức `effective_crop_px = max(16, round(patch_px * 2 / zoom_scale))`. Ví dụ với `Patch Size = 128`: ở `2x` xem vùng `128px view`; ở `4x` cắt vùng tâm `64px view` rồi phóng to bằng nội suy lân cận gần nhất (`INTER_NEAREST`) để nhìn rõ từng pixel, đồng thời khung xanh `ROI Locator` cũng thu nhỏ đúng theo vùng đó.
