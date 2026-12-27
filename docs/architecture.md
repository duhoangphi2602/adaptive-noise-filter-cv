# Kiến trúc Hệ thống (`docs/architecture.md`)

Tài liệu này mô tả kiến trúc kỹ thuật, luồng dữ liệu end-to-end, quy ước biểu diễn dữ liệu và các quyết định thiết kế cốt lõi của `noise-filter-cv` (**v0.3.0 — Document Denoising, Geometry & X-Ray Studio for OCR**, tương thích ngược 100% với v0.1.0 và v0.2.0).

> [!NOTE]
> **Ghi chú nguồn lý thuyết (`AGENTS.md`):** Slide môn Xử lý ảnh không được lưu trong repo local này. Các công thức chuẩn được đối chiếu theo tài liệu chính thức của OpenCV / SciPy / scikit-image; các ngưỡng thực nghiệm cần kiểm chứng lại với slide môn học được đánh dấu `[NEED-COURSE-CHECK]`.

---

## 1. Luồng dữ liệu End-to-End (v0.3.0)

```mermaid
flowchart TD
    A["Input: np.ndarray (single) hoặc list[np.ndarray] (burst)"] --> B["Chuẩn hóa đầu vào: lưu orig_dtype, ép nội bộ float32 [0, 1]"]
    B --> C{"Số frame >= min_frames (3) và burst enabled?"}

    C -- "Có (Burst Mode)" --> D["Burst Alignment: ORB + Homography"]
    D -- "Đủ keypoint/inliers" --> E["Temporal Averaging / Fusion"]
    D -- "Thất bại (quá nhiễu)" --> D2["Fallback: Phase Correlation / Template Matching"]
    D2 --> E
    E --> P0{"Perspective Correction enabled? (mặc định: false)"}

    C -- "Không (Single Frame)" --> P0

    P0 -- "Có + tìm thấy 4 góc" --> P1["correct_perspective: Homography + INTER_CUBIC"]
    P0 -- "Không / Fallback" --> F
    P1 --> F["M1: NoiseClassifier (Document-Safe S&P + Flat-Patch σ̂ + Brightness/Contrast Stats)"]

    F --> G{"Có Salt & Pepper (đã lọc nét chữ)?"}
    G -- "Có" --> H["Adaptive Median Filter (diệt đốm xung trước khi xoay)"]
    G -- "Không" --> K0{"Deskew enabled? (mặc định: false)"}
    H --> K0

    K0 -- "Có + |angle| >= min_angle_deg" --> K1["deskew_document (±15°, INTER_CUBIC, điền biên trung vị)"]
    K0 -- "Không" --> I0{"adaptive_median hoặc deskew đã chạy?"}
    K1 --> I0

    I0 -- "Có" --> I["Ước lượng lại σ̂ trên ảnh sạch xung & đã căn thẳng"]
    I0 -- "Không" --> J{"σ̂ >= min_sigma (4.0) hoặc override?"}
    I --> J

    J -- "Có" --> K["Gaussian Router (auto theo σ̂ hoặc ép: wiener / bilateral / nlm)"]
    J -- "Không" --> L["Giữ nguyên ảnh"]

    K --> M{"M2: Illumination Normalization enabled?"}
    L --> M
    M -- "Có" --> N["normalize_illumination (khử bóng nền trên float32 [0, 1] / kênh L LAB)"]
    M -- "Không" --> O{"M3: CLAHE active? (mode: off | on | auto)"}
    N --> O

    O -- "Có" --> P["apply_clahe (trên kênh L của LAB nếu ảnh BGR)"]
    M -- "Không" --> Q{"Sharpening enabled?"}
    O -- "Không" --> Q{"Sharpening enabled?"}
    P --> Q

    Q -- "Có" --> R["Unsharp Mask / Laplacian (soft coring chống khuếch đại nhiễu)"]
    Q -- "Không" --> S["Khôi phục orig_dtype (uint8 / float32) & clip [0, 1]"]
    R --> S
    S --> T["Output: PipelineResult (image, metadata, optional sp_mask / intermediates / telemetry)"]
```

---

## 2. Quy ước dữ liệu xuyên suốt Pipeline (`dtype` & Color Space)

Để tránh sai số làm tròn khi chuyển đổi kiểu dữ liệu lặp đi lặp lại giữa nhiều bộ lọc tuần tự, hệ thống áp dụng quy ước sau:

1. **Chuẩn hóa đầu vào ở tầng `AdaptiveNoiseFilterPipeline`:**
   - Hỗ trợ ảnh 2D grayscale `(H, W)`, ảnh `(H, W, 1)` (được squeeze nội bộ rồi khôi phục shape đầu ra) và ảnh 3D màu BGR `(H, W, 3)` theo chuẩn OpenCV.
   - Ghi nhận `orig_dtype` (`uint8` hoặc `float32`) và `has_singleton_channel`.
   - Nếu đầu vào là `uint8` (`[0, 255]`), chuẩn hóa về `float32` trong đoạn `[0.0, 1.0]` (chia `255.0`). Nếu đã là `float32`, kiểm tra và đảm bảo nằm trong `[0.0, 1.0]` (nếu max > `1.0 + 1e-5` thì chia `255.0`).
2. **Xử lý nội bộ trên `float32 [0, 1]`:**
   - Các thuật toán tính toán liên tục (Wavelet MAD, Wiener, Unsharp Mask, Burst Averaging, **Illumination Normalization M2**, **Perspective/Deskew Geometry v0.3.0**) chạy trực tiếp trên `float32 [0, 1]`.
   - Một số hàm OpenCV yêu cầu `uint8` (ví dụ `cv2.createCLAHE().apply`, `cv2.fastNlMeansDenoisingColored`, `ORB.detectAndCompute`, mặt nạ Otsu/Canny trong `geometry.py`) được chuyển đổi cục bộ có kiểm soát (`np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)`), sau đó biến đổi warp/kết quả luôn thực hiện trên `float32 [0, 1]`.
3. **Chuẩn hóa ngưỡng cấu hình:**
   - Các ngưỡng trong [`configs/default.yaml`](../configs/default.yaml) biểu diễn theo thang 8-bit (`0–255`), ví dụ `extreme_low: 5`, `extreme_high: 250`, `median_diff_threshold: 40`, `min_sigma: 4.0`, `threshold: 2`, `auto_brightness_threshold: 110.0`, `auto_contrast_threshold: 40.0`.
   - Khi tính toán trên `float32 [0, 1]`, từng module tự quy đổi ngưỡng chia cho `255.0` (hoặc tính trên bản copy thang `[0, 255]`) để giữ nguyên ngữ nghĩa cấu hình.
4. **Đầu ra & Ảnh trung gian (`intermediates`):**
   - Mọi ảnh đầu ra (`PipelineResult.image`) và mọi ảnh bước trung gian trong `PipelineResult.intermediates` đều được cắt biên (`np.clip`) về `[0.0, 1.0]` rồi khôi phục đúng `orig_dtype` và shape gốc (bao gồm `(H, W, 1)` nếu đầu vào có kênh đơn).
   - Ngoại lệ duy nhất: `sp_mask` là mảng boolean 2D `(H, W)` đánh dấu pixel nhiễu xung S&P đã xác nhận.

---

## 3. Các quyết định kiến trúc trọng yếu

### 3.1. Xử lý nhiễu hỗn hợp & Hình học theo thứ tự tuần tự
- **Vấn đề:** Nếu ảnh vừa có Salt & Pepper vừa có Gaussian hoặc bị xoay nghiêng/chụp lệch góc:
  1. Nếu chạy bộ lọc Gaussian hoặc nội suy xoay `INTER_CUBIC` (`deskew_document`) **trước** Adaptive Median, các điểm xung cực trị (`0`/`255`) sẽ bị nhòe lan thành mảng lớn khó loại bỏ.
  2. Nếu chạy `NoiseClassifier` **trước** cắt phối cảnh (`correct_perspective`), phần nền bàn tối/sáng bao quanh trang giấy sẽ làm sai lệch ước lượng $\hat{\sigma}$ và thống kê độ sáng.
- **Giải pháp (`v0.3.0`):**
  1. `correct_perspective` (khi bật) chạy **trước** `NoiseClassifier` để cắt gọn trang tài liệu (nếu không tìm thấy tứ giác 4 góc rõ ràng thì fallback giữ nguyên ảnh).
  2. `NoiseClassifier` đánh giá độc lập cả khả năng có Salt & Pepper lẫn mức Gaussian $\hat{\sigma}$.
  3. Nếu phát hiện Salt & Pepper, luôn chạy **Adaptive Median** trước.
  4. `deskew_document` (khi bật) chạy **sau** Adaptive Median để xoay ảnh đã sạch nhiễu xung.
  5. Sau khi loại đốm xung hoặc xoay căn thẳng (`amf_active or deskew_applied`), ước lượng lại $\hat{\sigma}$ rồi mới định tuyến sang bộ lọc Gaussian phù hợp.
- **Mặc định an toàn:** Cả `preprocessing.perspective.enabled` lẫn `preprocessing.deskew.enabled` đều mặc định `false` trong `configs/default.yaml` để giữ nguyên 100% hành vi v0.1.0/v0.2.0 khi không kích hoạt tường minh.

### 3.2. Phân loại an toàn cho tài liệu (`M1 — Document-Safe Classifier`)
- **Vấn đề trên ảnh tài liệu/OCR:**
  1. Nét chữ mảnh, dấu câu và dấu tiếng Việt có màu đen đặc (`0–5`) trên nền trắng (`250–255`), dễ bị nhầm với pixel pepper cô lập khi chỉ kiểm tra cực trị + `medianBlur(3×3)`.
  2. Lề giấy trắng tinh hoặc viền đen máy scan tạo ra nhiều patch có `std ≈ 0`, kéo tụt phân vị thứ 10 trong `_flat_patch_sigma` làm ước lượng sai $\hat{\sigma}$.
- **Giải pháp:** Xem công thức chi tiết trong [`docs/spec.md`](spec.md#2-module-classifierdetectorpy). Pixel S&P cô lập được tách khỏi nét chữ liên thông bằng kiểm tra lân cận cùng cực + kích thước connected component có cơ chế bypass ở mật độ nhiễu cao (`p >= 0.05`). Patch bão hòa biên bị loại khỏi tập ứng viên phương sai phẳng.

### 3.3. Định tuyến bộ lọc Gaussian (`auto` + manual override)
- **Chế độ `auto`:** Chọn bộ lọc theo mức nhiễu ước lượng $\hat{\sigma}$ (thang `[0, 255]`) và `nlm_sigma_threshold` (mặc định `12.0`):
  - $\hat{\sigma} \ge \text{nlm\_sigma\_threshold}$ (`12.0`): **NLM** — bảo toàn cấu trúc lặp và nét chữ ở nhiễu trung bình/nặng.
  - $\max(4.0,\ 0.65 \times \text{nlm\_sigma\_threshold}) \le \hat{\sigma} < \text{nlm\_sigma\_threshold}$ (`7.8–12.0`): **Bilateral** — bảo toàn cạnh tốt với tốc độ nhanh hơn NLM.
  - $\hat{\sigma} < \max(4.0,\ 0.65 \times \text{nlm\_sigma\_threshold})$: **Wiener** — tối ưu tốc độ (`Latency`).
  *(Đã khớp logic thực tế trong `src/noise_filter_cv/pipeline.py`.)*
- **Chế độ thủ công (`wiener` / `bilateral` / `nlm`):** Cho phép ép cố định 1 bộ lọc qua config hoặc tham số API/CLI phục vụ ablation study.

### 3.4. Vị trí của Chuẩn hóa Ánh sáng Nền (`M2 — preprocessing/illumination.py`)
- **Vị trí bắt buộc:** Đặt **SAU bước khử nhiễu (Adaptive Median + Gaussian)** và **TRƯỚC CLAHE / Sharpening**.
- **Lý do kỹ thuật:**
  - Nếu chia cho bản đồ nền $B(y, x)$ **trước** khi khử nhiễu, ở vùng bóng tối ($B$ nhỏ) phép chia $I / \max(B, \epsilon)$ sẽ khuếch đại biên độ nhiễu Gaussian theo hệ số $1 / B$, làm giảm mạnh PSNR và tăng lỗi OCR.
  - Khi đặt **sau** khử nhiễu và **trước** CLAHE/Sharpening, nhiễu nền đã được dập tắt, bóng đổ được làm phẳng trên kênh sáng `L` (hoặc grayscale), nhờ đó CLAHE và Unsharp Mask chỉ tăng tương phản chữ thực sự thay vì khuếch đại bóng râm.
- **Mặc định an toàn:** `preprocessing.illumination.enabled: false` để bảo toàn 100% hành vi mặc định v0.1.0 trên ảnh tự nhiên.

### 3.5. Chính sách `CLAHE` (`M3`: `off | on | auto`) & X-Ray Trace
- Tăng tương phản cục bộ trước khi khử nhiễu sẽ khuếch đại biên độ nhiễu Gaussian ở vùng tối/phẳng, nên `apply_clahe` luôn chạy **sau** khử nhiễu (và sau M2 nếu M2 bật).
- `clahe.mode` hỗ trợ 3 giá trị: `"off"` (mặc định v0.2.0 để giữ tương thích ngược với `enabled: false`), `"on"` (luôn bật) và `"auto"` (tự kích hoạt dựa trên thống kê độ sáng/tương phản đo trên ảnh ngay trước bước CLAHE).
- Pipeline hỗ trợ `return_intermediates=True` để xuất chuỗi ảnh trung gian + `sp_mask` + `telemetry` phục vụ X-Ray Studio (M5) mà không ảnh hưởng chi phí bộ nhớ khi chạy chế độ mặc định (`return_intermediates=False`).

### 3.6. Chiến lược Fallback cho Burst Alignment
- Khi đầu vào là chuỗi `>= min_frames` (mặc định `3`) khung hình và bước `"burst"` không bị tắt qua `step_overrides`:
  1. Chọn frame tham chiếu (frame giữa `len(frames) // 2`).
  2. Thử **Feature-based Alignment** (`ORB` + `BFMatcher` + `RANSAC Homography`).
  3. Nếu số lượng match/inliers không đủ ngưỡng an toàn do ảnh quá nhiễu hoặc ít chi tiết, tự động fallback sang **Phase Correlation** (`cv2.phaseCorrelate` + cửa sổ Hanning — hiệu quả với dịch chuyển tịnh tiến dưới nhiễu nặng) hoặc **Template Matching** (`cv2.matchTemplate`) trước khi thực hiện Image Averaging.

### 3.7. Tách lớp Optional Extras (`[ocr]` & `[demo]`) và Multi-Profile OCR (`v0.3.0`)
- Lõi `src/noise_filter_cv/` chỉ phụ thuộc các thư viện xử lý ảnh khoa học (`numpy`, `opencv-python-headless`, `scipy`, `scikit-image`, `matplotlib`, `pyyaml`, `tqdm`).
- Đánh giá OCR (`rapidocr-onnxruntime`) nằm trong optional extra `[ocr]`, hỗ trợ chọn profile **`ch_v4`** (`PP-OCRv4 ch` đóng gói sẵn, mặc định) hoặc **`vi_v6`** (`PP-OCRv6 vi` tải lười & xác thực SHA-256 cho dấu tiếng Việt).
- Giao diện Demo Studio (`streamlit`, `plotly`, `pillow`, `python-docx`, `openpyxl`, `pypdfium2`) nằm trong optional extra `[demo]`, với các module thuần Python (`app/utils.py`, `app/export_utils.py`) giữ **lazy import** đối với `pypdfium2`, `python-docx`, và `openpyxl`.
- Thư mục `app/` chỉ gọi public API từ `noise_filter_cv`; tuyệt đối không để `src/noise_filter_cv/` import ngược từ `app/` hay top-level import gói `[ocr]`/`[demo]`.
