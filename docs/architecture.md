# Kiến trúc Hệ thống (`docs/architecture.md`)

Tài liệu này mô tả kiến trúc kỹ thuật, luồng dữ liệu end-to-end, quy ước biểu diễn dữ liệu và các quyết định thiết kế cốt lõi của `noise-filter-cv`.

---

## 1. Luồng dữ liệu End-to-End

```mermaid
flowchart TD
    A["Input: np.ndarray (single) hoặc list[np.ndarray] (burst)"] --> B["Chuẩn hóa đầu vào: lưu dtype gốc, ép nội bộ float32 [0, 1]"]
    B --> C{"Số frame >= min_frames (3)?"}

    C -- "Có (Burst Mode)" --> D["Burst Alignment: ORB + Homography"]
    D -- "Đủ keypoint/inliers" --> E["Temporal Averaging / Robust Fusion"]
    D -- "Thất bại (quá nhiễu)" --> D2["Fallback: Phase Correlation / Template Matching"]
    D2 --> E
    E --> F["NoiseClassifier (ước lượng nhiễu tồn dư)"]

    C -- "Không (Single Frame)" --> F["NoiseClassifier: S&P + Gaussian σ̂"]

    F --> G{"Có Salt & Pepper?"}
    G -- "Có" --> H["Adaptive Median Filter (diệt đốm xung)"]
    H --> I["Ước lượng lại σ̂ trên ảnh sau S&P"]
    G -- "Không" --> J{"σ̂ >= min_sigma (4.0)?"}
    I --> J

    J -- "Có" --> K["Gaussian Router (auto theo σ̂ hoặc ép: wiener / bilateral / nlm)"]
    J -- "Không" --> L["Giữ nguyên ảnh"]

    K --> M{"CLAHE enabled / ảnh thiếu sáng?"}
    L --> M
    M -- "Có" --> N["apply_clahe (trên kênh L của LAB nếu ảnh BGR)"]
    M -- "Không" --> O{"Sharpening enabled?"}
    N --> O

    O -- "Có" --> P["Unsharp Mask / Laplacian (với threshold chống khuếch đại nhiễu)"]
    O -- "Không" --> Q["Khôi phục dtype gốc (uint8 / float32) & clip hợp lệ"]
    P --> Q
    Q --> R["Output: PipelineResult (image + metadata)"]
```

---

## 2. Quy ước dữ liệu xuyên suốt Pipeline (`dtype` & Color Space)

Để tránh sai số làm tròn khi chuyển đổi kiểu dữ liệu lặp đi lặp lại giữa nhiều bộ lọc tuần tự, hệ thống áp dụng quy ước sau:

1. **Chuẩn hóa đầu vào ở tầng `AdaptiveNoiseFilterPipeline`:**
   - Hỗ trợ ảnh 2D grayscale `(H, W)` và ảnh 3D màu BGR `(H, W, 3)` theo chuẩn OpenCV.
   - Ghi nhận `orig_dtype` (`uint8` hoặc `float32`) và dải giá trị gốc.
   - Nếu đầu vào là `uint8` (`[0, 255]`), chuẩn hóa về `float32` trong đoạn `[0.0, 1.0]` (chia `255.0`). Nếu đã là `float32`, kiểm tra và đảm bảo nằm trong `[0.0, 1.0]`.
2. **Xử lý nội bộ trên `float32 [0, 1]`:**
   - Các thuật toán tính toán liên tục (Wavelet MAD, Wiener, Unsharp Mask, Burst Averaging) chạy trực tiếp trên `float32 [0, 1]`.
   - Một số hàm OpenCV yêu cầu `uint8` (ví dụ `cv2.createCLAHE().apply`, `cv2.fastNlMeansDenoisingColored`, `ORB.detectAndCompute`) sẽ được wrapper trong từng module chuyển đổi cục bộ có kiểm soát (`np.clip(img * 255.0, 0, 255).astype(np.uint8)`), sau đó đưa kết quả về `float32 [0, 1]`.
3. **Chuẩn hóa ngưỡng cấu hình:**
   - Các ngưỡng trong [`configs/default.yaml`](../configs/default.yaml) đang biểu diễn theo thang 8-bit (`0–255`), ví dụ `extreme_low: 5`, `extreme_high: 250`, `median_diff_threshold: 40`, `min_sigma: 4.0`, `threshold: 2`.
   - Khi tính toán trên `float32 [0, 1]`, các module tự động quy đổi ngưỡng bằng cách chia cho `255.0` (hoặc chạy trên bản copy thang `[0, 255]`) để giữ nguyên ngữ nghĩa cấu hình.
4. **Đầu ra:**
   - Cắt biên (`np.clip`) về `[0.0, 1.0]` rồi khôi phục đúng `orig_dtype` (nếu `uint8` thì nhân `255.0`, làm tròn `np.rint`, ép `np.uint8`).

---

## 3. Các quyết định kiến trúc trọng yếu

### 3.1. Xử lý nhiễu hỗn hợp theo thứ tự tuần tự
- **Vấn đề:** Nếu ảnh vừa có Salt & Pepper vừa có Gaussian mà chạy bộ lọc Gaussian (Wiener/Bilateral/NLM) trước, các điểm xung cực trị (0 hoặc 255) sẽ bị nội suy lan sang pixel lân cận thành vết mờ khó sửa.
- **Giải pháp:**
  1. `NoiseClassifier` đánh giá độc lập cả khả năng có Salt & Pepper lẫn mức Gaussian $\hat{\sigma}$.
  2. Nếu phát hiện Salt & Pepper, luôn chạy **Adaptive Median** trước.
  3. Sau khi loại đốm xung, ước lượng lại $\hat{\sigma}$ để tránh nhiễu xung làm phồng giá trị $\hat{\sigma}$ ban đầu, rồi mới định tuyến sang bộ lọc Gaussian phù hợp.

### 3.2. Định tuyến bộ lọc Gaussian (`auto` + manual override)
- **Chế độ `auto`:** Chọn bộ lọc theo mức nhiễu ước lượng $\hat{\sigma}$ (thang `[0, 255]`):
  - Nhiễu nhẹ ($\hat{\sigma} < 12$): ưu tiên **Wiener** hoặc **Bilateral** để tối ưu tốc độ (`Latency`) và giữ biên sắc nét.
  - Nhiễu trung bình / nặng ($\hat{\sigma} \ge 12$): ưu tiên **Non-Local Means (NLM)** để bảo toàn cấu trúc lặp lại (texture) tốt hơn.
  *(Ngưỡng chuyển tiếp cụ thể có thể tinh chỉnh qua `configs/default.yaml` trong quá trình benchmark).*
- **Chế độ thủ công (`wiener` / `bilateral` / `nlm`):** Cho phép ép cố định 1 bộ lọc qua config hoặc tham số CLI/API để phục vụ thực nghiệm so sánh (ablation study).

### 3.3. Vị trí của CLAHE (`preprocessing/clahe.py`)
- Tăng tương phản cục bộ **trước** khi khử nhiễu sẽ khuếch đại biên độ nhiễu Gaussian ở vùng tối/phẳng.
- Vì vậy, `apply_clahe` được gắn vào Pipeline như một bước **tùy chọn SAU khi khử nhiễu** (chỉ kích hoạt khi bật cờ cấu hình hoặc khi phát hiện ảnh thiếu sáng sau khử nhiễu), đồng thời vẫn giữ nguyên hàm công khai trong `noise_filter_cv.preprocessing.clahe` để gọi độc lập khi cần.

### 3.4. Chiến lược Fallback cho Burst Alignment
- Khi đầu vào là chuỗi `>= min_frames` (mặc định `3`) khung hình:
  1. Chọn frame tham chiếu (thường là frame giữa hoặc frame sắc nét nhất).
  2. Thử **Feature-based Alignment** (`ORB` + `BFMatcher` + `RANSAC Homography`).
  3. Nếu số lượng match/inliers không đủ ngưỡng an toàn do ảnh quá nhiễu hoặc ít chi tiết, tự động fallback sang **Phase Correlation** (`cv2.phaseCorrelate` — hiệu quả với dịch chuyển tịnh tiến dưới nhiễu nặng) hoặc **Template Matching** trước khi thực hiện Image Averaging / Temporal Fusion.
