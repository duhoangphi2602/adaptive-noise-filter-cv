# Giao thức Đánh giá & Benchmark (`docs/evaluation.md`)

Tài liệu này quy định chuẩn mực tạo dữ liệu kiểm thử, chỉ số đánh giá (bao gồm OCR metrics đa hồ sơ `ch_v4` / `vi_v6` cho **v0.3.0**), bảng Ablation Study và kỷ luật chống rò rỉ dữ liệu cho `noise-filter-cv`.

---

## 1. Dữ liệu & Tạo tập Synthetic

### 1.1. Ảnh gốc sạch (`data/raw/`)
- **Ảnh tự nhiên (v0.1.0):** `camera_gray.png`, `astronaut_bgr.png`, `chelsea_bgr.png`, `coffee_bgr.png` (sinh từ `skimage.data` khi thư mục trống).
- **Ảnh tài liệu kèm Ground-Truth (`data/raw/documents/` — mới ở v0.2.0):**
  - 8 trang tài liệu tổng hợp tái lập (`6` EN + `2` VI), render ở kích thước chữ nội dung thực tế **`16–18px`** (`ensure_sample_document_images`).
  - Mỗi ảnh tài liệu `<stem>.png` bắt buộc đi kèm file văn bản `<stem>.txt` chứa ground-truth text (UTF-8, có dấu tiếng Việt / ký tự hóa đơn nếu là tài liệu tiếng Việt).
  - Đa dạng kịch bản: văn bản in font mảnh có dấu, hóa đơn/bảng số liệu, trang sách nhiều lề trắng, ảnh tài liệu màu có con dấu/logo.

### 1.2. Các kịch bản suy biến (`data/synthetic/`, cố định `seed`)
Sinh từ `data/raw/` bằng `np.random.default_rng(seed)` theo **8 nhóm kịch bản**:

1. **Salt & Pepper:** Tỉ lệ nhiễu $p \in \{0.02, 0.05, 0.15, 0.30\}$.
2. **Gaussian:** Độ lệch chuẩn $\sigma \in \{5, 10, 20, 35, 50\}$ (thang `0–255`).
3. **Mixed (S&P + Gaussian):** Kết hợp $p \in \{0.05, 0.10\}$ và $\sigma \in \{10, 25\}$.
4. **Burst (v0.1.0):** Chuỗi $N \in \{3, 5, 7\}$ frame có dịch chuyển nhỏ (tịnh tiến `±3 px`, xoay `±1.5°`) + nhiễu Gaussian độc lập ($\sigma = 20$).
5. **Document Shadow (M2 — mới):** Trường suy giảm ánh sáng tổng hợp $S(x, y) \in [0.35, 1.0]$ (gradient chéo hoặc vignette hướng tâm mô phỏng bóng tay/đèn bàn):
   $$I_{\text{shadow}}(x, y) = \text{clip}\!\left(I(x, y) \cdot S(x, y),\ 0,\ 1\right)$$
   kèm nhiễu Gaussian nhẹ ($\sigma = 10$).
6. **Document Combo (Shadow + Mixed — mới):** Bóng đổ $S(x, y) \in [0.40, 1.0]$ + S&P ($p \in \{0.03, 0.08\}$) + Gaussian ($\sigma \in \{10, 20\}$).
7. **Document Burst (M4 — mới):** Chuỗi $N \in \{3, 5, 7\}$ frame tài liệu thiếu sáng (nhân `0.65`) có rung tay nhỏ (`±4 px`, `±1.5°`) + nhiễu Gaussian độc lập ($\sigma = 20$).
8. **Document OCR Stress (`document_ocr_stress_p=0.15_sigma=25` — mới):** Bóng đổ nặng (`min_gain=0.22`) kết hợp nhiễu hỗn hợp nặng $p = 0.15$, $\sigma = 25$ để kiểm tra độ bền OCR trên font `16–18px`.

---

## 2. Chỉ số đánh giá (Metrics)

| Nhóm | Chỉ số | Chiều tối ưu | Ghi chú |
|---|---|---|---|
| Độ trung thực tín hiệu | **PSNR (dB)** | Càng cao càng tốt | So sánh với ảnh gốc sạch trong `data/raw/` |
| Độ tương đồng cấu trúc | **SSIM** (`[0, 1]`) | Càng cao càng tốt | Đánh giá khả năng giữ cạnh, nét chữ và texture |
| Hiệu năng thực thi | **Latency trung bình / ảnh (ms)** | Càng thấp càng tốt | Đo riêng single-frame và burst-mode |
| Độ chính xác phân loại | **Classification Accuracy / $\hat{\sigma}$ MAE** | Acc ↑, MAE ↓ | Kiểm chứng `NoiseClassifier` không báo giả trên chữ sạch & sát $\sigma$ thực |
| Chất lượng OCR *(M4, optional `[ocr]`)* | **CER** (Character Error Rate) | **Càng thấp càng tốt** | Levenshtein ký tự / `max(1, len(ref))`; `0.0` = khớp tuyệt đối |
| Chất lượng OCR *(M4, optional `[ocr]`)* | **WER** (Word Error Rate) | **Càng thấp càng tốt** | Levenshtein từ / `max(1, len(ref_words))` |
| Chất lượng OCR *(M4, optional `[ocr]`)* | **Mean OCR Confidence** (`[0, 1]`) | **Càng cao càng tốt** | Trung bình độ tự tin các box chữ từ RapidOCR ONNX |

*(Khi chạy benchmark không có `--with-ocr` hoặc chưa cài `[ocr]`, các trường `mean_cer`, `mean_wer`, `mean_ocr_confidence` xuất giá trị `null` trong JSON và `-` trong Markdown.)*

---

## 3. So sánh Baseline & Ma trận Ablation Study

Mỗi báo cáo benchmark v0.2.0 phải đối chiếu ít nhất các cấu hình sau trên cùng tập ảnh test:

| Method ID | Mô tả cấu hình | PSNR (dB) | SSIM | Latency (ms) | CER ↓ | WER ↓ | OCR Conf ↑ |
|---|---|---:|---:|---:|---:|---:|---:|
| `no_filter` | Ảnh suy biến gốc (baseline) | _từ run_ | _từ run_ | 0.0 | _từ run_ | _từ run_ | _từ run_ |
| `single_wiener` | Ép chạy cô lập Wiener (tắt M1 AMF, M2 illumination, M3 CLAHE & sharpening) | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ |
| `single_bilateral` | Ép chạy cô lập Bilateral (tắt M1 AMF, M2 illumination, M3 CLAHE & sharpening) | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ |
| `single_nlm` | Ép chạy cô lập NLM (tắt M1 AMF, M2 illumination, M3 CLAHE & sharpening) | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ |
| `ablation_reverse_gaussian_first` | Mixed: Gaussian **trước** Adaptive Median | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ |
| `ablation_clahe_before` | CLAHE **trước** khử nhiễu | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ |
| `ablation_illum_before_denoise` | M2 khử bóng nền **trước** khử nhiễu | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ |
| `adaptive_auto_v010` | Pipeline v0.1.0 (`M1/M2/auto-CLAHE` tắt) | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ |
| `adaptive_auto_v020` | Pipeline đầy đủ v0.2.0 (`M1` + S&P→Gaussian + `M2` + `M3 auto-CLAHE` + sharpening) | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ | _từ run_ |

*(Không điền số giả trước khi chạy thực tế. Cột định lượng chỉ được điền từ output `data/outputs/benchmark_report.json` của Phase 2.)*

### 3.1. Tách bảng Tổng hợp Ablation & Thống kê Ngôn ngữ (`benchmark_report.md` & `benchmark_report.json`)
- **Summary 1 — Single-Frame Document Ablation:** Tính trung bình công bằng trên giao điểm các kịch bản single-frame chung (`document_shadow_*`, `document_combo_*`, `document_ocr_stress_*`, loại trừ `document_burst_*`). Riêng `ablation_reverse_gaussian_first` (chỉ áp dụng cho kịch bản nhiễu hỗn hợp) được ghi chú riêng theo số kịch bản hỗn hợp để không làm sai lệch số đếm so sánh.
- **Summary 2 — Document Burst Comparison:** Chỉ tính trên các kịch bản `document_burst_*`, so sánh trực tiếp `no_filter`, `adaptive_auto_v010`, và `adaptive_auto_v020`.
- **OCR Language Breakdown (`ocr_by_language` — EN vs VI):** Tách riêng kết quả OCR theo ngôn ngữ tài liệu (`"en"` và `"vi"`) trong `benchmark_report.json` (`documents`, `summary_by_method`, `results`) và mục `## OCR Language Breakdown (EN vs VI)` trong `benchmark_report.md`.
- **Lựa chọn hồ sơ OCR (`--ocr-profile`: `ch_v4` vs `vi_v6`):**
  - Mặc định (`--ocr-profile ch_v4`): sử dụng `PP-OCRv4 ch` đóng gói sẵn trong `rapidocr-onnxruntime` (không cần tải thêm), đọc tốt chữ Latin và số tiếng Anh (`EN`) nhưng thiếu tập huấn luyện dấu thanh và dấu nguyên âm tiếng Việt (`VI`).
  - Tiếng Việt (`--ocr-profile vi_v6`): sử dụng `PP-OCRv6 vi` (`rec_vi.onnx`, tải lười lần đầu ~21.3 MB kèm kiểm tra SHA-256) hỗ trợ đầy đủ dấu tiếng Việt (`VI`).
  - Cú pháp CLI:
    ```bash
    uv run python -m noise_filter_cv.metrics.benchmark --with-ocr --ocr-profile vi_v6
    ```

### 3.2. Kết quả Thực nghiệm Đã Kiểm chứng (`PP-OCRv4 ch` vs `PP-OCRv6 vi`, `seed = 42`, `rapidocr-onnxruntime==1.4.4`)

1. **Trên ảnh tài liệu tiếng Việt gốc sạch (`data/raw/documents/`):**
   - `doc_vi_invoice_01.png`: `ch_v4` (`CER = 0.2123`, `WER = 0.8125`, `Conf = 0.9617`) → `vi_v6` (`CER = 0.0822`, `WER = 0.6562`, `Conf = 0.9382`).
   - `doc_vi_note_02.png`: `ch_v4` (`CER = 0.2839`, `WER = 0.9091`, `Conf = 0.9314`) → `vi_v6` (`CER = 0.0452`, `WER = 0.2424`, `Conf = 0.9374`).
2. **Trên toàn bộ kịch bản suy biến tài liệu (`uv run python -m noise_filter_cv.metrics.benchmark --with-ocr --ocr-profile vi_v6`, 14 lượt đánh giá `VI`):**
   - Với `vi_v6`, `adaptive_auto_v020` giảm lỗi tiếng Việt từ `no_filter` (`CER = 0.1118`, `WER = 0.4701`, `Conf = 0.9104`) xuống **`CER = 0.0520`**, **`WER = 0.2601`**, **`Conf = 0.9165`** (so với `ch_v4`: `CER = 0.2304`, `WER = 0.8702`).
   - Trên bảng tổng hợp 4 kịch bản single-frame (`EN + VI` với `vi_v6`): `adaptive_auto_v020` đạt `PSNR = 20.04 dB`, `SSIM = 0.8232`, `CER = 0.0584` (so với `no_filter` `0.1483`), `WER = 0.3399` (so với `no_filter` `0.6031`), và `OCR Conf = 0.9392`.

---

## 4. Kỷ luật chống rò rỉ dữ liệu (Anti-Data Leakage)

1. **Tách biệt tập tinh chỉnh (`tuning`) và tập đánh giá (`test`):**
   - Dùng `split_raw_images(raw_paths, tune_ratio=0.5)` tách theo `stem` của ảnh gốc sạch.
   - Tuyệt đối không tinh chỉnh ngưỡng `configs/default.yaml` (như `stroke_tol`, `auto_brightness_threshold`, `max_saturated_ratio`) trên các ảnh thuộc tập `test`.
2. **Kiểm soát ảnh gần trùng lặp (Near-duplicate):**
   - Mọi biến thể tổng hợp (bóng đổ, S&P, Gaussian, burst frames) sinh từ cùng một trang tài liệu / cảnh gốc chỉ được nằm trong **một** tập duy nhất (`tuning` hoặc `test`), không chia đôi qua hai tập.
3. **Tách bạch Ground-Truth OCR:**
   - File `<stem>.txt` chỉ dùng để tính `CER`/`WER` sau khi pipeline đã xuất ảnh cuối cùng; pipeline tuyệt đối không đọc ground-truth text trong quá trình khử nhiễu hay định tuyến.
4. **Tái lập 100% (Reproducibility):**
   - Ghi nhận `seed`, `schema_version` (`"0.2.0"`), `ocr_profile` (`"ch_v4"` | `"vi_v6"` hoặc `null` khi tắt OCR), danh sách `eval_images` và cấu hình benchmark vào `benchmark_report.json`.
   - Với `optional [ocr]`: ghi nhận phiên bản `rapidocr-onnxruntime` vào metadata báo cáo để đảm bảo tái lập giữa các lần chạy.
