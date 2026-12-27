# Adaptive Noise Filter CV (`noise-filter-cv`)

Pipeline tự động **phân loại nhiễu ảnh số**, **khử nhiễu & phục hồi tài liệu cho OCR**, và **ứng dụng trực quan X-Ray Studio** (**`v0.2.0` — Document Denoising & X-Ray Studio for OCR**), phát triển cho môn học & nghiên cứu Xử lý ảnh số (Digital Image Processing).

> **Trạng thái hiện tại (`v0.2.0` — Document Denoising & X-Ray Studio for OCR):** Hoàn thiện kiến trúc 5 module (`M1–M5`) gồm lõi phân loại an toàn cho tài liệu (`M1`), chuẩn hóa ánh sáng nền sau khử nhiễu (`M2`), `CLAHE` thông minh & X-Ray trace (`M3`), bộ đánh giá OCR & Benchmark EN/VI (`M4`, optional `[ocr]`), và giao diện tương tác Streamlit **X-Ray Studio** (`M5`, optional `[demo]` trong `app/`), đồng bộ `uv.lock`, `requirements*.txt` và GitHub Actions CI/CD trên Linux & Windows.

---

## 1. Mục tiêu & Kiến trúc M1–M5 (`v0.2.0`)

- **Phân loại nhiễu đa nhãn & An toàn cho tài liệu (`M1` — `classifier/detector.py`):**
  - Phát hiện nhiễu xung **Salt & Pepper** với bộ lọc nét chữ liên thông (tách pixel S&P cô lập khỏi nét chữ mảnh/dấu tiếng Việt, có bypass ở mật độ nhiễu cao `p >= 0.05`).
  - Ước lượng mức nhiễu **Gaussian ($\hat{\sigma}$)** bằng 2D Haar Wavelet MAD kết hợp phương sai cục bộ trên patch phẳng (loại bỏ lề trắng/viền đen bão hòa), kèm thống kê độ sáng/tương phản `noise_stats`.
- **Xử lý nhiễu hỗn hợp tuần tự & Định tuyến thông minh:**
  - Khi ảnh chứa cả Salt & Pepper và Gaussian, pipeline chạy **Adaptive Median** trước để loại đốm xung, ước lượng lại $\hat{\sigma}$, rồi định tuyến tự động giữa **Wiener**, **Bilateral**, hoặc **Non-Local Means (NLM)** (hỗ trợ ép thủ công `gaussian_mode`).
- **Chế độ Burst với Fallback (`filters/burst.py`):**
  - Căn chỉnh chuỗi ảnh (`min_frames >= 3`) bằng `ORB + Homography` và tự động fallback sang `Phase Correlation` / `Template Matching` khi ảnh quá nhiễu hoặc thiếu sáng.
- **Chuẩn hóa ánh sáng nền (`M2` — `preprocessing/illumination.py`):**
  - Ước lượng và chia bản đồ bóng nền trên `float32 [0, 1]` (hoặc kênh `L` trong LAB) **sau** bước khử nhiễu để tránh khuếch đại nhiễu Gaussian tại vùng tối.
- **Hậu xử lý có kiểm soát & X-Ray Trace (`M3` — `preprocessing/clahe.py`, `postprocessing/sharpening.py`, `pipeline.py`):**
  - `CLAHE` hỗ trợ `mode: off | on | auto` đặt sau khử nhiễu/M2, kết hợp Unsharp Mask / Laplacian với soft coring.
  - Hỗ trợ `return_intermediates=True` và `step_overrides` để xuất `intermediates`, `sp_mask`, và `telemetry`.
- **Đánh giá OCR & Ablation Benchmark (`M4` — `metrics/ocr_eval.py`, `metrics/benchmark.py`, optional `[ocr]`):**
  - Đo `CER`, `WER`, `mean_ocr_confidence`, token diff (`diff_ocr_texts`) qua `rapidocr-onnxruntime`, cùng báo cáo `ocr_by_language` (EN vs VI) và kịch bản stress `document_ocr_stress`.
- **Document Denoising & X-Ray Studio (`M5` — `app/`, optional `[demo]`):**
  - Ứng dụng Streamlit + Plotly tách rời hoàn toàn khỏi lõi `src/noise_filter_cv/` với 3 tab: **Document Studio & X-Ray** (X-Ray gallery, phủ `sp_mask`, kính lúp 4× `INTER_NEAREST`, OCR Diff), **Burst Document Lab**, và **Benchmark & Ablation Viewer**.

---

## 2. Cấu trúc thư mục

```text
adaptive-noise-filter-cv/
├── .github/workflows/ci.yml      # CI/CD: Ruff (src/ tests/ app/), Pytest (Linux & Windows), Docker Build
├── app/                          # M5: Document Denoising & X-Ray Studio (Streamlit, optional [demo])
│   ├── __init__.py
│   ├── main.py                   # Entrypoint Streamlit: 3 tabs & sidebar chọn config YAML
│   ├── state.py                  # Cache pipeline & lazy-load OcrEvaluator (fallback khi thiếu [ocr])
│   ├── utils.py                  # Thuần Python/NumPy/OpenCV: RGB convert, sp_mask overlay, 4x loupe, diff HTML
│   ├── components/
│   │   ├── __init__.py
│   │   ├── xray_viewer.py        # Chuỗi intermediates + công tắc phủ sp_mask
│   │   ├── loupe.py              # Kính lúp 4x (INTER_NEAREST) đồng bộ Input vs Final
│   │   └── ocr_diff.py           # Bảng OCR Trước/Sau + inline token diff + CER/WER
│   └── tabs/
│       ├── __init__.py
│       ├── studio_xray.py        # Tab 1: Document Studio & X-Ray
│       ├── burst_lab.py          # Tab 2: Burst Document Lab
│       └── benchmark_viewer.py   # Tab 3: Benchmark & Ablation Viewer
├── configs/
│   └── default.yaml              # Cấu hình tham số mặc định cho toàn pipeline
├── data/
│   ├── raw/                      # Ảnh gốc sạch & tài liệu mẫu (documents/)
│   ├── synthetic/                # Ảnh tổng hợp nhiễu để benchmark
│   └── outputs/                  # Kết quả đầu ra & benchmark_report.{json,md}
├── docs/
│   ├── architecture.md           # Kiến trúc luồng dữ liệu & quy ước kỹ thuật
│   ├── spec.md                   # Đặc tả API từng module & ánh xạ config
│   ├── evaluation.md             # Giao thức benchmark, metrics & chống data leakage
│   └── demo-spec.md              # Đặc tả giao diện X-Ray Studio (M5) & JSON schema
├── notebooks/                    # Jupyter notebooks thử nghiệm & trực quan hóa
├── src/
│   └── noise_filter_cv/
│       ├── __init__.py
│       ├── pipeline.py           # AdaptiveNoiseFilterPipeline, PipelineResult & CLI
│       ├── classifier/           # M1: NoiseClassifier, NoiseType, NoiseReport
│       ├── filters/              # Adaptive Median, Wiener, Bilateral, NLM, Burst
│       ├── preprocessing/        # M2 Illumination Normalization & M3 CLAHE
│       ├── postprocessing/       # Unsharp Mask & Laplacian sharpening (soft coring)
│       └── metrics/              # PSNR, SSIM, Latency, M4 OcrEvaluator & Benchmark suite
├── tests/                        # Unit, integration & AppTest suites (pytest)
├── AGENTS.md                     # Quy tắc verify, nghiệm thu & review cho coding agents
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt              # Export từ uv.lock cho pip (core runtime, không gồm [ocr]/[demo])
├── requirements-dev.txt          # Export từ uv.lock cho pip (core + dev, không gồm [ocr]/[demo])
├── uv.lock                       # Lockfile chuẩn đa nền tảng (Linux / Windows / macOS)
├── .gitattributes                # Chuẩn hóa line ending LF/CRLF giữa Windows & Linux
└── .editorconfig                 # Quy chuẩn format chung cho IDE/Editor
```

---

## 3. Cài đặt môi trường & Khởi chạy X-Ray Studio

Dự án sử dụng **`uv`** + `uv.lock` để quản lý môi trường ảo `.venv/` cục bộ trong thư mục project (không cài gói ra Python hệ điều hành), đồng thời tách riêng các optional extras `[ocr]` và `[demo]` khỏi `requirements.txt` / `requirements-dev.txt` để giữ lõi & CI nhẹ. Yêu cầu **Python >= 3.10**.

### Cách 1: Dùng `uv` (Khuyến nghị — đồng bộ 100% theo `uv.lock`)

**Core + Dev (cho phát triển & CI):**

```bash
# Cài uv nếu chưa có: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --locked --extra dev

# Chạy unit tests & coverage (mô phỏng Core CI không cần [ocr]/[demo])
uv run pytest -v -k "not real_rapidocr and not demo_app" --cov=noise_filter_cv --cov-report=term-missing

# Kiểm tra lint với ruff
uv run ruff check src/ tests/ app/
```

**Cài đầy đủ OCR Benchmark (`[ocr]`) & X-Ray Studio (`[demo]`):**

```bash
# Cài thêm rapidocr-onnxruntime ([ocr]) và streamlit + plotly + pillow ([demo])
uv sync --locked --extra ocr --extra demo

# (Tùy chọn) Kèm dev tools để chạy toàn bộ test suite bao gồm AppTest & OCR tests
uv sync --locked --extra dev --extra ocr --extra demo
uv run pytest -v --cov=noise_filter_cv --cov-report=term-missing
```

**Khởi chạy ứng dụng X-Ray Studio cục bộ:**

```bash
uv run streamlit run app/main.py
```

*(Trên Windows PowerShell, lệnh `uv sync --locked ...` và `uv run ...` giữ nguyên cú pháp sau khi cài `uv` bằng `irm https://astral.sh/uv/install.ps1 | iex`.)*

**Triển khai trên Streamlit Community Cloud:**
- File entrypoint: `app/main.py` (tự động thêm thư mục gốc và `src/` vào `sys.path`; cấu hình headless tại `.streamlit/config.toml`).
- Phụ thuộc hệ thống: `packages.txt` (cài sẵn `libgl1` và `libglib2.0-0` cho `opencv-python` kéo theo bởi `rapidocr-onnxruntime` trên container Linux headless).
- Phụ thuộc Cloud: `requirements-cloud.txt` (bản export tham khảo từ `uv.lock` với `--extra ocr --extra demo`, giữ `requirements.txt` trên `main` core-only để CI nhẹ và xanh 100%). Do Streamlit Community Cloud ưu tiên `pyproject.toml` + `uv.lock` hơn `requirements.txt`, việc triển khai thực tế chạy trên nhánh `deploy/streamlit-cloud` (khai báo `[ocr]` + `[demo]` trực tiếp trong `[project.dependencies]`). Xem chi tiết tại [`docs/deployment.md`](docs/deployment.md).
- Khi thư mục `data/raw/` hoặc `data/raw/documents/` trống (vì đã `.gitignore`), ứng dụng tự động sinh ảnh mẫu qua `ensure_sample_raw_images` / `ensure_sample_document_images`.

### Cách 2: Dùng `python -m venv` + `pip` (`requirements-dev.txt`)

Phù hợp cho môi trường lõi chưa cài `uv`:

**Linux / macOS (Bash):**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e . --no-deps
# Tùy chọn thêm OCR & Demo Studio:
# pip install -e ".[ocr,demo]"
pytest -v
```

**Windows (PowerShell):**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e . --no-deps
pytest -v
```

*(Nếu PowerShell báo lỗi chính sách thực thi script khi activate `.venv`, chạy một lần: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`.)*

### Cách 3: Chạy qua Docker / Docker Compose

> Trên Windows, cần bật **Docker Desktop** với backend **WSL2**.

```bash
# Build & chạy test suite trong container
docker compose up --build app

# Mở JupyterLab tại http://localhost:8888
docker compose up jupyter
```

---

## 4. Hướng dẫn sử dụng (API, CLI & Benchmark)

Chi tiết hợp đồng giao diện xem tại [`docs/spec.md`](docs/spec.md).

### Python API

```python
import cv2
from noise_filter_cv import AdaptiveNoiseFilterPipeline

image = cv2.imread("data/synthetic/sample_noisy.png")
pipeline = AdaptiveNoiseFilterPipeline.from_yaml("configs/default.yaml")

result = pipeline.run(image, return_intermediates=True)
denoised_image = result.image
print(result.detected_noises, result.applied_filters, result.sigma_estimate, result.telemetry)
```

### CLI

```bash
# Lọc một ảnh hoặc thư mục ảnh với chế độ tự động
uv run python -m noise_filter_cv.pipeline --input data/synthetic/ --output data/outputs/ --config configs/default.yaml

# Ép bộ lọc cụ thể để benchmark (wiener | bilateral | nlm)
uv run python -m noise_filter_cv.pipeline --input data/synthetic/sample.png --output data/outputs/ --gaussian-mode nlm

# Chạy bộ Benchmark & Ablation (thêm --with-ocr để đo CER/WER/Confidence khi đã cài [ocr])
uv run python -m noise_filter_cv.metrics.benchmark --quick
uv run python -m noise_filter_cv.metrics.benchmark --with-ocr
```

---

## 5. Kết quả Official Full Benchmark (`v0.2.0`, EN vs VI)

Kết quả dưới đây được đo thực tế từ lệnh `uv run python -m noise_filter_cv.metrics.benchmark --with-ocr` (`seed = 42`, `rapidocr-onnxruntime==1.4.4`, `data/outputs/benchmark_report.{json,md}`):
- **Tập ảnh tự nhiên đánh giá (2):** `chelsea_bgr.png`, `coffee_bgr.png`
- **Tập ảnh tài liệu đánh giá (4, font `16–18px`):** `doc_en_stamp_05.png`, `doc_en_table_04.png`, `doc_vi_invoice_01.png`, `doc_vi_note_02.png`

### Summary 1 — Single-Frame Document Ablation (4 kịch bản chung)

| Method | Scenarios | PSNR (dB) | SSIM | Latency (ms) | CER ↓ | WER ↓ | OCR Conf ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_filter` | 4 | 9.60 | 0.1921 | 0.0 | 0.1910 | 0.6544 | 0.9273 |
| `single_wiener` | 4 | 10.03 | 0.3758 | 200.0 | 0.1802 | 0.6144 | 0.9381 |
| `single_bilateral` | 4 | 9.75 | 0.3875 | 200.2 | 0.2154 | 0.6803 | 0.9192 |
| `single_nlm` | 4 | 9.75 | 0.4274 | 594.5 | 0.2927 | 0.7770 | 0.8979 |
| `ablation_clahe_before` | 4 | 18.95 | 0.7985 | 653.9 | 0.1664 | 0.6127 | 0.9424 |
| `ablation_illum_before_denoise` | 4 | 10.94 | 0.8291 | 540.6 | 0.1452 | 0.5518 | 0.9550 |
| `adaptive_auto_v010` | 4 | 10.77 | 0.8242 | 479.3 | 0.1357 | 0.5337 | 0.9579 |
| `adaptive_auto_v020` | 4 | **20.04** | 0.8232 | 549.9 | **0.1336** | 0.5372 | **0.9591** |

> **Ghi chú (`ablation_reverse_gaussian_first`, 3 kịch bản nhiễu hỗn hợp):** Chỉ áp dụng trên 3 kịch bản hỗn hợp (`document_combo_*`, `document_ocr_stress_*`, không gồm `document_shadow_*`) để giữ so sánh công bằng trên 4 kịch bản chung ở bảng trên. Trung bình trên 3 kịch bản hỗn hợp: `PSNR = 15.63 dB`, `SSIM = 0.5127`, `Latency = 771.0 ms`, `CER = 0.1608`, `WER = 0.5591`, `OCR Conf = 0.9433` (so với `adaptive_auto_v020` trên cùng 3 kịch bản: `PSNR = 19.48 dB`, `SSIM = 0.7815`, `CER = 0.1434`, `WER = 0.5643`, `OCR Conf = 0.9536`).

### Summary 2 — Document Burst Comparison (3 kịch bản Burst)

| Method | Scenarios | PSNR (dB) | SSIM | Latency (ms) | CER ↓ | WER ↓ | OCR Conf ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `no_filter` | 3 | 9.10 | 0.1747 | 0.0 | 0.1097 | 0.4568 | 0.9854 |
| `adaptive_auto_v010` | 3 | 8.98 | 0.7170 | 335.5 | 0.1141 | 0.4902 | 0.9694 |
| `adaptive_auto_v020` | 3 | **15.58** | 0.5757 | 382.7 | 0.1121 | 0.4673 | 0.9731 |

### Kịch bản Stress (`document_ocr_stress_p=0.15_sigma=25`)

| Method | PSNR (dB) | SSIM | Latency (ms) | CER ↓ | WER ↓ | OCR Conf ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `no_filter` | 7.72 | 0.0619 | 0.0 | 0.3399 | 0.8914 | 0.8327 |
| `single_wiener` | 8.66 | 0.1141 | 215.7 | 0.2869 | 0.7881 | 0.8865 |
| `single_bilateral` | 7.93 | 0.0742 | 214.4 | 0.3348 | 0.8848 | 0.8784 |
| `single_nlm` | 7.91 | 0.1500 | 627.0 | 0.5753 | 0.9144 | 0.7991 |
| `adaptive_auto_v010` | 9.74 | 0.8502 | 749.5 | 0.1890 | **0.6716** | 0.9118 |
| `adaptive_auto_v020` | **19.04** | 0.7613 | 839.8 | **0.1853** | 0.6936 | **0.9193** |

### OCR theo Ngôn ngữ (`ocr_by_language`: EN vs VI)

| Language | Documents | Method | Evaluations | CER ↓ | WER ↓ | OCR Conf ↑ |
|---|---|---|---:|---:|---:|---:|
| **EN** | `doc_en_stamp_05.png`, `doc_en_table_04.png` | `no_filter` | 14 | 0.0695 | 0.2538 | 0.9576 |
| **EN** | `doc_en_stamp_05.png`, `doc_en_table_04.png` | `adaptive_auto_v010` | 14 | 0.0216 | 0.1601 | 0.9827 |
| **EN** | `doc_en_stamp_05.png`, `doc_en_table_04.png` | `adaptive_auto_v020` | 14 | **0.0183** | **0.1443** | **0.9835** |
| **VI** | `doc_vi_invoice_01.png`, `doc_vi_note_02.png` | `no_filter` | 14 | 0.2428 | 0.8857 | 0.9469 |
| **VI** | `doc_vi_invoice_01.png`, `doc_vi_note_02.png` | `adaptive_auto_v010` | 14 | 0.2313 | **0.8701** | 0.9429 |
| **VI** | `doc_vi_invoice_01.png`, `doc_vi_note_02.png` | `adaptive_auto_v020` | 14 | **0.2304** | 0.8702 | **0.9467** |

> **Lưu ý giới hạn mô hình OCR (`PP-OCRv4 ch` trên tiếng Việt):** Gói `rapidocr-onnxruntime` mặc định sử dụng mô hình nhận dạng `PP-OCRv4 ch` (Trung/Anh). Mô hình đọc chính xác chữ Latin & số tiếng Anh (`EN`, giúp `adaptive_auto_v020` giảm CER từ `0.0695` xuống `0.0183`), nhưng chưa được huấn luyện đầy đủ dấu thanh & dấu phụ tiếng Việt (`VI`) nên thường xuyên rơi/nhầm dấu tiếng Việt, khiến baseline CER/WER trên `VI` cao độc lập với chất lượng khử nhiễu.

---

## 6. Tài liệu kỹ thuật chi tiết

- [Kiến trúc hệ thống & Luồng dữ liệu (`docs/architecture.md`)](docs/architecture.md)
- [Đặc tả Module & API (`docs/spec.md`)](docs/spec.md)
- [Giao thức Đánh giá & Benchmark (`docs/evaluation.md`)](docs/evaluation.md)
- [Đặc tả Giao diện Demo Studio (`docs/demo-spec.md`)](docs/demo-spec.md)
- [Hướng dẫn Triển khai & Release (`docs/deployment.md`)](docs/deployment.md)
- [Quy tắc phát triển & Nghiệm thu (`AGENTS.md`)](AGENTS.md)
