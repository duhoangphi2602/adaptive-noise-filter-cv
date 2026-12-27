# Adaptive Noise Filter CV (`noise-filter-cv`)

Pipeline tự động **phân loại nhiễu ảnh số**, **hiệu chỉnh hình học & phục hồi tài liệu cho OCR**, và **ứng dụng trực quan X-Ray Studio** (**`v0.3.0` — UX Polish, Geometry, Vietnamese OCR & Batch PDF**), phát triển cho môn học & nghiên cứu Xử lý ảnh số (Digital Image Processing).

> **Trạng thái hiện tại (`v0.3.0`):** Phát triển trên nền tảng `v0.2.0` (`M1–M5`), bổ sung **Package A (UX & Polish)** cho Demo Studio (`Loupe 32–256 px` / `2x–4x` / nhảy vùng nội dung chữ, thanh kéo **Split Comparison**, chuẩn hóa `width="stretch"`, `CHANGELOG.md`) và **Package B (Classical DIP Geometry, Vietnamese OCR & Batch PDF)** gồm `deskew_document` (`±15°`) & `correct_perspective` (`enabled: false` mặc định), hồ sơ OCR tiếng Việt có dấu `PP-OCRv6 vi` (`vi_v6` xác thực SHA-256), cùng Tab 4 **Batch & Multi-Page PDF** (`pypdfium2` + xuất Multi-Page PDF / Batch ZIP). Giữ 100% tương thích ngược với `v0.1.0`/`v0.2.0`, `uv.lock` và `requirements*.txt` đồng bộ cho Linux & Windows CI.

---

## 1. Mục tiêu & Kiến trúc (`v0.1.0` → `v0.3.0`)

- **Phân loại nhiễu đa nhãn & An toàn cho tài liệu (`M1` — `classifier/detector.py`):**
  - Phát hiện nhiễu xung **Salt & Pepper** với bộ lọc nét chữ liên thông (tách pixel S&P cô lập khỏi nét chữ mảnh/dấu tiếng Việt, có bypass ở mật độ nhiễu cao `p >= 0.05`).
  - Ước lượng mức nhiễu **Gaussian ($\hat{\sigma}$)** bằng 2D Haar Wavelet MAD kết hợp phương sai cục bộ trên patch phẳng (loại bỏ lề trắng/viền đen bão hòa), kèm thống kê độ sáng/tương phản `noise_stats`.
- **Hiệu chỉnh hình học tài liệu cổ điển (`v0.3.0` — `preprocessing/geometry.py`, opt-in):**
  - **`correct_perspective`:** Phát hiện khung tứ giác 4 góc (`Canny` + `approxPolyDP`, có bộ lọc bỏ bảng/khung trên lề giấy trắng) và nắn phối cảnh homography (`enabled: false` mặc định; fallback giữ nguyên ảnh khi không có khung 4 góc rõ ràng).
  - **`deskew_document`:** Ước lượng góc nghiêng `±15°` qua Hough / Projection Profile / `minAreaRect`, chạy **sau** `adaptive_median` để tránh nội suy `INTER_CUBIC` làm nhòe xung S&P.
- **Xử lý nhiễu hỗn hợp tuần tự & Định tuyến thông minh:**
  - Khi ảnh chứa cả Salt & Pepper và Gaussian, pipeline chạy **Adaptive Median** trước để loại đốm xung (rồi mới `deskew` nếu bật), ước lượng lại $\hat{\sigma}$, rồi định tuyến tự động giữa **Wiener**, **Bilateral**, hoặc **Non-Local Means (NLM)** (hỗ trợ ép thủ công `gaussian_mode`).
- **Chế độ Burst với Fallback (`filters/burst.py`):**
  - Căn chỉnh chuỗi ảnh (`min_frames >= 3`) bằng `ORB + Homography` và tự động fallback sang `Phase Correlation` / `Template Matching` khi ảnh quá nhiễu hoặc thiếu sáng.
- **Chuẩn hóa ánh sáng nền (`M2` — `preprocessing/illumination.py`):**
  - Ước lượng và chia bản đồ bóng nền trên `float32 [0, 1]` (hoặc kênh `L` trong LAB) **sau** bước khử nhiễu để tránh khuếch đại nhiễu Gaussian tại vùng tối.
- **Hậu xử lý có kiểm soát & X-Ray Trace (`M3` — `preprocessing/clahe.py`, `postprocessing/sharpening.py`, `pipeline.py`):**
  - `CLAHE` hỗ trợ `mode: off | on | auto` đặt sau khử nhiễu/M2, kết hợp Unsharp Mask / Laplacian với soft coring.
  - Hỗ trợ `return_intermediates=True` và `step_overrides` (`burst`, `perspective`, `adaptive_median`, `deskew`, `gaussian`, `illumination`, `clahe`, `sharpening`) để xuất `intermediates`, `sp_mask`, và `telemetry`.
- **Đánh giá OCR đa hồ sơ & Ablation Benchmark (`M4` & `v0.3.0` — `metrics/ocr_eval.py`, `metrics/benchmark.py`, optional `[ocr]`):**
  - Đo `CER`, `WER`, `mean_ocr_confidence`, token diff (`diff_ocr_texts`) qua `rapidocr-onnxruntime`, hỗ trợ chọn **`ch_v4`** (`PP-OCRv4 ch`, mặc định cho EN/ZH) hoặc **`vi_v6`** (`PP-OCRv6 vi` tải lười & kiểm tra SHA-256 cho dấu tiếng Việt), cùng báo cáo `ocr_by_language` (EN vs VI) và kịch bản stress `document_ocr_stress`.
- **Document Denoising & X-Ray Studio (`M5` & `v0.3.0` — `app/`, optional `[demo]`):**
  - Ứng dụng Streamlit + Plotly tách rời hoàn toàn khỏi lõi `src/noise_filter_cv/` với **4 tab**:
    1. **Document Studio & X-Ray:** Hero preview chuyển đổi **Side-by-Side** ↔ **Split Comparison**, X-Ray gallery + phủ `sp_mask`, kính lúp `2x`/`4x` (`32–256 px`, nhảy vùng theo nội dung chữ, cảnh báo ROI trống), công tắc `Perspective`/`Deskew`, và OCR Diff (`ch_v4 | vi_v6`).
    2. **Burst Document Lab:** Căn chỉnh 3–7 frame hoặc chuỗi burst tổng hợp thiếu sáng.
    3. **Benchmark & Ablation Viewer:** Biểu đồ Plotly tương tác, bộ lọc kịch bản, In-App Quick Benchmark, và xuất `XLSX`/`CSV`/`JSON`.
    4. **Batch & Multi-Page PDF (`v0.3.0`):** Nạp hàng loạt ảnh & PDF nhiều trang (`pypdfium2`), khử nhiễu + OCR theo batch và xuất **Multi-Page PDF** hoặc **Batch ZIP** (PNG + OCR TXT/MD + `combined_ocr.txt` + `manifest.json`).

---

## 2. Cấu trúc thư mục

```text
adaptive-noise-filter-cv/
├── .github/workflows/ci.yml      # CI/CD: Ruff (src/ tests/ app/), Pytest (Linux & Windows), Docker Build
├── app/                          # Document Denoising & X-Ray Studio (Streamlit, optional [demo])
│   ├── __init__.py
│   ├── main.py                   # Entrypoint Streamlit: top nav 4 trang, onboarding gọn & anchor=False
│   ├── state.py                  # Cache pipeline & lazy-load OcrEvaluator (ch_v4 / vi_v6)
│   ├── utils.py                  # Thuần Python/NumPy/OpenCV: RGB convert, Loupe, Split HTML, PDF loader
│   ├── export_utils.py           # Xuất PNG/JPG/PDF, Multi-Page PDF, Batch ZIP, DOCX, XLSX, CSV, JSON
│   ├── components/
│   │   ├── __init__.py
│   │   ├── xray_viewer.py        # Chuỗi intermediates + stage reasoning + công tắc phủ sp_mask
│   │   ├── loupe.py              # Kính lúp 2x/4x (32–256 px, quick-jump chữ/giấy, cảnh báo ROI)
│   │   ├── split_compare.py      # Thanh kéo trượt so sánh Before/After (st.iframe)
│   │   ├── export_bar.py         # Thanh tải xuống PNG/JPG/PDF, TXT/MD/DOCX, XLSX/CSV/JSON
│   │   └── ocr_diff.py           # Chọn profile ch_v4|vi_v6 + OCR Trước/Sau + inline diff + CER/WER
│   └── tabs/
│       ├── __init__.py
│       ├── studio_xray.py        # Tab 1: Document Studio & X-Ray
│       ├── burst_lab.py          # Tab 2: Burst Document Lab
│       ├── benchmark_viewer.py   # Tab 3: Benchmark & Ablation Viewer
│       └── batch_studio.py       # Tab 4: Batch & Multi-Page PDF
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
│   ├── demo-spec.md              # Đặc tả giao diện X-Ray Studio & JSON schema
│   └── deployment.md             # Chiến lược nhánh main vs deploy/streamlit-cloud & release
├── notebooks/                    # Jupyter notebooks thử nghiệm & trực quan hóa
├── src/
│   └── noise_filter_cv/
│       ├── __init__.py
│       ├── pipeline.py           # AdaptiveNoiseFilterPipeline, PipelineResult & CLI
│       ├── classifier/           # M1: NoiseClassifier, NoiseType, NoiseReport
│       ├── filters/              # Adaptive Median, Wiener, Bilateral, NLM, Burst
│       ├── preprocessing/        # Geometry (Deskew/Perspective), M2 Illumination & M3 CLAHE
│       ├── postprocessing/       # Unsharp Mask & Laplacian sharpening (soft coring)
│       └── metrics/              # PSNR, SSIM, Latency, OcrEvaluator (ch_v4/vi_v6) & Benchmark
├── tests/                        # Unit, integration & AppTest suites (pytest)
├── AGENTS.md                     # Quy tắc verify, nghiệm thu & review cho coding agents
├── CHANGELOG.md                  # Lịch sử thay đổi theo Keep a Changelog (v0.1.0 – v0.3.0)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt              # Export từ uv.lock cho pip (core runtime, không gồm [ocr]/[demo])
├── requirements-dev.txt          # Export từ uv.lock cho pip (core + dev, không gồm [ocr]/[demo])
├── requirements-cloud.txt        # Export từ uv.lock (core + [ocr] + [demo] cho Streamlit Cloud)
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
# Cài thêm rapidocr-onnxruntime ([ocr]) và streamlit + plotly + pillow + python-docx + openpyxl + pypdfium2 ([demo])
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

# Bật thêm nắn phối cảnh 4 góc, căn thẳng trang nghiêng (±15°), và chuẩn hóa ánh sáng nền
uv run python -m noise_filter_cv.pipeline --input data/synthetic/scan.png --output data/outputs/ --perspective --deskew --illumination --clahe-mode auto

# Ép bộ lọc cụ thể để benchmark (wiener | bilateral | nlm)
uv run python -m noise_filter_cv.pipeline --input data/synthetic/sample.png --output data/outputs/ --gaussian-mode nlm

# Chạy bộ Benchmark & Ablation (--with-ocr mặc định ch_v4, hoặc --ocr-profile vi_v6 cho tiếng Việt)
uv run python -m noise_filter_cv.metrics.benchmark --quick
uv run python -m noise_filter_cv.metrics.benchmark --with-ocr
uv run python -m noise_filter_cv.metrics.benchmark --with-ocr --ocr-profile vi_v6
```

---

### 4.1. Hướng dẫn sử dụng chi tiết Tab 1 — `Document Studio & X-Ray`

Tab **`Document Studio & X-Ray`** là trang chính để phục hồi **1 ảnh tài liệu/ảnh thường**, kiểm chứng trực quan từng bước xử lý (X-Ray), soi pixel cận cảnh và so sánh chất lượng OCR Trước vs Sau. *(Thanh điều hướng 4 trang nằm ngay trên **Top Header**; thanh **Sidebar** bên trái chứa `Pipeline YAML Config` và bảng chú giải nhanh `M1`/`M2`/`M3`.)*

#### A. Bảng chi tiết từng nút & tương tác → kết quả thực tế

| Khu vực | Nút / Điều khiển | Cách dùng & Kết quả quan sát được |
|---|---|---|
| **Header & Sidebar** | `Quick Start Guide (3 Steps)` | Expander mặc định thu gọn (`expanded=False`) để đẩy ảnh `Before vs After` lên sát đầu màn hình; bấm mở để xem 3 bước nhanh. |
| **Input & Presets** | `Instructor Demo Preset` | 4 kịch bản mẫu 1-click: **`Demo: Mixed Noise + Shadow`** (`adaptive_median → bilateral → illumination_normalize → sharpen_unsharp_mask`), **`Demo: Heavy S&P + Gaussian`**, **`Demo: Low-Light Receipt`**, **`Clean Document (Auto-Skip)`** (tự bỏ qua, `Filters Run = 0`). Chỉnh tay bất kỳ slider/công tắc nào sẽ tự chuyển về **`Custom`**. |
| | `Reset to Preset` | Đưa toàn bộ slider và công tắc pipeline về đúng giá trị ban đầu của preset đang chọn. |
| | `Input Source` | **`Sample Image`** (chọn từ bộ ảnh EN/VI có sẵn, tự điền `Ground-Truth Text`) hoặc **`Upload Image`** (tải ảnh `PNG/JPG/BMP/WEBP/TIFF` của bạn; ảnh trống/lỗi hiển thị thông báo thân thiện). |
| **Synthetic Degradation** | `Salt & Pepper Impulse Ratio` (`0.00–0.30`) | Bơm đốm nhiễu trắng/đen để demo. Khi tải ảnh đã nhiễu sẵn, giữ `0.00`. |
| | `Sensor Noise Strength (σ)` (`0–50`) | Bơm nhiễu hạt mịn Gaussian (thang `0–255`). |
| | `Uneven Lighting / Shadow` | `off` / `diagonal` (bóng đèn bàn chéo) / `radial` (tối góc hướng tâm). |
| | `Noise Seed` | Giữ seed cố định để tái lập chính xác cùng một kiểu nhiễu khi so sánh. |
| **Adaptive Pipeline Controls** | `Auto-Restore v0.2.0` | **ON:** tự phân loại nhiễu & chọn bộ lọc (giữ nguyên ảnh sạch). **OFF:** tắt sạch tất cả các bước (`Filters Run = 0`, `none`). |
| | `Gaussian Denoiser Strategy` | `auto` (tự định tuyến theo $\hat{\sigma}$) hoặc ép thủ công `wiener` / `bilateral` / `nlm`. |
| | `Contrast Boost (CLAHE)` | `auto` (chỉ bật khi tối/tương phản thấp), `off`, hoặc `on` (`clahe_reason = manual_on`). |
| | `Overlay Salt & Pepper Mask on Input` | Phủ màu đỏ/tím lên các pixel bị `M1` gắn cờ S&P ngay trên ảnh Hero `Before` và ảnh `1. Input` trong X-Ray (không xóa nhầm nét chữ mảnh). |
| | `Perspective Crop` & `Deskew (±15°)` | Công tắc bật nhanh nắn phối cảnh 4 góc và xoay thẳng trang nghiêng (mặc định tắt ở `configs/default.yaml` để tương thích ngược). |
| | `Advanced Per-Step Overrides (Ablation)` | Cho phép ép `Auto` / `Force On` / `Off` riêng từng bước trong 7 bước (`0a. Perspective`, `0b. Deskew`, `1. Adaptive Median`, `2. Gaussian`, `3. Illumination`, `4. CLAHE`, `5. Sharpening`). |
| | `Ground-Truth Text` | Văn bản chuẩn (tùy chọn) để tính `CER` / `WER` ở phần OCR Diff; pipeline khử nhiễu hoàn toàn không đọc ô này. |
| **Hero Preview & Export** | `Side-by-Side` ↔ `Split Comparison` | Chuyển giữa xem 2 ảnh song song hoặc kéo trực tiếp tay cầm tròn xanh `↔` trên 1 khung ảnh (hỗ trợ phím `←`/`→`, `Home`/`End`). |
| | `Download PNG` / `JPG` / `PDF` | Tải ngay ảnh phục hồi về máy. |
| **Pixel-Accurate Magnifier Loupe** | `Auto Text Focus` / `Top Text` / `Bottom Text` / `Paper Background` | 4 nút nhảy nhanh thông minh theo mật độ nét chữ thực tế trên ảnh. Bấm `Paper Background` sẽ chủ đích soi nền giấy phẳng và hiện thông báo `blank ROI` nhẹ. |
| | `ROI Center X / Y (%)`, `Patch Size (px)`, `Zoom` | `Patch Size` hỗ trợ `32–256 px` (tự kẹp theo kích thước ảnh); đổi `Patch Size` tự căn lại tâm theo chế độ focus đang chọn. **`Zoom 2x`** hiển thị đủ `patch_px`; **`Zoom 4x`** cắt vùng tâm nhỏ hơn một nửa để phóng gần gấp đôi (khung xanh `ROI Locator` thu nhỏ theo). |
| **Pipeline X-Ray & Telemetry** | Thẻ KPI, `Stage-by-Stage Reasoning`, lưới ảnh & JSON | Hiện `Detected Noises`, `Estimated Sigma`, `Latency`, `Filters Run`, lý do chạy/bỏ qua từng tầng, dải ảnh trung gian theo đúng thứ tự thực thi, và `Pipeline Telemetry (JSON)`. |
| **OCR Comparison & Token Diff** | `OCR Model Profile` | Chọn **`Default (PP-OCRv4 ch — EN/ZH)`** (tối ưu tiếng Anh/số) hoặc **`Vietnamese Diacritics (PP-OCRv6 vi)`** (nhận đủ dấu thanh & dấu phụ tiếng Việt). |
| | Metrics & Token Diff | Hiện `Input Conf`, `Final Conf`, `CER`, `WER` (với delta màu), diff token có ký hiệu `+ / − / →` chuẩn WCAG 2.2, ô **Quick Copy OCR Result**, nút tải **`TXT` / `Markdown` / `Word (.docx)`**, và expander `Recognized Text Details`. |

#### B. Kịch bản Demo trực tiếp 3 phút cho Giảng viên (Tab 1)

1. **Chứng minh tự bảo vệ ảnh sạch (20 giây):** chọn preset **`Clean Document (Auto-Skip)`** → chỉ ra **`Detected: clean`**, **`Filters Run: 0`**, ảnh gốc được giữ nguyên không bị làm mờ.
2. **Chứng minh khử nhiễu hỗn hợp & bóng đổ (45 giây):** chọn **`Demo: Mixed Noise + Shadow`** → kéo thanh **Split Comparison** qua lại trên hóa đơn, rồi bật **`Overlay Salt & Pepper Mask on Input`** để thấy **~21.735 px** đốm nhiễu bị bắt chính xác mà nét chữ vẫn nguyên vẹn.
3. **Soi cận cảnh pixel bằng Kính lúp (30 giây):** bấm **`Bottom Text`**, tăng **`Patch Size = 128`**, đổi **`Zoom` `2x` → `4x`** để giảng viên thấy rõ độ sạch nền và độ sắc nét dòng tiền `$125.00`.
4. **Giải thích Pipeline X-Ray (30 giây):** cuộn xuống **`Stage-by-Stage Reasoning`** chỉ thứ tự `adaptive_median → bilateral → illumination_normalize → sharpen_unsharp_mask` (kèm thử gạt `Gaussian Denoiser Strategy` sang `wiener` hoặc `nlm`).
5. **Chứng minh giá trị OCR tiếng Anh & tiếng Việt (45 giây):** chỉ số liệu **`Input Conf 0.960 → Final Conf 0.985`, `CER 0.032 → 0.016`, `WER 0.161 → 0.065`** trên hóa đơn EN; sau đó đổi sang `doc_vi_invoice_01.png`, gạt **`OCR Model Profile`** từ `ch_v4` (`CER 0.212`, mất dấu) sang **`vi_v6`** (**`CER 0.082`**, đọc chuẩn `HÓA ĐƠN BÁN LẺ... Cửa hàng: Thiết bị Quang học Minh Khang`), rồi thử **Quick Copy** / **Download Word (`.docx`)**.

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

> **Lưu ý giới hạn mô hình OCR mặc định (`PP-OCRv4 ch`) & Nâng cấp `v0.3.0` (`PP-OCRv6 vi`):** Gói `rapidocr-onnxruntime` mặc định sử dụng mô hình nhận dạng `PP-OCRv4 ch` (`ch_v4`), đọc chính xác chữ Latin & số tiếng Anh (`EN`, giảm CER từ `0.0695` xuống `0.0183`) nhưng thiếu dấu thanh & dấu phụ tiếng Việt (`VI`). Từ **`v0.3.0`**, khi chọn **`vi_v6`** (`--ocr-profile vi_v6` hoặc trên UI), kết quả benchmark thực tế trên cùng tập tài liệu (`seed = 42`, `rapidocr-onnxruntime==1.4.4`) cải thiện rõ rệt trên tiếng Việt:
> - Trên tài liệu gốc sạch: `doc_vi_invoice_01.png` CER giảm từ `0.2123` (`ch_v4`) xuống **`0.0822`** (`vi_v6`); `doc_vi_note_02.png` CER giảm từ `0.2839` (`ch_v4`) xuống **`0.0452`** (`vi_v6`, WER từ `0.9091` xuống **`0.2424`**).
> - Trên toàn bộ 14 lượt đánh giá suy biến `VI` (`ocr_by_language.vi`): `adaptive_auto_v020` với `vi_v6` giảm lỗi tiếng Việt từ `no_filter` (`CER = 0.1118`, `WER = 0.4701`) xuống **`CER = 0.0520`**, **`WER = 0.2601`**, **`OCR Conf = 0.9165`** (so với `CER = 0.2304` / `WER = 0.8702` khi dùng `ch_v4`).

---

## 6. Tài liệu kỹ thuật chi tiết

- [Kịch bản Demo & Use Cases theo từng Tab (`docs/demo-guides/README.md`)](docs/demo-guides/README.md)
- [Kiến trúc hệ thống & Luồng dữ liệu (`docs/architecture.md`)](docs/architecture.md)
- [Đặc tả Module & API (`docs/spec.md`)](docs/spec.md)
- [Giao thức Đánh giá & Benchmark (`docs/evaluation.md`)](docs/evaluation.md)
- [Đặc tả Giao diện Demo Studio (`docs/demo-spec.md`)](docs/demo-spec.md)
- [Hướng dẫn Triển khai & Release (`docs/deployment.md`)](docs/deployment.md)
- [Lịch sử phiên bản (`CHANGELOG.md`)](CHANGELOG.md)
- [Quy tắc phát triển & Nghiệm thu (`AGENTS.md`)](AGENTS.md)
