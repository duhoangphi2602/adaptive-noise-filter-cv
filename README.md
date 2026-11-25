# Adaptive Noise Filter CV (`noise-filter-cv`)

Pipeline tự động **phân loại nhiễu ảnh số** và **định tuyến bộ lọc thích nghi** (Adaptive Noise Classification & Filtering Pipeline), phát triển cho môn học & nghiên cứu Xử lý ảnh số (Digital Image Processing).

> **Trạng thái hiện tại (`v0.1.0`):** Đã hoàn thiện toàn bộ các module cốt lõi (`pipeline.py`, `classifier/`, `filters/`, `preprocessing/`, `postprocessing/`, `metrics/`), bộ unit test (`pytest`), benchmark suite (`metrics/benchmark.py`), đồng bộ phụ thuộc đa nền tảng (`uv.lock`, `requirements.txt`) và GitHub Actions CI/CD (`.github/workflows/ci.yml`) trên cả Linux & Windows.

---

## 1. Mục tiêu & Tính năng thiết kế

- **Phân loại nhiễu đa nhãn (Multi-label Noise Detection):** Phát hiện nhiễu xung **Salt & Pepper**, ước lượng mức nhiễu **Gaussian ($\hat{\sigma}$)** bằng 2D Haar Wavelet MAD kết hợp phương sai cục bộ trên patch phẳng, và nhận diện chuỗi ảnh **Burst** (`min_frames >= 3`).
- **Xử lý nhiễu hỗn hợp tuần tự:** Khi ảnh chứa cả Salt & Pepper và Gaussian, pipeline chạy **Adaptive Median** trước để loại đốm xung, ước lượng lại $\hat{\sigma}$, rồi mới lọc Gaussian nhằm tránh loang đốm nhiễu.
- **Định tuyến bộ lọc thông minh (`auto` + manual override):** Tự động chọn giữa **Wiener**, **Bilateral**, hoặc **Non-Local Means (NLM)** dựa trên $\hat{\sigma}$, đồng thời hỗ trợ ép thủ công từng bộ lọc để benchmark.
- **Chế độ Burst với Fallback:** Căn chỉnh đa khung hình bằng `ORB + Homography` và tự động fallback sang `Phase Correlation` / `Template Matching` khi ảnh quá nhiễu không đủ keypoint.
- **Hậu xử lý có kiểm soát:** Tùy chọn **CLAHE** (cân bằng kênh L trong không gian màu LAB) đặt **sau** bước khử nhiễu để tránh khuếch đại nhiễu, kết hợp **Unsharp Mask / Laplacian** làm sắc nét có ngưỡng.

---

## 2. Cấu trúc thư mục

```text
adaptive-noise-filter-cv/
├── .github/workflows/ci.yml      # CI/CD: Ruff, Pytest (Linux & Windows), Docker Build
├── configs/
│   └── default.yaml              # Cấu hình tham số mặc định cho toàn pipeline
├── data/
│   ├── raw/                      # Ảnh gốc sạch (ground truth)
│   ├── synthetic/                # Ảnh tổng hợp nhiễu để benchmark
│   └── outputs/                  # Kết quả đầu ra & báo cáo đánh giá
├── docs/
│   ├── architecture.md           # Kiến trúc luồng dữ liệu & quy ước kỹ thuật
│   ├── spec.md                   # Đặc tả API từng module & ánh xạ config
│   └── evaluation.md             # Giao thức benchmark, metrics & chống data leakage
├── notebooks/                    # Jupyter notebooks thử nghiệm & trực quan hóa
├── src/
│   └── noise_filter_cv/
│       ├── __init__.py
│       ├── pipeline.py           # AdaptiveNoiseFilterPipeline & CLI
│       ├── classifier/           # NoiseClassifier, NoiseType, NoiseReport
│       ├── filters/              # Adaptive Median, Wiener, Bilateral, NLM, Burst
│       ├── preprocessing/
│       │   └── clahe.py          # Hàm apply_clahe (2D gray / 3D BGR-LAB)
│       ├── postprocessing/       # Unsharp Mask & Laplacian sharpening
│       └── metrics/              # PSNR, SSIM, Latency & Benchmark suite
├── tests/                        # Unit & integration tests (pytest)
├── AGENTS.md                     # Quy tắc verify, nghiệm thu & review cho coding agents
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt              # Export từ uv.lock cho pip (runtime)
├── requirements-dev.txt          # Export từ uv.lock cho pip (dev + test + lint)
├── uv.lock                       # Lockfile chuẩn đa nền tảng (Linux / Windows / macOS)
├── .gitattributes                # Chuẩn hóa line ending LF/CRLF giữa Windows & Linux
└── .editorconfig                 # Quy chuẩn format chung cho IDE/Editor
```

---

## 3. Cài đặt môi trường

Dự án sử dụng **`uv`** + `uv.lock` để quản lý môi trường ảo `.venv/` cục bộ trong thư mục project (không cài gói ra Python hệ điều hành), đồng thời cung cấp `requirements.txt` / `requirements-dev.txt` cho môi trường dùng `pip` truyền thống. Yêu cầu **Python >= 3.10**.

### Cách 1: Dùng `uv` (Khuyến nghị — đồng bộ 100% theo `uv.lock`)

**Linux / macOS (Bash):**

```bash
# Cài uv nếu chưa có: curl -LsSf https://astral.sh/uv/install.sh | sh
uv sync --extra dev

# Chạy unit tests & coverage
uv run pytest -v --cov=noise_filter_cv --cov-report=term-missing

# Kiểm tra lint với ruff
uv run ruff check src/ tests/
```

**Windows (PowerShell):**

```powershell
# Cài uv nếu chưa có
irm https://astral.sh/uv/install.ps1 | iex

# Tạo .venv cục bộ và cài đặt dependencies + dev tools theo uv.lock
uv sync --extra dev

# Chạy unit tests & coverage
uv run pytest -v --cov=noise_filter_cv --cov-report=term-missing

# Kiểm tra lint với ruff
uv run ruff check src/ tests/
```

### Cách 2: Dùng `python -m venv` + `pip` (`requirements-dev.txt`)

Phù hợp nếu máy chưa cài `uv`:

**Linux / macOS (Bash):**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -e . --no-deps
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

result = pipeline.run(image)
denoised_image = result.image
print(result.detected_noises, result.applied_filters, result.sigma_estimate)
```

### CLI

```bash
# Lọc một ảnh hoặc thư mục ảnh với chế độ tự động
uv run python -m noise_filter_cv.pipeline --input data/synthetic/ --output data/outputs/ --config configs/default.yaml

# Ép bộ lọc cụ thể để benchmark (wiener | bilateral | nlm)
uv run python -m noise_filter_cv.pipeline --input data/synthetic/sample.png --output data/outputs/ --gaussian-mode nlm

# Chạy bộ Benchmark & Ablation (thêm --quick để chạy smoke check nhanh)
uv run python -m noise_filter_cv.metrics.benchmark --quick
uv run python -m noise_filter_cv.metrics.benchmark
```

*(Nếu dùng `venv` + `pip` đã kích hoạt `.venv`, có thể bỏ tiền tố `uv run` và gọi trực tiếp `python -m ...`.)*

---

## 5. Tài liệu kỹ thuật chi tiết

- [Kiến trúc hệ thống & Luồng dữ liệu (`docs/architecture.md`)](docs/architecture.md)
- [Đặc tả Module & API (`docs/spec.md`)](docs/spec.md)
- [Giao thức Đánh giá & Benchmark (`docs/evaluation.md`)](docs/evaluation.md)
- [Quy tắc phát triển & Nghiệm thu (`AGENTS.md`)](AGENTS.md)
