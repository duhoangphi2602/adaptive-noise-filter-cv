# Adaptive Noise Filter CV (`noise-filter-cv`)

Pipeline tự động **phân loại nhiễu ảnh số** và **định tuyến bộ lọc thích nghi** (Adaptive Noise Classification & Filtering Pipeline), phát triển cho môn học & nghiên cứu Xử lý ảnh số (Digital Image Processing).

> **Trạng thái hiện tại (`v0.1.0`):** Dự án đang ở giai đoạn hoàn thiện bộ khung, môi trường và đặc tả kỹ thuật (`docs/`). Phần lớn module xử lý cốt lõi (`pipeline.py`, `classifier/`, `filters/`, `postprocessing/`, `metrics/`, `tests/`) được thiết kế theo đặc tả trong [`docs/spec.md`](docs/spec.md).

---

## 1. Mục tiêu & Tính năng thiết kế

- **Phân loại nhiễu đa nhãn (Multi-label Noise Detection):** Phát hiện nhiễu xung **Salt & Pepper**, ước lượng mức nhiễu **Gaussian ($\hat{\sigma}$)** bằng Wavelet MAD / phương sai cục bộ trên patch phẳng, và nhận diện chuỗi ảnh **Burst** (`min_frames >= 3`).
- **Xử lý nhiễu hỗn hợp tuần tự:** Khi ảnh chứa cả Salt & Pepper và Gaussian, pipeline chạy **Adaptive Median** trước để loại đốm xung, ước lượng lại $\hat{\sigma}$, rồi mới lọc Gaussian nhằm tránh loang đốm nhiễu.
- **Định tuyến bộ lọc thông minh (`auto` + manual override):** Tự động chọn giữa **Wiener**, **Bilateral**, hoặc **Non-Local Means (NLM)** dựa trên $\hat{\sigma}$, đồng thời hỗ trợ ép thủ công từng bộ lọc để benchmark.
- **Chế độ Burst với Fallback:** Căn chỉnh đa khung hình bằng `ORB + Homography` và tự động fallback sang `Phase Correlation` / `Template Matching` khi ảnh quá nhiễu không đủ keypoint.
- **Hậu xử lý có kiểm soát:** Tùy chọn **CLAHE** (cân bằng kênh L trong không gian màu LAB) đặt **sau** bước khử nhiễu để tránh khuếch đại nhiễu, kết hợp **Unsharp Mask / Laplacian** làm sắc nét có ngưỡng.

---

## 2. Cấu trúc thư mục

```text
adaptive-noise-filter-cv/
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
│       ├── pipeline.py           # (Spec) AdaptiveNoiseFilterPipeline & CLI
│       ├── classifier/           # (Spec) NoiseClassifier, NoiseType
│       ├── filters/              # (Spec) Adaptive Median, Wiener, Bilateral, NLM, Burst
│       ├── preprocessing/
│       │   └── clahe.py          # Hàm apply_clahe (2D gray / 3D BGR-LAB)
│       ├── postprocessing/       # (Spec) Unsharp Mask & Laplacian sharpening
│       └── metrics/              # (Spec) PSNR, SSIM, Latency benchmarking
├── tests/                        # Unit & integration tests (pytest)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── uv.lock
```

---

## 3. Cài đặt môi trường

Dự án sử dụng **`uv`** để quản lý môi trường ảo `.venv/` cục bộ trong thư mục project (không cài gói ra Python hệ điều hành).

### Cách 1: Chạy cục bộ với `uv` (Khuyến nghị khi phát triển)

```bash
# Tạo .venv và cài đặt toàn bộ dependencies + dev tools theo uv.lock
uv sync --extra dev

# Chạy kiểm thử (sau khi triển khai tests/)
uv run pytest

# Kiểm tra lint / format với ruff
uv run ruff check src/ tests/
```

### Cách 2: Chạy qua Docker / Docker Compose

```bash
# Build & chạy test suite trong container
docker compose up --build app

# Mở JupyterLab tại http://localhost:8888
docker compose up jupyter
```

---

## 4. Hướng dẫn sử dụng dự kiến (Target API & CLI)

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
```

---

## 5. Tài liệu kỹ thuật chi tiết

- [Kiến trúc hệ thống & Luồng dữ liệu (`docs/architecture.md`)](docs/architecture.md)
- [Đặc tả Module & API (`docs/spec.md`)](docs/spec.md)
- [Giao thức Đánh giá & Benchmark (`docs/evaluation.md`)](docs/evaluation.md)
