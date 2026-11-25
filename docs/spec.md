# Đặc tả Kỹ thuật Module & API (`docs/spec.md`)

Tài liệu này định nghĩa hợp đồng giao diện (interface contract), kiểu dữ liệu, ánh xạ tham số với [`configs/default.yaml`](../configs/default.yaml) và các trường hợp biên (edge cases) cho từng module trong `src/noise_filter_cv/`.

---

## 1. Module `pipeline.py` & CLI

### 1.1. Kiểu dữ liệu trả về (`PipelineResult`)

```python
@dataclass
class PipelineResult:
    image: np.ndarray                 # Ảnh đã lọc, đúng dtype gốc (uint8 | float32)
    detected_noises: list[NoiseType]  # Danh sách loại nhiễu phát hiện (đa nhãn)
    sigma_estimate: float             # Mức nhiễu Gaussian ước lượng (thang 0..255)
    applied_filters: list[str]        # Thứ tự tên các bước/bộ lọc đã chạy
    latency_ms: float                 # Tổng thời gian xử lý (ms)
```

### 1.2. Lớp `AdaptiveNoiseFilterPipeline`

- **`__init__(self, config: dict[str, Any])`**
- **`@classmethod from_yaml(cls, config_path: str | Path) -> AdaptiveNoiseFilterPipeline`**
- **`run(self, input_data: np.ndarray | list[np.ndarray], gaussian_mode: str | None = None, enable_clahe: bool | None = None) -> PipelineResult`**
  - `input_data`: 1 ảnh `(H, W)` / `(H, W, 3)` hoặc list nhiều frame cùng kích thước cho Burst Mode.
  - `gaussian_mode`: Ghi đè chế độ định tuyến (`"auto"`, `"wiener"`, `"bilateral"`, `"nlm"`). Nếu `None`, đọc từ config.
  - `enable_clahe`: Ghi đè cờ bật/tắt CLAHE sau khử nhiễu.

### 1.3. CLI Entrypoint (`python -m noise_filter_cv.pipeline`)

| Tham số | Bắt buộc | Mô tả |
|---|---|---|
| `--input` | Có | Đường dẫn tới 1 file ảnh hoặc thư mục ảnh |
| `--output` | Có | Đường dẫn file hoặc thư mục lưu kết quả |
| `--config` | Không | Đường dẫn file YAML (mặc định `configs/default.yaml`) |
| `--gaussian-mode` | Không | `auto \| wiener \| bilateral \| nlm` |
| `--clahe` | Không | Cờ bật CLAHE sau khử nhiễu |
| `--burst` | Không | Coi các ảnh trong thư mục `--input` là 1 chuỗi burst |

---

## 2. Module `classifier/detector.py`

### 2.1. `NoiseType` (Enum)
- `CLEAN`: Không phát hiện nhiễu vượt ngưỡng.
- `SALT_PEPPER`: Nhiễu xung muối tiêu.
- `GAUSSIAN`: Nhiễu cộng Gaussian.
- `MIXED`: Xuất hiện đồng thời `SALT_PEPPER` và `GAUSSIAN`.
- `BURST`: Đầu vào là chuỗi đa khung hình (`len(frames) >= min_frames`).

### 2.2. `NoiseClassifier`
- **`detect(self, image: np.ndarray) -> NoiseReport`** (hoặc trả về danh sách nhãn + `sigma` + `sp_ratio`):
  - **Phát hiện Salt & Pepper:**
    - Tìm pixel cực trị: `<= extreme_low` (`5`) hoặc `>= extreme_high` (`250`) trên thang `0–255`.
    - So sánh độ lệch với median cục bộ (`3x3`): nếu `|pixel - local_median| >= median_diff_threshold` (`40`), đánh dấu pixel nhiễu xung.
    - Nếu tỉ lệ pixel nhiễu `>= min_noise_ratio` (`0.005`), gắn nhãn `SALT_PEPPER`.
  - **Ước lượng nhiễu Gaussian ($\hat{\sigma}$):**
    - Dùng **Wavelet MAD** (Haar 2D detail subband `HH1`: $\hat{\sigma} = \text{median}(|HH_1|) / 0.6745$) kết hợp kiểm tra phương sai cục bộ trên các patch phẳng kích thước `patch_size` (`16`).
    - Nếu $\hat{\sigma} \ge \text{min\_sigma}$ (`4.0`), gắn nhãn `GAUSSIAN`.
  - **Phân loại hỗn hợp:** Nếu thỏa cả hai điều kiện trên, ghi nhận đồng thời để Pipeline chạy khử tuần tự.

---

## 3. Module `filters/`

Mỗi bộ lọc nhận ảnh `float32 [0, 1]` (2D hoặc 3D BGR) và trả về `float32 [0, 1]` cùng shape.

| File / Hàm dự kiến | Tham số từ `configs/default.yaml` | Ghi chú kỹ thuật |
|---|---|---|
| `adaptive_median.py` (`adaptive_median_filter`) | `initial_window: 3`, `max_window: 7` | Mở rộng cửa sổ động tại pixel nghi ngờ nhiễu xung; giữ nguyên pixel không nhiễu để bảo toàn chi tiết |
| `wiener.py` (`wiener_filter`) | `kernel_size: 5` | Lọc Wiener cục bộ (ước lượng mean/variance vùng lân cận, xử lý từng kênh nếu là ảnh BGR) |
| `bilateral.py` (`bilateral_filter`) | `d: 9`, `sigma_color: 75`, `sigma_space: 75` | Wrapper `cv2.bilateralFilter` bảo toàn cạnh |
| `nlm.py` (`nlm_filter`) | `h: 10`, `template_window_size: 7`, `search_window_size: 21` | Wrapper `cv2.fastNlMeansDenoising` / `fastNlMeansDenoisingColored` (ép `uint8` cục bộ nếu cần) |
| `burst.py` (`align_and_merge_burst`) | `max_features: 1000`, `good_match_ratio: 0.15` | `ORB + Homography`; fallback `Phase Correlation` / `Template Matching` khi thiếu keypoint/inliers |

---

## 4. Module `preprocessing/` & `postprocessing/`

### 4.1. `preprocessing/clahe.py` (Đã có)
- Hàm `apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8))` hiện nhận `uint8` (2D gray hoặc 3D BGR, cân bằng kênh `L` trong không gian màu `LAB`).
- Trong Pipeline, `apply_clahe` được gọi qua adapter chuyển `float32 [0, 1] -> uint8 -> float32 [0, 1]` ở bước **tùy chọn sau khử nhiễu**.

### 4.2. `postprocessing/sharpening.py` (Spec)
- **`sharpen_image(image: np.ndarray, method: str = "unsharp_mask", amount: float = 1.2, radius: float = 1.0, threshold: int = 2) -> np.ndarray`**
  - Hỗ trợ `"unsharp_mask"` (làm mờ Gaussian theo `radius`, chỉ cộng phần chi tiết khi biên độ vượt `threshold / 255.0` kiểu Soft Coring để không khuếch đại nhiễu ở vùng phẳng) và `"laplacian"`.
  - Bỏ qua nếu `postprocessing.sharpening.enabled` là `false`.

---

## 5. Module `metrics/` (Spec)

- **`compute_psnr(clean: np.ndarray, denoised: np.ndarray) -> float`**
- **`compute_ssim(clean: np.ndarray, denoised: np.ndarray) -> float`**
- **`measure_latency(fn, *args, warmup: int = 1, repeats: int = 5) -> dict`**

---

## 6. Mở rộng cấu hình dự kiến cho `configs/default.yaml`

Các khóa hiện có trong [`configs/default.yaml`](../configs/default.yaml) được giữ nguyên 100%. Khi triển khai code, sẽ bổ sung các khóa sau:

```yaml
# (Bổ sung dự kiến khi implement)
filters:
  gaussian_router:
    mode: "auto"            # auto | wiener | bilateral | nlm
    nlm_sigma_threshold: 12.0
  burst_alignment:
    min_inliers: 10
    fallback_method: "phase_correlation"  # phase_correlation | template_matching

postprocessing:
  clahe:
    enabled: false          # Bật thủ công hoặc tự động khi ảnh thiếu sáng sau denoise
    clip_limit: 2.0
    tile_grid_size: [8, 8]
```

---

## 7. Trường hợp biên (Edge Cases) cần kiểm soát

1. **Ảnh sạch (`CLEAN`):** Không chạy bộ lọc khử nhiễu để tránh làm mờ chi tiết gốc; chỉ chạy hậu xử lý nếu được bật tường minh.
2. **Ảnh kích thước nhỏ (`H < 21` hoặc `W < 21`):** Với NLM (`search_window_size: 21`) hoặc `patch_size: 16`, tự động kẹp kích thước cửa sổ không vượt quá kích thước ảnh hoặc trả về thông báo lỗi rõ ràng.
3. **Ảnh 1 kênh có shape `(H, W, 1)`:** Chuẩn hóa về `(H, W)` trước khi xử lý hoặc giữ nhất quán shape đầu ra.
4. **Chuỗi Burst không đồng nhất kích thước / không đủ frame:** Nếu `< min_frames`, tự động hạ cấp về xử lý single-frame (lấy frame đầu hoặc frame sắc nét nhất) và ghi cảnh báo trong `applied_filters`. Nếu các frame khác shape, raise `ValueError`.
5. **Ảnh hằng số (toàn 0 hoặc toàn 255):** Tránh chia cho 0 trong `PSNR`, `Wavelet MAD`, và chuẩn hóa tương phản.
