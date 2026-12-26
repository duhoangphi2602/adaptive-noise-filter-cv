# Đặc tả Kỹ thuật Module & API (`docs/spec.md`)

Tài liệu này định nghĩa hợp đồng giao diện (interface contract), công thức thuật toán, kiểu dữ liệu, ánh xạ tham số với [`configs/default.yaml`](../configs/default.yaml) và các trường hợp biên (edge cases) cho `src/noise_filter_cv/` (**v0.2.0**, tương thích ngược 100% với v0.1.0).

> [!NOTE]
> Các hằng số heuristic chưa có slide môn học local đối chiếu được đánh dấu `[NEED-COURSE-CHECK]` để Tech Lead kiểm tra lại trước khi chốt ngưỡng cuối cùng.

---

## 1. Module `pipeline.py` & CLI (M3)

### 1.1. Kiểu dữ liệu trả về (`PipelineResult`)

```python
@dataclass
class PipelineResult:
    image: np.ndarray                                   # Ảnh đã lọc, đúng orig_dtype (uint8 | float32) & shape gốc
    detected_noises: list[NoiseType]                    # Danh sách loại nhiễu phát hiện (đa nhãn)
    sigma_estimate: float                               # Mức nhiễu Gaussian ước lượng cuối cùng (thang 0..255)
    applied_filters: list[str]                          # Thứ tự tên các bước/bộ lọc đã chạy
    latency_ms: float                                   # Tổng thời gian xử lý (ms)
    # --- Mở rộng v0.2.0 (tất cả có default None để tương thích ngược v0.1.0) ---
    sp_mask: np.ndarray | None = None                   # bool (H, W) khi return_intermediates=True
    intermediates: dict[str, np.ndarray] | None = None  # Ảnh trung gian theo đúng thứ tự, đúng orig_dtype
    telemetry: dict[str, Any] | None = None             # Metadata chẩn đoán (stats độ sáng, lý do auto-CLAHE, burst method)
```

### 1.2. Lớp `AdaptiveNoiseFilterPipeline`

- **`__init__(self, config: dict[str, Any] | None = None) -> None`**
- **`@classmethod from_yaml(cls, config_path: str | Path) -> AdaptiveNoiseFilterPipeline`**
- **`run(self, input_data: np.ndarray | list[np.ndarray], gaussian_mode: str | None = None, enable_clahe: bool | None = None, return_intermediates: bool = False, step_overrides: dict[str, bool] | None = None) -> PipelineResult`**
  - `input_data`: 1 ảnh `(H, W)` / `(H, W, 1)` / `(H, W, 3)` hoặc list nhiều frame cùng kích thước cho Burst Mode.
  - `gaussian_mode`: Ghi đè chế độ định tuyến (`"auto"`, `"wiener"`, `"bilateral"`, `"nlm"`). Nếu `None`, đọc từ config.
  - `enable_clahe`: Ghi đè cờ bật/tắt CLAHE sau khử nhiễu (`True` / `False`). Nếu `None`, áp dụng quy tắc `clahe.mode`.
  - `return_intermediates`: Mặc định `False` (không cấp phát dict/mask trung gian, giữ nguyên chi phí v0.1.0). Khi `True`:
    - `intermediates` chứa các key có mặt theo đúng thứ tự thực thi: `"input"`, `"burst_merged"`, `"adaptive_median"`, `"gaussian_denoised"`, `"illumination_normalized"`, `"clahe"`, `"sharpened"`, `"final"`.
    - Mọi array trong `intermediates` được khôi phục qua `_restore_output_image(..., orig_dtype, has_singleton_channel)`.
    - `sp_mask` được gán bản sao boolean 2D `(H, W)` (chỉ `None` nếu ảnh đầu vào rỗng).
    - `telemetry` chứa dict chẩn đoán:
      ```python
      {
          "burst_method": str | None,
          "noise_stats": {
              "mean_brightness": float,
              "contrast_std": float,
              "dynamic_range": float,
              "low_light_ratio": float,
              "saturated_border_ratio": float,
          },
          "clahe_mode": str,              # "off" | "on" | "auto"
          "clahe_triggered": bool,
          "clahe_reason": str | None,     # ví dụ "override" | "manual_on" | "auto_low_brightness" | "auto_low_contrast" | "auto_low_light_ratio" | None
          "illumination_applied": bool,
          "step_overrides": dict[str, bool],
      }
      ```
  - `step_overrides`: `dict[str, bool] | None` cho phép bật/tắt từng bước từ UI/experiment.
    - Tập key hợp lệ: `{"burst", "adaptive_median", "gaussian", "illumination", "clahe", "sharpening"}`.
    - Nếu truyền key ngoài tập hợp lệ: `raise ValueError(...)`.
    - Hành vi khi giá trị là `False`: bỏ qua bước tương ứng dù config/detector bật.
    - Hành vi khi giá trị là `True`: ép chạy bước tương ứng (với `"burst"` vẫn yêu cầu `len(frames) >= 2` và là `list`).

### 1.3. Quy tắc định tuyến `clahe.mode` (`off | on | auto`)

Thứ tự ưu tiên quyết định `clahe_active`:
1. Nếu `step_overrides` có key `"clahe"`: dùng trực tiếp `bool(step_overrides["clahe"])`.
2. Else nếu `enable_clahe is not None`: dùng trực tiếp `bool(enable_clahe)`.
3. Else đọc `mode = str(clahe_cfg.get("mode", "off"))` (nếu mode không thuộc `{"off", "on", "auto"}`, raise `ValueError`):
   - `"on"` → luôn bật (`clahe_reason = "manual_on"`).
   - `"off"` → giữ tương thích v0.1.0: dùng `bool(clahe_cfg.get("enabled", False))`.
   - `"auto"` → đo thống kê trên ảnh `gray_255` **ngay trước bước CLAHE** (sau khử nhiễu và sau M2 nếu M2 bật). Không kích hoạt trên ảnh hằng số (`dynamic_range < 1e-3`). Ngược lại, kích hoạt nếu thỏa **ít nhất một** điều kiện `[NEED-COURSE-CHECK]`:
     - `mean_brightness < auto_brightness_threshold` (mặc định `110.0` trên thang `0–255`), hoặc
     - `contrast_std < auto_contrast_threshold and (p99 - p1) < auto_p99_p1_threshold` (mặc định `contrast_std < 35.0` **và** `(p99 - p1) < 120.0` trên thang `0–255`, tránh kích hoạt thừa trên trang tài liệu sạch ít chữ), hoặc
     - `low_light_ratio >= auto_low_light_ratio` (mặc định `0.35`, tỉ lệ pixel `< 60.0` trên thang `0–255`).

### 1.4. CLI Entrypoint (`python -m noise_filter_cv.pipeline`)

| Tham số | Bắt buộc | Mô tả |
|---|---|---|
| `--input` | Có | Đường dẫn tới 1 file ảnh hoặc thư mục ảnh |
| `--output` | Có | Đường dẫn file hoặc thư mục lưu kết quả |
| `--config` | Không | Đường dẫn file YAML (mặc định `configs/default.yaml`) |
| `--gaussian-mode` | Không | `auto \| wiener \| bilateral \| nlm` |
| `--clahe` | Không | Cờ bật CLAHE sau khử nhiễu |
| `--burst` | Không | Coi các ảnh trong thư mục `--input` là 1 chuỗi burst |
| `--illumination` | Không | Bật chuẩn hóa ánh sáng nền (M2) |
| `--clahe-mode` | Không | `off \| on \| auto` |

---

## 2. Module `classifier/detector.py` (M1 — Document-Safe Classifier)

### 2.1. `NoiseType` (Enum)
Giữ nguyên 100% giá trị v0.1.0:
- `CLEAN = "clean"`
- `SALT_PEPPER = "salt_pepper"`
- `GAUSSIAN = "gaussian"`
- `MIXED = "mixed"`
- `BURST = "burst"`

### 2.2. Schema `NoiseReport` (Tương thích ngược v0.1.0)

```python
@dataclass(frozen=True)
class NoiseReport:
    labels: list[NoiseType]
    sigma_estimate: float
    salt_pepper_ratio: float
    is_clean: bool
    # --- Mở rộng v0.2.0 (tất cả có default để tương thích ngược v0.1.0) ---
    sp_mask: np.ndarray | None = None          # bool (H, W) khi detect(..., return_mask=True)
    mean_brightness: float = 0.0               # Trung bình độ sáng thang 0..255
    contrast_std: float = 0.0                  # Độ lệch chuẩn độ sáng thang 0..255
    dynamic_range: float = 0.0                 # p95 - p5 thang 0..255
    low_light_ratio: float = 0.0               # Tỉ lệ pixel < 60.0 thang 0..255
    saturated_border_ratio: float = 0.0        # Tỉ lệ patch bị loại do bão hòa biên [0, 1]
```

### 2.3. Chữ ký `NoiseClassifier`
- **`detect_salt_pepper(self, gray_255: np.ndarray) -> tuple[bool, float]`** (giữ nguyên signature v0.1.0)
- **`detect_salt_pepper_mask(self, gray_255: np.ndarray) -> tuple[bool, float, np.ndarray]`** *(mới)* — trả về `(has_sp, ratio, sp_mask)` với `sp_mask.dtype == np.bool_` và `sp_mask.shape == gray_255.shape`.
- **`estimate_gaussian_sigma(self, gray_255: np.ndarray) -> float`**
- **`estimate_gaussian_sigma_image(self, image: np.ndarray) -> float`**
- **`compute_luminance_stats(self, gray_255: np.ndarray) -> dict[str, float]`** *(mới)* — trả về 5 khóa: `mean_brightness`, `contrast_std`, `dynamic_range` (`p95 - p5`), `p99_p1_range` (`p99 - p1`), `low_light_ratio`.
- **`detect(self, image: np.ndarray, *, return_mask: bool = False) -> NoiseReport`** (giữ tương thích ngược lời gọi `detect(image)`).

### 2.4. Thuật toán phân biệt pixel S&P cô lập vs nét chữ mảnh / dấu tiếng Việt `[NEED-COURSE-CHECK]`

Trên ảnh grayscale `G` chuẩn thang `0–255` (`float32`):

1. **Ứng viên cực trị ban đầu ($C$):**
   $$E_{\text{low}} = (G \le T_{\text{low}}), \qquad E_{\text{high}} = (G \ge T_{\text{high}})$$
   $$D = |G - \text{median}_{3\times 3}(G)| \ge T_{\text{diff}}$$
   $$C_{\text{pepper}} = E_{\text{low}} \land D, \qquad C_{\text{salt}} = E_{\text{high}} \land D$$
   *(Mặc định: $T_{\text{low}} = 5$, $T_{\text{high}} = 250$, $T_{\text{diff}} = 40$.)*

2. **Tách nét chữ/dấu liên thông (khi `stroke_guard_enabled = True`, mặc định `True`):**
   - **Mật độ đối cực cục bộ & cùng cực cô lập (High-Density Bypass):**
     - **Diện tích Connected Component (`cv2.connectedComponentsWithStats`, connectivity=8):** tính trên mặt nạ cực trị đầy đủ cùng cực có dung sai anti-aliasing (`dark_mask = G <= T_low + stroke_tol` và `bright_mask = G >= T_high - stroke_tol`), thay vì chỉ trên `C_pepper`/`C_salt`, để mút nét chữ bị `medianBlur(3×3)` cắt rời không bị nhận nhầm thành xung 1px.
     - **Ứng viên cô lập:**
       $$\text{iso\_pepper} = C_{\text{pepper}} \land (\text{same\_dark\_8} < \text{max\_same\_neighbors}) \land (\text{area\_pepper} \le \text{max\_sp\_area})$$
       $$\text{iso\_salt} = C_{\text{salt}} \land (\text{same\_bright\_8} < \text{max\_same\_neighbors}) \land (\text{area\_salt} \le \text{max\_sp\_area})$$
     - **Nhánh đối cực (`7×7`):** tính `r_opp_pepper = boxFilter_7x7(iso_salt)` và `r_opp_salt = boxFilter_7x7(iso_pepper)` (dùng `iso_*` để cả nền giấy trắng lẫn góc trắng tại giao điểm nét chữ không vô hiệu hóa `stroke_guard`).
     - **Nhánh cùng cực cô lập tuyệt đối (`15×15`):** trên nền giấy trắng tinh, pixel salt bị hòa lẫn vào nền nên `r_opp_pepper` có thể thấp dù nhiễu pepper rất nặng; vì vậy bổ sung:
       $$\text{strict\_iso\_pepper} = C_{\text{pepper}} \land (\text{same\_dark\_8} == 0), \qquad \text{strict\_iso\_salt} = C_{\text{salt}} \land (\text{same\_bright\_8} == 0)$$
       $$r_{\text{same}}^{\text{pepper}} = \text{boxFilter}_{15\times 15}(\text{strict\_iso\_pepper}), \qquad r_{\text{same}}^{\text{salt}} = \text{boxFilter}_{15\times 15}(\text{strict\_iso\_salt})$$
     - **Quy tắc giữ lại pixel S&P xác nhận:**
       - `keep_pepper = iso_pepper | (C_pepper & ((r_opp_pepper >= opposite_density_bypass) | (r_same_pepper >= same_density_bypass)))`
       - `keep_salt   = iso_salt   | (C_salt   & ((r_opp_salt   >= opposite_density_bypass) | (r_same_salt   >= same_density_bypass)))`
       - `sp_mask = keep_pepper | keep_salt`
     - Mặc định: `max_same_neighbors = 2`, `max_sp_area = 3`, `opposite_density_bypass = 0.02`, `same_density_bypass = 0.015`, `stroke_tol = 20.0`.
   - `ratio = float(np.mean(sp_mask))`, gắn nhãn `SALT_PEPPER` nếu `ratio >= min_noise_ratio` (`0.005`).

3. **Lọc patch bão hòa biên trong `_flat_patch_sigma` `[NEED-COURSE-CHECK]`:**
   - Chia `gray_255` thành các patch không chồng lấp kích thước `ps = min(patch_size, h, w)` (bỏ qua nếu `ps < 4`).
   - Với từng patch `P`, tính:
     $$\text{sat\_ratio}(P) = \text{mean}\!\left((P \le T_{\text{sat\_low}}) \lor (P \ge T_{\text{sat\_high}})\right)$$
     *(Mặc định: $T_{\text{sat\_low}} = 2.0$, $T_{\text{sat\_high}} = 253.0$, `max_saturated_ratio = 0.85` để không loại nhầm patch giấy trắng có nhiễu Gaussian bị clip tại 255.)*
   - Loại patch nếu `sat_ratio(P) >= max_saturated_ratio`.
   - `saturated_border_ratio = n_discarded / max(1, n_total_patches)`.
   - Nếu còn patch hợp lệ: trả về `(float(np.percentile(valid_stds, 10)), saturated_border_ratio)`.
   - Nếu tất cả patch đều bị loại (trang trắng/đen hoàn toàn): trả về `(None, 1.0)`; `estimate_gaussian_sigma` dùng Wavelet MAD (hoặc `0.0` nếu ảnh hằng số `np.ptp(gray_255) < 1e-6`).

---

## 3. Module `preprocessing/` & `postprocessing/`

### 3.1. `preprocessing/illumination.py` (M2 — Mới)

**Chữ ký hàm:**
```python
def normalize_illumination(
    image: np.ndarray,
    method: str = "morphology_divide",  # "morphology_divide" | "gaussian_divide"
    kernel_size: int | None = None,
    gaussian_sigma: float = 35.0,
    target_bg: float = 0.92,
    eps: float = 1e-3,
) -> np.ndarray
```

- **Đầu vào / đầu ra:** nhận ảnh 2D hoặc 3D BGR `float32 [0, 1]` (hoặc tự chuẩn hóa nếu gọi độc lập với `uint8`), trả về cùng shape và `float32 [0, 1]` khi gọi từ pipeline (hoặc khôi phục `orig_dtype` nếu gọi độc lập với `uint8`).
- **Trường hợp hằng số:** nếu `np.ptp(image_01) < 1e-6`, trả về bản sao ảnh không biến đổi.
- **Công thức ước lượng nền $B(y, x)$ trên kênh xám 2D `I ∈ [0, 1]` `[NEED-COURSE-CHECK]`:**
  - **`morphology_divide` (mặc định cho tài liệu):**
    - Nếu `kernel_size is None`, chọn số lẻ tự động: `k = max(15, min(65, (min(H, W) // 16) | 1))`. Nếu người dùng truyền số chẵn, ép lẻ `k = kernel_size | 1`.
    - `se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))`
    - `B_raw = cv2.morphologyEx(I, cv2.MORPH_CLOSE, se)` (đóng hình thái để xóa chữ tối, giữ nền sáng tài liệu).
    - Làm mịn nhẹ để tránh viền elip: `B = cv2.GaussianBlur(B_raw, (0, 0), sigmaX=max(1.0, k / 6.0), borderType=cv2.BORDER_REFLECT_101)`.
  - **`gaussian_divide`:**
    - `k = (kernel_size | 1) if kernel_size else 0` (với `k=0`, OpenCV tự chọn kích thước từ `gaussian_sigma`).
    - `B = cv2.GaussianBlur(I, (k, k), sigmaX=gaussian_sigma, borderType=cv2.BORDER_REFLECT_101)`.
- **Công thức chuẩn hóa chia nền:**
  $$I_{\text{norm}}(y, x) = \text{clip}\!\left(\frac{I(y, x)}{\max(B(y, x), \epsilon)} \cdot \text{target\_bg},\ 0.0,\ 1.0\right)$$
- **Ảnh màu BGR `(H, W, 3)`:** chuyển sang không gian `LAB` (`cv2.COLOR_BGR2LAB` trên `float32 [0, 1]`, OpenCV trả `L ∈ [0, 100]`), chuẩn hóa `L / 100.0` bằng công thức 2D trên, nhân lại `100.0` và chuyển `cv2.COLOR_LAB2BGR`, clip `[0.0, 1.0]` để **bảo toàn màu mực / con dấu**.
- **Edge case ảnh nhỏ:** nếu `min(H, W) < 5`, bỏ qua và trả về bản sao.

### 3.2. `preprocessing/clahe.py` (Đã có)
- Hàm `apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8))` nhận `uint8` (2D gray hoặc 3D BGR, cân bằng kênh `L` trong không gian màu `LAB`).
- Trong Pipeline, `apply_clahe` chạy qua adapter `float32 [0, 1] -> uint8 -> float32 [0, 1]` ở bước **tùy chọn sau khử nhiễu** (và sau M2 nếu M2 bật).

### 3.3. `postprocessing/sharpening.py` (Đã có)
- **`sharpen_image(image, method="unsharp_mask", amount=1.2, radius=1.0, threshold=2)`**
  - Hỗ trợ `"unsharp_mask"` (Soft Coring theo `threshold / 255.0` để không khuếch đại nhiễu ở vùng phẳng) và `"laplacian"`.

---

## 4. Module `filters/`

Giữ nguyên 100% chữ ký và hợp đồng v0.1.0 (nhận/trả `float32 [0, 1]` cùng shape):

| File / Hàm | Tham số từ `configs/default.yaml` | Ghi chú kỹ thuật |
|---|---|---|
| `adaptive_median.py` (`adaptive_median_filter`) | `initial_window: 3`, `max_window: 7` | Mở rộng cửa sổ động tại pixel nghi ngờ nhiễu xung; giữ nguyên pixel không nhiễu |
| `wiener.py` (`wiener_filter`) | `kernel_size: 5` | Lọc Wiener cục bộ |
| `bilateral.py` (`bilateral_filter`) | `d: 9`, `sigma_color: 75`, `sigma_space: 75` | Wrapper `cv2.bilateralFilter` bảo toàn cạnh |
| `nlm.py` (`nlm_filter`) | `h: 10`, `template_window_size: 7`, `search_window_size: 21` | Wrapper `cv2.fastNlMeansDenoising` / `fastNlMeansDenoisingColored` |
| `burst.py` (`align_and_merge_burst`, `align_and_merge_burst_with_info`) | `max_features: 1000`, `good_match_ratio: 0.15`, `min_inliers: 10`, `fallback_method: "phase_correlation"` | `ORB + Homography`; fallback `Phase Correlation` / `Template Matching` |

---

## 5. Module `metrics/` & Optional Extras (M4)

### 5.1. `metrics/quality.py` (Đã có)
- `compute_psnr(clean: np.ndarray, denoised: np.ndarray) -> float`
- `compute_ssim(clean: np.ndarray, denoised: np.ndarray) -> float`
- `measure_latency(fn, *args, warmup: int = 1, repeats: int = 5, **kwargs) -> dict[str, float]`

### 5.2. `metrics/ocr_eval.py` (M4 — Mới)

- **Lazy Import Guard:** không import `rapidocr_onnxruntime` ở top-level module; chỉ import khi khởi tạo `OcrEvaluator` để `import noise_filter_cv.metrics.ocr_eval` và bộ unit test lõi chạy bình thường khi chưa cài `[ocr]`. Khi thiếu gói, raise `ImportError("Optional dependency 'rapidocr-onnxruntime' is not installed. Run: uv sync --extra ocr")`.
- **Kiểu dữ liệu & Hàm:**
  ```python
  @dataclass(frozen=True)
  class OcrEvaluationResult:
      predicted_text: str
      ground_truth: str
      cer: float                     # Character Error Rate (>= 0.0, thấp hơn là tốt hơn)
      wer: float                     # Word Error Rate (>= 0.0, thấp hơn là tốt hơn)
      mean_confidence: float         # Trung bình confidence của các box [0.0, 1.0]
      num_boxes: int
      boxes: list[dict[str, Any]]    # [{"text": str, "confidence": float, "polygon": list[list[float]]}]
  ```
  - `normalize_ocr_text(text: str, *, lowercase: bool = False) -> str`: chuẩn hóa Unicode `NFC`, gom khoảng trắng thừa về 1 space, strip đầu/cuối.
  - `compute_cer(reference: str, hypothesis: str, *, normalize: bool = True) -> float`: khoảng cách Levenshtein mức ký tự chia cho `max(1, len(ref))` (`0.0` nếu cả hai rỗng).
  - `compute_wer(reference: str, hypothesis: str, *, normalize: bool = True) -> float`: khoảng cách Levenshtein mức từ (tách theo whitespace) chia cho `max(1, len(ref_words))`.
  - `diff_ocr_texts(before: str, after: str) -> list[dict[str, str]]`: trả về danh sách token diff `{"op": "equal" | "replace" | "delete" | "insert", "before": str, "after": str}` dùng `difflib.SequenceMatcher` (tái sử dụng cho Tab 1 của M5).
  - `class OcrEvaluator`:
    - `__init__(self) -> None` (lazy load `RapidOCR()`)
    - `run_ocr(self, image: np.ndarray) -> tuple[str, float, list[dict[str, Any]]]` (nhận `uint8` hoặc `float32 [0, 1]`, sắp xếp box đọc theo thứ tự hàng từ trên xuống dưới, trái sang phải)
    - `evaluate(self, image: np.ndarray, ground_truth: str) -> OcrEvaluationResult`

### 5.3. Cấu trúc Optional Extras trong `pyproject.toml` (Không phá vỡ CI)

Giữ nguyên 100% `[project.dependencies]` và `[project.optional-dependencies.dev]`. Khi sang Phase 2 và Phase 3, bổ sung 2 nhóm tách biệt:

```toml
[project.optional-dependencies]
dev = [
    # giữ nguyên v0.1.0
]
ocr = [
    "rapidocr-onnxruntime>=1.3.0",
]
demo = [
    "streamlit>=1.38.0",
    "plotly>=5.22.0",
    "pillow>=10.0.0",
]
```

**Đảm bảo tương thích với `.github/workflows/ci.yml`:**
- Job `lint-and-test` chạy `uv sync --locked --extra dev`, `uv export --no-hashes --no-emit-project --no-dev -o requirements.txt` và `--extra dev -o requirements-dev.txt`.
- Vì `[ocr]` và `[demo]` là optional extras tách riêng:
  - `requirements.txt` (core) và `requirements-dev.txt` (dev) **không bị phình** bởi `onnxruntime` hay `streamlit`.
  - Khi thêm `[ocr]`/`[demo]` ở Phase 2/3, bắt buộc chạy `uv lock` và export lại nếu `uv.lock` thay đổi để bước `git diff --exit-code requirements.txt requirements-dev.txt` tiếp tục pass xanh.
  - Docker build hiện tại cài `.[dev]` vẫn build nhanh và không cần tải model OCR lúc build CI.

---

## 6. Mở rộng cấu hình dự kiến cho `configs/default.yaml` (Phase 1)

Tất cả khóa hiện có của v0.1.0 được giữ nguyên 100%. Các khóa mới thêm ở Phase 1:

```yaml
classifier:
  salt_pepper:
    # giữ nguyên các khóa v0.1.0, bổ sung:
    stroke_guard_enabled: true
    stroke_tol: 20.0
    max_same_neighbors: 2
    max_sp_area: 3
    opposite_density_bypass: 0.02
    same_density_bypass: 0.015

  gaussian:
    # giữ nguyên các khóa v0.1.0, bổ sung:
    sat_low: 2.0
    sat_high: 253.0
    max_saturated_ratio: 0.85

preprocessing:
  illumination:
    enabled: false
    method: "morphology_divide"  # morphology_divide | gaussian_divide
    kernel_size: null            # null = auto odd kernel theo min(H, W)
    gaussian_sigma: 35.0
    target_bg: 0.92
    eps: 0.001

postprocessing:
  clahe:
    enabled: false               # giữ tương thích ngược v0.1.0
    mode: "off"                  # off | on | auto
    clip_limit: 2.0
    tile_grid_size: [8, 8]
    auto_brightness_threshold: 110.0
    auto_contrast_threshold: 35.0
    auto_p99_p1_threshold: 120.0
    auto_low_light_ratio: 0.35
```

---

## 7. Trường hợp biên (Edge Cases) cần kiểm soát

1. **Ảnh văn bản sạch (nét mảnh, dấu tiếng Việt, lề trắng tinh):** `stroke_guard` không báo giả `SALT_PEPPER`; lọc patch bão hòa biên giúp `saturated_border_ratio` phản ánh đúng và không làm méo $\hat{\sigma}$.
2. **Trang trắng / đen hoàn toàn (constant image):** `np.ptp(gray) < 1e-6` → `has_sp = False`, `sigma = 0.0`, bỏ qua `normalize_illumination`, bỏ qua auto-CLAHE, tránh chia cho `0`.
3. **Ảnh kích thước nhỏ (`H < 21` hoặc `W < 21`):** NLM, `patch_size`, và kernel `illumination` tự kẹp an toàn hoặc bỏ qua nếu `< 5 px`.
4. **Ảnh 1 kênh shape `(H, W, 1)`:** Chuẩn hóa về `(H, W)` nội bộ và khôi phục `(H, W, 1)` cho cả `result.image` và mọi ảnh trong `result.intermediates`.
5. **Chuỗi Burst không đồng nhất / không đủ frame:** `< min_frames` tự hạ cấp về single-frame (`burst_fallback_single_frame`); khác shape giữa các frame → `raise ValueError`.
6. **Gọi `run(..., step_overrides={"unknown": True})`:** `raise ValueError` ngay đầu hàm thay vì âm thầm bỏ qua.
7. **Thiếu gói `[ocr]` khi import `noise_filter_cv`:** không bao giờ gây `ImportError` cho các module lõi hay CLI cơ bản.
