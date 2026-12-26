# Đặc tả Giao diện Demo Studio (`docs/demo-spec.md` — M5)

Tài liệu này mô tả kiến trúc kỹ thuật, lựa chọn stack UI, thiết kế 3 tab và hợp đồng dữ liệu JSON cho ứng dụng **Document Denoising & X-Ray Studio** (`app/`), tách rời hoàn toàn khỏi thư viện lõi `src/noise_filter_cv/`.

---

## 1. Lựa chọn Stack UI & Lý do

- **Đề xuất:** **Streamlit** (`>=1.38.0`) + **Plotly** (`>=5.22.0`) + **Pillow** (`>=10.0.0`), đóng gói trong optional extra `[demo]` của `pyproject.toml`.
- **Lý do chọn stack này (nhẹ nhất và phù hợp nhất):**
  1. **100% Python, không có bước build frontend (Node/npm/React):** Giữ repo tinh gọn, không làm chậm Docker/CI.
  2. **Tách biệt hoàn toàn với lõi:** Cài đặt theo nhu cầu (`uv sync --locked --extra demo`); người dùng chỉ chạy pipeline/CLI hoặc CI không phải kéo `streamlit` / `plotly`.
  3. **Hỗ trợ sẵn thành phần cần thiết:** `st.tabs`, `st.columns`, `st.file_uploader`, `st.slider`, `st.toggle`, `st.plotly_chart`, và `@st.cache_resource` (giữ mô hình `RapidOCR` ONNX ấm trên RAM giữa các thao tác).
  4. **So với Gradio:** Streamlit linh hoạt hơn cho bố cục nhiều cột đồng bộ (X-Ray gallery + kính lúp 4× + bảng toggle bước + biểu đồ Ablation Plotly).

---

## 2. Kiến trúc Thư mục `app/` (Decoupled from Core)

**Nguyên tắc phụ thuộc một chiều:** `app/` → chỉ import public API từ `noise_filter_cv` (`AdaptiveNoiseFilterPipeline`, `NoiseClassifier`, `OcrEvaluator`, `diff_ocr_texts`, các hàm sinh nhiễu/shadow từ `metrics/benchmark.py`). Thư mục `src/noise_filter_cv/` **tuyệt đối không** import từ `app/` hoặc `[demo]`.

```text
app/
├── __init__.py
├── main.py                  # Entrypoint Streamlit: layout 3 tab, sidebar chọn config YAML
├── state.py                 # Cache pipeline & lazy-load OcrEvaluator (graceful fallback nếu thiếu [ocr])
├── utils.py                 # Chuyển BGR <-> RGB uint8, trộn overlay sp_mask, cắt vùng kính lúp 4x
├── components/
│   ├── __init__.py
│   ├── xray_viewer.py       # Hiển thị chuỗi intermediates + công tắc phủ sp_mask
│   ├── loupe.py             # Kính lúp 4x (NEAREST interpolation) đồng bộ Input vs Final
│   └── ocr_diff.py          # Hiển thị văn bản OCR Trước/Sau + inline diff theo token + CER/WER
└── tabs/
    ├── __init__.py
    ├── studio_xray.py       # Tab 1: Document Studio & X-Ray
    ├── burst_lab.py         # Tab 2: Burst Document Lab
    └── benchmark_viewer.py  # Tab 3: Benchmark & Ablation Viewer
```

**Lệnh chạy local (Phase 3):**
```bash
uv sync --locked --extra ocr --extra demo
uv run streamlit run app/main.py
```

---

## 3. Đặc tả Chi tiết 3 Tab

### Tab 1 — Document Studio & X-Ray (`tabs/studio_xray.py`)

1. **Nguồn ảnh đầu vào:**
   - Upload 1 ảnh (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tif`, `.tiff`) hoặc chọn ảnh mẫu từ `data/raw/`.
   - Tùy chọn **bơm suy biến thử nghiệm** ngay trên UI (chỉ dùng cho demo):
     - Salt & Pepper ratio (`0.00–0.30`), Gaussian $\sigma$ (`0–50`), Bóng đổ gradient (`off | diagonal | radial`).
     - Ô nhập `Ground-Truth Text` (tùy chọn) để tính trực tiếp `CER` / `WER`.
2. **Bảng điều khiển Pipeline:**
   - Công tắc **Auto-Restore v0.2.0** (preset bật `M1`, `M2 illumination`, `M3 clahe.mode="auto"`, `sharpening`).
   - Ghi đè chi tiết từng bước qua `step_overrides`:
     - `adaptive_median` (`bool`), `gaussian` (`bool`), `illumination` (`bool`), `clahe` (`bool`), `sharpening` (`bool`).
   - Dropdown `gaussian_mode`: `auto | wiener | bilateral | nlm`.
   - Dropdown `clahe.mode`: `off | on | auto`.
3. **X-Ray Panel & Lớp phủ `sp_mask`:**
   - Gọi `pipeline.run(img, gaussian_mode=..., return_intermediates=True, step_overrides=...)`.
   - Hiển thị chuỗi ảnh trung gian theo đúng thứ tự thực thi từ `result.intermediates` (`input`, `adaptive_median`, `gaussian_denoised`, `illumination_normalized`, `clahe`, `sharpened`, `final`), kèm nhãn `applied_filters`, `detected_noises`, `sigma_estimate`, `latency_ms` và `telemetry`.
   - **Overlay `sp_mask`:** Công tắc bật/tắt phủ màu đỏ/magenta bán trong suốt (`alpha = 0.5`) lên ảnh `input` tại các pixel `sp_mask == True` (`rgb_out = (1 - α) * rgb_in + α * [255, 0, 128]`), giúp kiểm chứng trực quan pixel S&P cô lập bị loại bỏ trong khi nét chữ mảnh và dấu tiếng Việt được giữ nguyên.
4. **Kính lúp 4× (Magnifier Loupe):**
   - Bộ điều khiển tâm ROI (`x%` từ `0–100`, `y%` từ `0–100`) và kích thước cửa sổ cắt gốc (`patch_px`, mặc định `64×64`, lựa chọn `32 | 64 | 96`).
   - Cắt cùng 1 tọa độ trên ảnh `input` và ảnh `final`, phóng to **4×** bằng `cv2.INTER_NEAREST` (giữ sắc nét từng pixel để soi đốm nhiễu xung và dấu câu/dấu tiếng Việt).
   - Hiển thị song song 2 khung zoom có đường viền định vị ROI vẽ trên thumbnail.
5. **Bảng OCR Diff (Trước vs Sau):**
   - Nếu đã cài `[ocr]`: chạy `OcrEvaluator` trên `input` và `final`, hiển thị:
     - `mean_confidence` trước/sau + delta (`+Δ`).
     - `CER` và `WER` trước/sau (nếu người dùng có nhập `Ground-Truth Text`).
     - Inline HTML diff tô màu từ kết quả `diff_ocr_texts(before_text, after_text)` (`equal`: trung tính, `delete`: đỏ gạch ngang, `insert`: xanh lá, `replace`: vàng/cam).
   - Nếu **chưa** cài `[ocr]`: hiển thị cảnh báo nhẹ hướng dẫn `uv sync --locked --extra ocr` (không crash ứng dụng).

---

### Tab 2 — Burst Document Lab (`tabs/burst_lab.py`)

1. **Nguồn dữ liệu Burst:**
   - Upload `3–7` ảnh cùng kích thước, **hoặc** tạo chuỗi Burst tài liệu giả lập từ 1 ảnh gốc (`N ∈ [3, 7]`, `sigma ∈ [10, 35]`, `max_shift_px ∈ [1.0, 6.0]`, làm tối nền `0.65`).
   - Kiểm tra lỗi ngay trên UI nếu `< 3` ảnh (hiển thị cảnh báo fallback single-frame) hoặc khác kích thước frame (hiển thị lỗi thân thiện).
2. **Telemetry căn chỉnh:**
   - Gọi `pipeline.run(frames, return_intermediates=True, ...)`.
   - Hiển thị rõ phương thức căn chỉnh từ `result.telemetry["burst_method"]` (`burst_orb_homography`, `burst_phase_correlation`, `burst_template_matching`, hoặc `burst_hybrid_*`), số frame, `sigma_estimate` còn dư sau gộp, và `latency_ms`.
3. **So sánh trực quan & OCR:**
   - 3 cột: **Frame đơn #1** | **Merged Burst (`burst_merged`)** | **Kết quả Pipeline cuối (`final`)**.
   - Nếu `[ocr]` khả dụng: hiển thị thêm OCR text + `mean_confidence` giữa Frame đơn #1 và Kết quả cuối.

---

### Tab 3 — Benchmark & Ablation Viewer (`tabs/benchmark_viewer.py`)

1. **Nguồn báo cáo:**
   - Tự động đọc `data/outputs/benchmark_report.json` (nếu tồn tại) hoặc cho phép người dùng upload một file `*.json` tuân thủ schema mục 4.1.
2. **Bộ lọc & Biểu đồ Plotly:**
   - Lọc theo nhóm kịch bản (`all`, `salt_pepper`, `gaussian`, `mixed`, `shadow` — gồm `document_shadow`, `document_combo`, `document_ocr_stress` — và `burst`).
   - Chọn chỉ số biểu đồ cột nhóm theo `method`: `mean_psnr_db`, `mean_ssim`, `mean_latency_ms`, `mean_cer`, `mean_wer`, `mean_ocr_confidence`.
   - Hiển thị `seed`, `schema_version`, danh sách `eval_images` + `eval_document_images`, bảng tách ngôn ngữ `ocr_by_language` (EN vs VI) và bảng dữ liệu chi tiết có thể sắp xếp (`st.dataframe`).

---

## 4. Hợp đồng Dữ liệu JSON

### 4.1. `benchmark_report.json` (Schema v0.2.0 — tương thích ngược v0.1.0)

```json
{
  "schema_version": "0.2.0",
  "seed": 42,
  "quick": false,
  "ocr_engine": "rapidocr-onnxruntime==1.4.x",
  "eval_images": ["chelsea_bgr.png", "coffee_bgr.png"],
  "eval_document_images": [
    "doc_en_stamp_05.png",
    "doc_en_table_04.png",
    "doc_vi_invoice_01.png",
    "doc_vi_note_02.png"
  ],
  "ocr_by_language": {
    "en": {
      "documents": ["doc_en_stamp_05.png", "doc_en_table_04.png"],
      "summary_by_method": {
        "no_filter": {
          "count": 7,
          "mean_cer": 0.0,
          "mean_wer": 0.0,
          "mean_ocr_confidence": 0.0
        },
        "adaptive_auto_v020": {
          "count": 7,
          "mean_cer": 0.0,
          "mean_wer": 0.0,
          "mean_ocr_confidence": 0.0
        }
      },
      "results": [
        {
          "scenario": "document_ocr_stress_p=0.15_sigma=25",
          "method": "adaptive_auto_v020",
          "count": 2,
          "mean_cer": 0.0,
          "mean_wer": 0.0,
          "mean_ocr_confidence": 0.0
        }
      ]
    },
    "vi": {
      "documents": ["doc_vi_invoice_01.png", "doc_vi_note_02.png"],
      "summary_by_method": {},
      "results": []
    }
  },
  "results": [
    {
      "scenario": "document_shadow_sigma=10",
      "method": "adaptive_auto_v020",
      "count": 4,
      "mean_psnr_db": 0.0,
      "mean_ssim": 0.0,
      "mean_latency_ms": 0.0,
      "classification_accuracy": 1.0,
      "sigma_mae": 0.0,
      "mean_cer": 0.0,
      "mean_wer": 0.0,
      "mean_ocr_confidence": 0.0
    }
  ]
}
```
*(Ghi chú: Giá trị số trong ví dụ JSON trên là placeholder minh họa kiểu dữ liệu; số liệu thực tế chỉ được sinh từ chạy benchmark Phase 2. Các trường `mean_cer`, `mean_wer`, `mean_ocr_confidence`, `classification_accuracy`, `sigma_mae` có thể là `null` nếu kịch bản không áp dụng hoặc chưa bật `--with-ocr`; cấu trúc `ocr_by_language` (`"en"`, `"vi"`) luôn được giữ nguyên kể cả khi `with_ocr=False`.)*

### 4.2. Token Diff OCR (`diff_ocr_texts`)

```json
[
  { "op": "equal",   "before": "CỘNG HÒA", "after": "CỘNG HÒA" },
  { "op": "replace", "before": "H0A",      "after": "HÓA" },
  { "op": "delete",  "before": ".",        "after": "" },
  { "op": "insert",  "before": "",         "after": "ĐƠN" }
]
```

### 4.3. X-Ray Telemetry (`PipelineResult.telemetry`)

```json
{
  "burst_method": null,
  "noise_stats": {
    "mean_brightness": 195.4,
    "contrast_std": 52.1,
    "dynamic_range": 210.0,
    "low_light_ratio": 0.08,
    "saturated_border_ratio": 0.25
  },
  "clahe_mode": "auto",
  "clahe_triggered": false,
  "clahe_reason": null,
  "illumination_applied": true,
  "step_overrides": {}
}
```

---

## 5. Yêu cầu Phi chức năng & Xử lý lỗi

- Không crash khi `data/outputs/benchmark_report.json` chưa tồn tại (Tab 3 hiện hướng dẫn lệnh chạy benchmark và ô upload file).
- Không crash khi thiếu optional extra `[ocr]` (Tabs 1 & 2 vẫn hoạt động đầy đủ cho X-Ray, kính lúp 4×, `sp_mask`, và Burst).
- Giới hạn kích thước ảnh preview an toàn cho `loupe` khi ảnh đầu vào rất lớn (chỉ cắt ROI trực tiếp trên mảng gốc, không nhân bản toàn ảnh).
