# Đặc tả Giao diện Demo Studio (`docs/demo-spec.md` — v0.3.0)

Tài liệu này mô tả kiến trúc kỹ thuật, lựa chọn stack UI, thiết kế 4 tab và hợp đồng dữ liệu JSON cho ứng dụng **Document Denoising & X-Ray Studio** (`app/`), tách rời hoàn toàn khỏi thư viện lõi `src/noise_filter_cv/`.

---

## 1. Lựa chọn Stack UI & Lý do

- **Đề xuất:** **Streamlit** (`>=1.50.0`) + **Plotly** (`>=5.22.0`) + **Pillow** (`>=10.0.0`) cùng các tiện ích export/PDF (`python-docx>=1.1.0`, `openpyxl>=3.1.0`, `pypdfium2>=4.30.0`), đóng gói trong optional extra `[demo]` của `pyproject.toml`.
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
├── main.py                  # Entrypoint Streamlit: layout 4 tab, sidebar chọn config YAML
├── state.py                 # Cache pipeline & lazy-load OcrEvaluator (ch_v4 / vi_v6, không cache lỗi)
├── utils.py                 # Thuần Python: RGB convert, sp_mask overlay, Loupe, Split HTML, PDF loader
├── export_utils.py          # Export PNG/JPG/PDF, Multi-Page PDF, Batch ZIP, DOCX, XLSX, CSV, JSON, MD
├── components/
│   ├── __init__.py
│   ├── xray_viewer.py       # Hiển thị chuỗi intermediates + stage reasoning + phủ sp_mask an toàn shape
│   ├── loupe.py             # Kính lúp 2x/4x (32–256 px, quick-jump theo nội dung chữ, cảnh báo ROI trống)
│   ├── split_compare.py     # Khung kéo trượt so sánh Before/After trực tiếp trên một khung (st.iframe)
│   ├── export_bar.py        # Thanh tải xuống PNG/JPG/PDF, TXT/MD/DOCX, XLSX/CSV/JSON
│   └── ocr_diff.py          # Chọn OCR profile (ch_v4 | vi_v6) + OCR Trước/Sau + inline diff + CER/WER
└── tabs/
    ├── __init__.py
    ├── studio_xray.py       # Tab 1: Document Studio & X-Ray
    ├── burst_lab.py         # Tab 2: Burst Document Lab
    ├── benchmark_viewer.py  # Tab 3: Benchmark & Ablation Viewer
    └── batch_studio.py      # Tab 4: Batch & Multi-Page PDF
```

**Lưu ý cô lập import & chuẩn hóa Streamlit:**
- `app/__init__.py`, `app/utils.py`, và `app/export_utils.py` không import `streamlit`, `plotly`, `docx`, `openpyxl`, hay `pypdfium2` ở top-level.
- Toàn bộ widget bố cục rộng trong `app/` sử dụng `width="stretch"` (thay thế `use_container_width=True` đã deprecated).

**Lệnh chạy local (Phase 3):**
```bash
uv sync --locked --extra ocr --extra demo
uv run streamlit run app/main.py
```

---

## 3. Đặc tả Chi tiết 4 Tab

### Tab 1 — Document Studio & X-Ray (`tabs/studio_xray.py`)

1. **Nguồn ảnh đầu vào:**
   - Upload 1 ảnh (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, `.tif`, `.tiff`) hoặc chọn ảnh mẫu từ `data/raw/`.
   - Tùy chọn **bơm suy biến thử nghiệm** ngay trên UI (chỉ dùng cho demo):
     - Salt & Pepper ratio (`0.00–0.30`), Gaussian $\sigma$ (`0–50`), Bóng đổ gradient (`off | diagonal | radial`).
     - Ô nhập `Ground-Truth Text` (tùy chọn) để tính trực tiếp `CER` / `WER`.
2. **Bảng điều khiển Pipeline:**
   - Công tắc **Auto-Restore v0.2.0** (preset bật `M1`, `M2 illumination`, `M3 clahe.mode="auto"`, `sharpening`).
   - Công tắc nhanh hình học (`Perspective Crop`, `Deskew (±15°)`) và ghi đè chi tiết 7 bước (`Auto | Force On | Off`, mặc định `Auto`) qua `step_overrides`:
     - `perspective`, `deskew`, `adaptive_median`, `gaussian`, `illumination`, `clahe`, `sharpening`.
   - Dropdown `gaussian_mode`: `auto | wiener | bilateral | nlm`.
   - Dropdown `clahe.mode`: `off | on | auto`.
3. **Hero Restoration Preview (Side-by-Side vs Split Comparison):**
   - Bộ chọn `st.segmented_control` (`studio_hero_view_mode`) chuyển đổi giữa:
     - **Side-by-Side:** hai cột ảnh Before / After (`width="stretch"`).
     - **Split Comparison (`components/split_compare.py`):** thanh kéo tương tác HTML5/CSS/JS nhúng qua `st.iframe(..., width="stretch")` (có kéo chuột/cảm ứng và `<input type="range">` bàn phím), tự căn theo `perspective_corrected` nếu bước `perspective` làm thay đổi kích thước đầu ra.
4. **X-Ray Panel & Lớp phủ `sp_mask`:**
   - Gọi `pipeline.run(img, gaussian_mode=..., return_intermediates=True, step_overrides=...)`.
   - Hiển thị chuỗi ảnh trung gian theo đúng thứ tự thực thi từ `result.intermediates` (`input`, `perspective_corrected`, `adaptive_median`, `deskewed`, `gaussian_denoised`, `illumination_normalized`, `clahe`, `sharpened`, `final`), kèm nhãn `applied_filters`, `detected_noises`, `sigma_estimate`, `latency_ms` và `telemetry`.
   - **Overlay `sp_mask`:** Công tắc bật/tắt phủ màu đỏ/magenta bán trong suốt (`alpha = 0.5`) tại các pixel `sp_mask == True` (`rgb_out = (1 - α) * rgb_in + α * [255, 0, 128]`), tự động kiểm tra khớp kích thước `shape[:2]` (khi `perspective` làm thay đổi kích thước, overlay được gắn lên frame `2a. Perspective Corrected` trong X-Ray thay vì frame gốc).
5. **Kính lúp 2×/4× (`components/loupe.py`):**
   - Dòng mô tả hướng dẫn 1 dòng ngay dưới tiêu đề `Pixel-Accurate Magnifier Loupe`.
   - 4 nút nhảy nhanh theo vùng nội dung thực tế tính từ năng lượng nét chữ Sobel (có median guard `3×3`):
     - `Auto Text Focus` (`find_text_focus_roi`)
     - `Top Text` (`find_top_text_roi`, nửa trên `45%`)
     - `Bottom Text` (`find_bottom_text_roi`, nửa dưới `45%`)
     - `Paper Background` (`find_paper_background_roi`, ưu tiên nền giấy phẳng sáng)
   - Bộ điều khiển 4 cột: `ROI Center X (%)`, `ROI Center Y (%)`, `Patch Size (px)` (`32 | 64 | 96 | 128 | 192 | 256` tự kẹp an toàn theo `min(256, min(H, W))` qua `get_loupe_patch_options`), và `Zoom` (`2x | 4x`, mặc định thông minh `default_loupe_zoom`: `2x` nếu `patch_px >= 128`, ngược lại `4x`).
   - Phóng to đồng bộ bằng `cv2.INTER_NEAREST`; hiển thị `st.info(...)` nhắc nhẹ nếu ROI đang đặt trên nền trống ít nét chữ (`is_blank_roi`).
6. **Bảng OCR Diff (Trước vs Sau):**
   - Bộ chọn **OCR Model Profile** (`ch_v4` — `PP-OCRv4 ch` mặc định, hoặc `vi_v6` — `PP-OCRv6 vi` hỗ trợ đầy đủ dấu tiếng Việt).
   - Nếu đã cài `[ocr]`: chạy `OcrEvaluator` (khóa cache bao gồm `model_profile`), hiển thị `mean_confidence` trước/sau + delta, `CER` / `WER` (khi có `Ground-Truth Text`), inline HTML diff từ `diff_ocr_texts`, và thanh tải xuống `TXT` / `Markdown` / `Word (.docx)`.
   - Nếu **chưa** cài `[ocr]` hoặc tải weight lỗi khi offline: hiển thị `st.warning` thân thiện mà không crash ứng dụng (không cache âm lỗi ở `state.py`).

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
   - Tự động đọc `data/outputs/benchmark_report.json` (hoặc file mẫu đi kèm `app/assets/sample_benchmark_report.json`), cho phép upload `*.json` theo schema mục 4.1, hoặc chạy **Run Quick In-App Benchmark** (hỗ trợ toggle OCR + chọn profile `ch_v4 | vi_v6`).
2. **Bộ lọc, Biểu đồ Plotly & Export:**
   - Lọc theo nhóm kịch bản (`all`, `salt_pepper`, `gaussian`, `mixed`, `shadow` — gồm `document_shadow`, `document_combo`, `document_ocr_stress` — và `burst`).
   - Chọn chỉ số biểu đồ cột nhóm theo `method`: `mean_psnr_db`, `mean_ssim`, `mean_latency_ms`, `mean_cer`, `mean_wer`, `mean_ocr_confidence`.
   - Hiển thị `seed`, `schema_version`, `ocr_engine` + `ocr_profile`, danh sách `eval_images` + `eval_document_images`, bảng tách ngôn ngữ `ocr_by_language` (EN vs VI), bảng dữ liệu chi tiết (`st.dataframe`), và thanh xuất `Excel (.xlsx)` / `CSV` / `JSON`.

---

### Tab 4 — Batch & Multi-Page PDF (`tabs/batch_studio.py`)

1. **Nguồn dữ liệu hàng loạt:**
   - Upload nhiều file ảnh (`PNG`, `JPG`, `JPEG`, `BMP`, `WEBP`, `TIFF`) và/hoặc tài liệu `PDF` nhiều trang (`accept_multiple_files=True`, tối đa `50` trang mỗi file PDF mặc định; tự báo cảnh báo cắt trang nếu vượt ngưỡng).
   - Rasterize PDF qua `pypdfium2` (`render_pdf_pages`, lazy import trong `app/utils.py`) với tùy chọn `PDF Render DPI`: `150 | 200 | 300`. Nếu thiếu `pypdfium2`, hiển thị cảnh báo thân thiện và vẫn xử lý bình thường các ảnh upload khác.
2. **Tùy chọn xử lý & Batch OCR:**
   - Bật/tắt `Perspective`, `Deskew`, `Illumination Norm (M2)`, `CLAHE Mode` (`auto | off | on`), và `Run Batch OCR` kèm bộ chọn `OCR Model Profile` (`ch_v4 | vi_v6`, vô hiệu hóa an toàn nếu thiếu `[ocr]`).
3. **Lưu trạng thái rerun & Xuất file hàng loạt:**
   - Kết quả xử lý lưu trong `st.session_state["batch_studio_results"]` gắn chữ ký đầu vào/cấu hình (`_build_batch_signature`) nên việc đổi trang xem trước (`Page Preview`) hoặc bấm tải file không làm mất kết quả hay chạy lại pipeline.
   - Bảng tổng hợp trang (`Page`, `Detected Noises`, `Applied Filters`, `Perspective`, `Deskew (°)`, `Latency (ms)`, `OCR Conf`) và khung xem trước Before/After từng trang + text OCR.
   - **Batch Export Bar (`app/export_utils.py`):**
     - **Download Multi-Page PDF** (`encode_multipage_pdf` qua Pillow `save_all=True, append_images=...`).
     - **Download Batch ZIP** (`build_batch_zip_bytes`): gồm `images/<idx>_<safe_stem>.png`, tùy chọn `ocr/<idx>_<safe_stem>.txt`, `ocr/<idx>_<safe_stem>.md`, `ocr/combined_ocr.txt`, và `manifest.json` (tên file được chuẩn hóa an toàn cho cả tên có dấu Unicode hoặc ký tự đặc biệt).

---

## 4. Hợp đồng Dữ liệu JSON

### 4.1. `benchmark_report.json` (Schema v0.2.0 — tương thích ngược v0.1.0)

```json
{
  "schema_version": "0.2.0",
  "seed": 42,
  "quick": false,
  "ocr_engine": "rapidocr-onnxruntime==1.4.x",
  "ocr_profile": "ch_v4",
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
  "perspective_applied": false,
  "deskew_applied": false,
  "deskew_angle_deg": 0.0,
  "illumination_applied": true,
  "step_overrides": {}
}
```

---

## 5. Yêu cầu Phi chức năng & Xử lý lỗi

- Không crash khi `data/outputs/benchmark_report.json` chưa tồn tại (Tab 3 hiện hướng dẫn lệnh chạy benchmark và ô upload file).
- Không crash khi thiếu optional extra `[ocr]` (Tabs 1 & 2 vẫn hoạt động đầy đủ cho X-Ray, kính lúp 4×, `sp_mask`, và Burst).
- Giới hạn kích thước ảnh preview an toàn cho `loupe` khi ảnh đầu vào rất lớn (chỉ cắt ROI trực tiếp trên mảng gốc, không nhân bản toàn ảnh).
