# Changelog

All notable changes to `adaptive-noise-filter-cv` (`noise-filter-cv`) are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.3.0] - 2026-12-27

### Added
- **Package A — UX & Polish:**
  - **Flexible Loupe Controls (`app/components/loupe.py`, `app/utils.py`):** Expanded Loupe `Patch Size` from `32 | 64 | 96` to `32 | 64 | 96 | 128 | 192 | 256` safely clamped to image dimensions (`get_loupe_patch_options`), added `2x`/`4x` zoom selector with smart defaults (`default_loupe_zoom`), replaced hardcoded quick-jump buttons with content-aware regions (`Auto Text Focus`, `Top Text`, `Bottom Text`, `Paper Background`), added a 1-line helper caption, and added a gentle `st.info` notice when the ROI sits on blank background (`is_blank_roi`).
  - **Tab 1 Hero Split Comparison (`app/components/split_compare.py`, `app/tabs/studio_xray.py`):** Added a `st.segmented_control` Hero View switcher toggling between **Side-by-Side** and an interactive HTML5/CSS/JS **Split Comparison** slider (`st.iframe` with `width="stretch"`).
  - **Changelog:** Added `CHANGELOG.md` tracking `v0.1.0`, `v0.2.0`, and `v0.3.0`.
- **Package B — Classical DIP Geometry, Vietnamese OCR & Batch Processing:**
  - **Classical DIP Deskew & Perspective Correction (`src/noise_filter_cv/preprocessing/geometry.py`):** `estimate_skew_angle`, `deskew_document` (`±15°` via Hough/Projection/`minAreaRect`), `detect_document_quad`, and `correct_perspective` with safe fallback, optional pipeline integration (`enabled: false` by default), CLI `--perspective` / `--deskew` flags, and Tab 1 X-Ray / Studio controls.
  - **Vietnamese Diacritic-Accurate OCR (`src/noise_filter_cv/metrics/ocr_eval.py`, `metrics/benchmark.py`):** Selectable `PP-OCRv6 vi` (`vi_v6`) profile with SHA-256 verification alongside the default `PP-OCRv4 ch` (`ch_v4`) profile, CLI `--ocr-profile {ch_v4, vi_v6}`, and UI profile selectors.
  - **Batch & Multi-Page PDF Processing (`app/tabs/batch_studio.py`, `app/export_utils.py`):** Tab 4 multi-image & multi-page PDF input via optional `pypdfium2` (`[demo]`) and multi-page PDF / ZIP (PNGs + OCR TXT/MD + `combined_ocr.txt` + `manifest.json`) batch exports.
  - **Release & Docs Sync:** Bumped package version to `0.3.0`, synchronized `uv.lock` and `requirements*.txt` (`requirements.txt`, `requirements-dev.txt`, `requirements-cloud.txt`), and updated `docs/` & `README.md`.

### Changed
- Replaced deprecated `use_container_width=True` calls across `app/` with `width="stretch"`.

## [0.2.0] - 2026-04-06

### Added
- **Document Denoising & X-Ray Studio Architecture (`M1–M5`):**
  - **M1 (Document-Safe Noise Classifier):** Connected-component stroke guard preventing thin text strokes and diacritics from being misclassified as Salt & Pepper impulses (`src/noise_filter_cv/classifier/detector.py`).
  - **M2 (Illumination Normalization):** Post-denoising background shadow estimation & division in `float32 [0, 1]` (`src/noise_filter_cv/preprocessing/illumination.py`).
  - **M3 (Adaptive Contrast & X-Ray Trace):** `CLAHE` (`off | on | auto`), post-denoising sharpening with soft coring, `step_overrides`, and `return_intermediates=True` (`intermediates`, `sp_mask`, `telemetry`).
  - **M4 (OCR & Benchmark Suite):** Optional `[ocr]` `OcrEvaluator` (`rapidocr-onnxruntime`), `CER`/`WER`/token diff metrics, EN vs VI language breakdown, and `document_ocr_stress` / `document_burst` benchmark scenarios.
  - **M5 (Interactive X-Ray Studio, `app/`):** 3-tab Streamlit + Plotly application (**Document Studio & X-Ray**, **Burst Document Lab**, **Benchmark & Ablation Viewer**) with 1-click presets, `@st.fragment` Loupe & Benchmark charts, caching, and PNG/JPG/PDF/TXT/MD/DOCX/XLSX/CSV/JSON exports.
- Cross-platform Linux & Windows CI/CD workflows and Streamlit Community Cloud deployment support.

## [0.1.0] - 2026-03-27

### Added
- Core **Adaptive Noise Classification & Filtering Pipeline** (`AdaptiveNoiseFilterPipeline`, `PipelineResult`, CLI runner, and `configs/default.yaml`):
  - Multi-label Salt & Pepper + Gaussian noise detection (2D Haar wavelet MAD + flat-patch local variance).
  - Sequential mixed-noise handling: Adaptive Median Filter (`adaptive_median`) followed by `σ`-routed `wiener`, `bilateral`, or `nlm` denoising.
  - Multi-frame burst alignment (`orb_homography` with phase correlation / template matching fallback).
  - Unsharp Mask and Laplacian sharpening post-processing.
  - Quantitative PSNR, SSIM, and latency evaluation suite (`src/noise_filter_cv/metrics/`).
