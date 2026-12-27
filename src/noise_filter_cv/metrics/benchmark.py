from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import data as skimage_data

from noise_filter_cv.classifier.detector import NoiseType
from noise_filter_cv.filters.adaptive_median import adaptive_median_filter
from noise_filter_cv.metrics.quality import compute_psnr, compute_ssim
from noise_filter_cv.pipeline import (
    AdaptiveNoiseFilterPipeline,
    _normalize_input_image,
    _restore_output_image,
)
from noise_filter_cv.preprocessing.clahe import apply_clahe
from noise_filter_cv.preprocessing.illumination import normalize_illumination

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
SCHEMA_VERSION = "0.2.0"

_ABLATION_METHOD_ORDER = (
    "no_filter",
    "single_wiener",
    "single_bilateral",
    "single_nlm",
    "ablation_reverse_gaussian_first",
    "ablation_clahe_before",
    "ablation_illum_before_denoise",
    "adaptive_auto_v010",
    "adaptive_auto_v020",
)

_SINGLE_FRAME_COMMON_METHODS = (
    "no_filter",
    "single_wiener",
    "single_bilateral",
    "single_nlm",
    "ablation_clahe_before",
    "ablation_illum_before_denoise",
    "adaptive_auto_v010",
    "adaptive_auto_v020",
)

_BURST_COMPARISON_METHODS = (
    "no_filter",
    "adaptive_auto_v010",
    "adaptive_auto_v020",
)

_SINGLE_FILTER_OVERRIDES: dict[str, bool] = {
    "adaptive_median": False,
    "gaussian": True,
    "illumination": False,
    "clahe": False,
    "sharpening": False,
}


def _doc_language(doc_path: Path) -> str:
    stem = doc_path.stem
    if "_en_" in stem:
        return "en"
    if "_vi_" in stem:
        return "vi"
    return "other"


def _mean_or_none(values: list[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def _get_font_path(kind: str = "regular") -> str | None:
    """Resolve a cross-platform DejaVu font bundled with matplotlib."""
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    mapping = {
        "regular": "DejaVuSans.ttf",
        "bold": "DejaVuSans-Bold.ttf",
        "mono": "DejaVuSansMono.ttf",
        "serif": "DejaVuSerif.ttf",
    }
    candidate = ttf_dir / mapping.get(kind, "DejaVuSans.ttf")
    if candidate.is_file():
        return str(candidate)
    fallback = ttf_dir / "DejaVuSans.ttf"
    if fallback.is_file():
        return str(fallback)
    return None


def _load_pil_font(size: int, kind: str = "regular") -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = _get_font_path(kind)
    if font_path is not None:
        return ImageFont.truetype(font_path, size)
    return ImageFont.load_default()


def add_salt_pepper_noise(
    image: np.ndarray,
    ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add Salt & Pepper impulse noise to an image, preserving original dtype."""
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be in [0, 1], got {ratio}")
    arr = np.asarray(image).copy()
    if ratio == 0.0:
        return arr

    h, w = arr.shape[:2]
    probs = rng.random((h, w))
    salt_mask = probs < (ratio / 2.0)
    pepper_mask = (probs >= (ratio / 2.0)) & (probs < ratio)

    high_val: float | int = 255 if arr.dtype == np.uint8 else 1.0
    low_val: float | int = 0 if arr.dtype == np.uint8 else 0.0

    arr[salt_mask] = high_val
    arr[pepper_mask] = low_val
    return arr


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add zero-mean Gaussian noise with std `sigma` (0-255 scale), preserving dtype."""
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    arr = np.asarray(image)
    if sigma == 0.0:
        return arr.copy()

    norm, orig_dtype, has_singleton = _normalize_input_image(arr)
    noise = rng.normal(loc=0.0, scale=sigma / 255.0, size=norm.shape).astype(np.float32)
    noisy = np.clip(norm + noise, 0.0, 1.0)
    return _restore_output_image(noisy, orig_dtype, has_singleton)


def add_mixed_noise(
    image: np.ndarray,
    sp_ratio: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add Gaussian noise followed by Salt & Pepper impulse noise."""
    noisy_gauss = add_gaussian_noise(image, sigma=sigma, rng=rng)
    return add_salt_pepper_noise(noisy_gauss, ratio=sp_ratio, rng=rng)


def add_document_shadow(
    image: np.ndarray,
    rng: np.random.Generator,
    mode: str = "auto",
    min_gain: float = 0.35,
) -> np.ndarray:
    """Apply synthetic uneven illumination field S(x, y) in [min_gain, 1.0].

    Supports diagonal linear gradient (hand/page shadow) and radial vignette (desk lamp).
    Preserves original dtype and shape (2D, (H, W, 1), or 3D).
    """
    if not 0.0 < min_gain <= 1.0:
        raise ValueError(f"min_gain must be in (0, 1], got {min_gain}")
    if mode not in {"auto", "diagonal", "radial"}:
        raise ValueError(f"mode must be 'auto', 'diagonal', or 'radial', got {mode!r}")

    norm, orig_dtype, has_singleton = _normalize_input_image(np.asarray(image))
    h, w = norm.shape[:2]
    chosen = str(rng.choice(["diagonal", "radial"])) if mode == "auto" else mode

    y_coords = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_coords = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]

    if chosen == "diagonal":
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        dx = float(np.cos(angle))
        dy = float(np.sin(angle))
        proj = (x_coords - 0.5) * dx + (y_coords - 0.5) * dy
        p_min, p_max = float(proj.min()), float(proj.max())
        grad = (proj - p_min) / max(1e-6, p_max - p_min)
        gain = min_gain + (1.0 - min_gain) * grad
    else:
        cx = float(rng.uniform(0.25, 0.75))
        cy = float(rng.uniform(0.25, 0.75))
        dist = np.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2)
        d_max = max(1e-6, float(dist.max()))
        gain = 1.0 - (1.0 - min_gain) * np.clip((dist / d_max) ** 1.6, 0.0, 1.0)

    gain = np.clip(gain, min_gain, 1.0).astype(np.float32)
    if norm.ndim == 3:
        gain = gain[:, :, None]

    shadowed = np.clip(norm * gain, 0.0, 1.0)
    return _restore_output_image(shadowed, orig_dtype, has_singleton)


def generate_burst_sequence(
    image: np.ndarray,
    num_frames: int,
    sigma: float,
    rng: np.random.Generator,
    max_shift_px: float = 3.0,
    max_angle_deg: float = 1.5,
    brightness_scale: float = 1.0,
) -> list[np.ndarray]:
    """Generate a synthetic burst sequence with small affine motion + independent Gaussian noise."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")
    if not 0.0 < brightness_scale <= 1.0:
        raise ValueError(f"brightness_scale must be in (0, 1], got {brightness_scale}")

    base = np.asarray(image)
    if brightness_scale < 1.0:
        norm, orig_dtype, has_singleton = _normalize_input_image(base)
        base = _restore_output_image(
            np.clip(norm * brightness_scale, 0.0, 1.0),
            orig_dtype,
            has_singleton,
        )

    h, w = base.shape[:2]
    center = (w / 2.0, h / 2.0)

    frames: list[np.ndarray] = [add_gaussian_noise(base, sigma=sigma, rng=rng)]
    for _ in range(1, num_frames):
        dx = float(rng.uniform(-max_shift_px, max_shift_px))
        dy = float(rng.uniform(-max_shift_px, max_shift_px))
        angle = float(rng.uniform(-max_angle_deg, max_angle_deg))
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        mat[0, 2] += dx
        mat[1, 2] += dy
        warped = cv2.warpAffine(
            base,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        frames.append(add_gaussian_noise(warped, sigma=sigma, rng=rng))
    return frames


def ensure_sample_raw_images(raw_dir: Path) -> list[Path]:
    """Ensure `raw_dir` contains clean reference images; populate from skimage.data if empty."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if existing:
        return existing

    samples: dict[str, np.ndarray] = {
        "camera_gray.png": skimage_data.camera(),
        "astronaut_bgr.png": cv2.cvtColor(skimage_data.astronaut(), cv2.COLOR_RGB2BGR),
        "chelsea_bgr.png": cv2.cvtColor(skimage_data.chelsea(), cv2.COLOR_RGB2BGR),
        "coffee_bgr.png": cv2.cvtColor(skimage_data.coffee(), cv2.COLOR_RGB2BGR),
    }
    created: list[Path] = []
    for filename, img in samples.items():
        out_path = raw_dir / filename
        cv2.imwrite(str(out_path), img)
        created.append(out_path)
    return created


def _render_document_page(
    spec: dict[str, Any],
    size: tuple[int, int] = (840, 560),
) -> tuple[np.ndarray, str]:
    """Render a clean synthetic document page with crisp text and optional table/stamp."""
    w, h = size
    bg = tuple(spec.get("bg", (250, 250, 250)))
    img = Image.new("RGB", (w, h), bg)
    draw = ImageDraw.Draw(img)

    title_font = _load_pil_font(int(spec.get("title_size", 22)), spec.get("title_kind", "bold"))
    body_size = int(spec.get("body_size", 17))
    body_font = _load_pil_font(body_size, spec.get("body_kind", "regular"))
    margin_x = int(spec.get("margin_x", 48))
    y = int(spec.get("margin_y", 40))
    line_step = int(spec.get("line_step", 32))
    ink = tuple(spec.get("ink", (18, 18, 18)))
    title_color = tuple(spec.get("title_color", ink))

    gt_lines: list[str] = []

    if "title" in spec:
        title = str(spec["title"])
        draw.text((margin_x, y), title, font=title_font, fill=title_color)
        gt_lines.append(title)
        y += line_step + 8
        draw.line([(margin_x, y - 10), (w - margin_x, y - 10)], fill=(120, 120, 120), width=2)

    for line in spec.get("lines", []):
        text = str(line)
        draw.text((margin_x, y), text, font=body_font, fill=ink)
        gt_lines.append(text)
        y += line_step

    if spec.get("table"):
        table_rows: list[list[str]] = spec["table"]
        col_widths = spec.get("col_widths", [220, 120, 140, 140])
        row_h = int(spec.get("row_h", 36))
        tx0 = margin_x
        ty0 = y + 8
        for r_idx, row in enumerate(table_rows):
            cx = tx0
            ry = ty0 + r_idx * row_h
            for c_idx, cell in enumerate(row):
                cw = col_widths[c_idx]
                draw.rectangle([cx, ry, cx + cw, ry + row_h], outline=(60, 60, 60), width=1)
                draw.text((cx + 10, ry + 8), cell, font=body_font, fill=ink)
                cx += cw
            gt_lines.append(" ".join(row))
        y = ty0 + len(table_rows) * row_h + 16

    if spec.get("stamp"):
        stamp_text = str(spec["stamp"])
        stamp_font = _load_pil_font(22, "bold")
        sx, sy = w - 240, h - 120
        draw.rectangle([sx, sy, sx + 180, sy + 56], outline=(200, 35, 35), width=4)
        draw.text((sx + 20, sy + 14), stamp_text, font=stamp_font, fill=(200, 35, 35))
        gt_lines.append(stamp_text)

    bgr = cv2.cvtColor(np.asarray(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    return bgr, "\n".join(gt_lines)


def ensure_sample_document_images(doc_dir: Path) -> list[Path]:
    """Ensure `doc_dir` contains clean document PNGs paired with UTF-8 `<stem>.txt` ground truth.

    Creates 8 reproducible pages (6 English/numeric + 2 Vietnamese diacritics) if empty.
    """
    doc_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        p
        for p in doc_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in _IMAGE_EXTENSIONS
        and p.with_suffix(".txt").is_file()
    )
    if existing:
        return existing

    doc_specs: dict[str, dict[str, Any]] = {
        "doc_en_invoice_01": {
            "title": "INVOICE #2026-0412",
            "body_size": 17,
            "lines": [
                "Customer: ACME Robotics Ltd.",
                "Date: 2026-05-18",
                "Payment Terms: Net 30 Days",
                "Item A: Sensor Module  Qty 2  $45.00",
                "Item B: Optics Filter  Qty 1  $35.00",
                "Total Amount Due: $125.00",
            ],
        },
        "doc_en_report_02": {
            "title": "Adaptive Filtering Notes",
            "body_size": 16,
            "line_step": 30,
            "lines": [
                "Median filters remove impulse noise while",
                "preserving sharp document stroke edges.",
                "Non-local means averages similar patches",
                "to suppress additive Gaussian grain.",
                "Illumination division normalizes shadows",
                "across uneven mobile camera captures.",
            ],
        },
        "doc_en_margins_03": {
            "margin_x": 140,
            "margin_y": 120,
            "body_size": 17,
            "line_step": 34,
            "title": "Chapter 4 Summary",
            "lines": [
                "White borders dominate scanned pages.",
                "Ignore saturated patches when estimating",
                "background sensor noise variance.",
                "Page 12",
            ],
        },
        "doc_en_table_04": {
            "title": "Sensor Calibration Table",
            "body_size": 17,
            "row_h": 36,
            "col_widths": [220, 120, 140, 140],
            "lines": ["Batch ID: CAL-8841"],
            "table": [
                ["Metric", "Min", "Mean", "Max"],
                ["PSNR", "24.5", "31.2", "38.0"],
                ["SSIM", "0.78", "0.91", "0.97"],
                ["Latency", "12.4", "28.6", "54.1"],
            ],
        },
        "doc_en_stamp_05": {
            "title": "OFFICIAL PURCHASE ORDER",
            "title_color": (25, 65, 160),
            "body_size": 17,
            "lines": [
                "Order No: PO-99210",
                "Vendor: Precision Optics Corp",
                "Department: Computer Vision Lab",
                "Subtotal: $1,240.00",
                "Tax (8%): $99.20",
                "Grand Total: $1,339.20",
            ],
            "stamp": "APPROVED",
        },
        "doc_en_receipt_06": {
            "title": "HARDWARE STORE RECEIPT",
            "body_kind": "mono",
            "body_size": 16,
            "lines": [
                "SKU-104  LENS CAP     1   $12.50",
                "SKU-208  TRIPOD ARM   1   $48.00",
                "SKU-319  LED PANEL    2   $32.00",
                "SUBTOTAL:                 $92.50",
                "CASH PAID:               $100.00",
                "CHANGE DUE:                $7.50",
            ],
        },
        "doc_vi_invoice_01": {
            "title": "HÓA ĐƠN BÁN LẺ",
            "body_size": 17,
            "lines": [
                "CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆT NAM",
                "Cửa hàng: Thiết bị Quang học Minh Khang",
                "Sản phẩm: Bộ lọc ánh sáng số lượng 2",
                "Tổng tiền: 125.000đ",
            ],
        },
        "doc_vi_note_02": {
            "title": "GHI CHÚ KỸ THUẬT",
            "body_size": 16,
            "line_step": 30,
            "lines": [
                "Khử nhiễu tài liệu cần bảo toàn nét chữ",
                "mảnh và toàn bộ dấu tiếng Việt.",
                "Kiểm tra độ tương phản trước khi chạy OCR.",
                "Mã tài liệu: TL-02/2026",
            ],
        },
    }

    created: list[Path] = []
    for stem in sorted(doc_specs):
        bgr, gt_text = _render_document_page(doc_specs[stem])
        img_path = doc_dir / f"{stem}.png"
        txt_path = doc_dir / f"{stem}.txt"
        cv2.imwrite(str(img_path), bgr)
        txt_path.write_text(gt_text + "\n", encoding="utf-8")
        created.append(img_path)
    return created


def split_raw_images(
    image_paths: list[Path],
    tune_ratio: float = 0.5,
) -> tuple[list[Path], list[Path]]:
    """Split images deterministically by scene stem to prevent near-duplicate data leakage."""
    if not image_paths:
        return [], []
    if len(image_paths) == 1:
        return [], list(image_paths)

    sorted_paths = sorted(image_paths, key=lambda p: p.stem)
    split_idx = max(1, min(len(sorted_paths) - 1, round(len(sorted_paths) * tune_ratio)))
    return sorted_paths[:split_idx], sorted_paths[split_idx:]


@dataclass
class BenchmarkEntry:
    """Single aggregated benchmark row (schema v0.2.0)."""

    scenario: str
    method: str
    count: int
    mean_psnr_db: float
    mean_ssim: float
    mean_latency_ms: float
    classification_accuracy: float | None = None
    sigma_mae: float | None = None
    mean_cer: float | None = None
    mean_wer: float | None = None
    mean_ocr_confidence: float | None = None


def _expected_label_matched(scenario: str, detected: list[NoiseType]) -> bool:
    if scenario.startswith("salt_pepper"):
        return NoiseType.SALT_PEPPER in detected
    if scenario.startswith("gaussian"):
        return NoiseType.GAUSSIAN in detected
    if scenario.startswith("mixed"):
        return NoiseType.SALT_PEPPER in detected and NoiseType.GAUSSIAN in detected
    if scenario.startswith(("burst", "document_burst")):
        return NoiseType.BURST in detected
    if scenario.startswith("document_shadow"):
        return NoiseType.GAUSSIAN in detected
    if scenario.startswith(("document_combo", "document_ocr_stress")):
        return NoiseType.SALT_PEPPER in detected and NoiseType.GAUSSIAN in detected
    return False


def _run_reverse_mixed(
    pipeline: AdaptiveNoiseFilterPipeline,
    noisy: np.ndarray,
    *,
    apply_post_stages: bool = False,
) -> tuple[np.ndarray, float]:
    """Ablation helper: run Gaussian filter BEFORE Adaptive Median on mixed noise.

    When ``apply_post_stages`` is True, delegates M2 illumination and M3 postprocessing
    to ``pipeline.run`` so the only changed variable vs ``adaptive_auto_v020`` is filter order.
    """
    start = time.perf_counter()
    working, orig_dtype, has_singleton = _normalize_input_image(noisy)
    report = pipeline.classifier.detect(working)
    mode = pipeline._select_gaussian_filter(report.sigma_estimate, "auto")
    working = pipeline._apply_gaussian_filter(working, mode, report.sigma_estimate)
    amf_cfg = pipeline.filters_cfg.get("adaptive_median", {})
    working = adaptive_median_filter(
        working,
        initial_window=int(amf_cfg.get("initial_window", 3)),
        max_window=int(amf_cfg.get("max_window", 7)),
    )
    if apply_post_stages:
        post_res = pipeline.run(
            working,
            step_overrides={"adaptive_median": False, "gaussian": False},
        )
        working = post_res.image
    latency_ms = (time.perf_counter() - start) * 1000.0
    return _restore_output_image(working, orig_dtype, has_singleton), latency_ms


def _run_illum_before_denoise(
    pipeline: AdaptiveNoiseFilterPipeline,
    noisy: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Ablation helper: apply M2 illumination normalization BEFORE denoising."""
    start = time.perf_counter()
    illum_cfg = pipeline.pre_cfg.get("illumination", {})
    normalized = normalize_illumination(
        noisy,
        method=str(illum_cfg.get("method", "morphology_divide")),
        kernel_size=illum_cfg.get("kernel_size"),
        gaussian_sigma=float(illum_cfg.get("gaussian_sigma", 35.0)),
        target_bg=float(illum_cfg.get("target_bg", 0.92)),
        eps=float(illum_cfg.get("eps", 1e-3)),
    )
    res = pipeline.run(normalized, step_overrides={"illumination": False})
    latency_ms = (time.perf_counter() - start) * 1000.0
    return res.image, latency_ms


def _build_v010_pipeline(base_pipeline: AdaptiveNoiseFilterPipeline) -> AdaptiveNoiseFilterPipeline:
    """Construct v0.1.0 baseline config (M1 stroke_guard off, M2 off, auto-CLAHE off)."""
    cfg = copy.deepcopy(base_pipeline.config)
    cfg.setdefault("classifier", {}).setdefault("salt_pepper", {})["stroke_guard_enabled"] = False
    cfg.setdefault("preprocessing", {}).setdefault("illumination", {})["enabled"] = False
    clahe_cfg = cfg.setdefault("postprocessing", {}).setdefault("clahe", {})
    clahe_cfg["enabled"] = False
    clahe_cfg["mode"] = "off"
    return AdaptiveNoiseFilterPipeline(cfg)


def _build_v020_pipeline(base_pipeline: AdaptiveNoiseFilterPipeline) -> AdaptiveNoiseFilterPipeline:
    """Construct full v0.2.0 config (M1 stroke_guard on, M2 on, M3 auto-CLAHE on, sharpening on)."""
    cfg = copy.deepcopy(base_pipeline.config)
    cfg.setdefault("classifier", {}).setdefault("salt_pepper", {})["stroke_guard_enabled"] = True
    cfg.setdefault("preprocessing", {}).setdefault("illumination", {})["enabled"] = True
    clahe_cfg = cfg.setdefault("postprocessing", {}).setdefault("clahe", {})
    clahe_cfg["mode"] = "auto"
    cfg.setdefault("postprocessing", {}).setdefault("sharpening", {})["enabled"] = True
    return AdaptiveNoiseFilterPipeline(cfg)


def _get_ocr_engine_version() -> str:
    try:
        version = importlib.metadata.version("rapidocr-onnxruntime")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    return f"rapidocr-onnxruntime=={version}"


def _format_opt_float(val: float | None, precision: int = 4) -> str:
    if val is None:
        return "-"
    return f"{val:.{precision}f}"


def run_benchmark(
    raw_dir: Path,
    output_dir: Path,
    config_path: Path,
    seed: int = 42,
    quick: bool = False,
    doc_dir: Path | None = None,
    with_ocr: bool = False,
    ocr_profile: str = "ch_v4",
) -> dict[str, Any]:
    """Run synthetic generation, baseline comparison, and ablation study per docs/evaluation.md."""
    from noise_filter_cv.metrics.ocr_eval import normalize_ocr_profile

    resolved_ocr_profile = normalize_ocr_profile(ocr_profile)

    raw_paths = ensure_sample_raw_images(raw_dir)
    _, test_paths = split_raw_images(raw_paths, tune_ratio=0.5)
    eval_paths = test_paths[:2] if quick else test_paths

    resolved_doc_dir = doc_dir if doc_dir is not None else (raw_dir / "documents")
    doc_paths = ensure_sample_document_images(resolved_doc_dir)
    _, doc_test_paths = split_raw_images(doc_paths, tune_ratio=0.5)
    if quick:
        # Pick 1 primary EN doc + 1 VI doc if available for fast smoke coverage
        en_docs = [p for p in doc_test_paths if "_en_" in p.stem]
        vi_docs = [p for p in doc_test_paths if "_vi_" in p.stem]
        eval_doc_paths = (en_docs[:1] + vi_docs[:1]) or doc_test_paths[:2]
    else:
        eval_doc_paths = doc_test_paths

    pipeline = AdaptiveNoiseFilterPipeline.from_yaml(config_path)
    pipeline_v010 = _build_v010_pipeline(pipeline)
    pipeline_v020 = _build_v020_pipeline(pipeline)

    ocr_evaluator = None
    ocr_engine_label: str | None = None
    if with_ocr:
        from noise_filter_cv.metrics.ocr_eval import OcrEvaluator

        ocr_evaluator = (
            OcrEvaluator()
            if resolved_ocr_profile == "ch_v4"
            else OcrEvaluator(model_profile=resolved_ocr_profile)
        )
        ocr_engine_label = _get_ocr_engine_version()

    rng = np.random.default_rng(seed)

    sp_levels = [0.05, 0.15] if quick else [0.02, 0.05, 0.15, 0.30]
    gauss_levels = [10.0, 35.0] if quick else [5.0, 10.0, 20.0, 35.0, 50.0]
    mixed_levels = [(0.05, 10.0)] if quick else [(0.05, 10.0), (0.10, 25.0)]
    burst_counts = [3] if quick else [3, 5, 7]
    doc_combo_levels = [(0.05, 15.0)] if quick else [(0.03, 10.0), (0.08, 20.0)]

    records: dict[tuple[str, str], list[dict[str, float | bool | None]]] = {}
    lang_docs: dict[str, list[str]] = {"en": [], "vi": []}
    lang_records: dict[str, dict[tuple[str, str], list[dict[str, float | None]]]] = {
        "en": {},
        "vi": {},
    }

    def _record(
        scenario: str,
        method: str,
        clean: np.ndarray,
        est: np.ndarray,
        latency_ms: float,
        acc: bool | None = None,
        sigma_err: float | None = None,
        ground_truth_text: str | None = None,
        doc_lang: str | None = None,
    ) -> None:
        cer_val: float | None = None
        wer_val: float | None = None
        conf_val: float | None = None
        if ocr_evaluator is not None and ground_truth_text is not None:
            ocr_res = ocr_evaluator.evaluate(est, ground_truth_text)
            cer_val = ocr_res.cer
            wer_val = ocr_res.wer
            conf_val = ocr_res.mean_confidence

        key = (scenario, method)
        records.setdefault(key, []).append(
            {
                "psnr": compute_psnr(clean, est),
                "ssim": compute_ssim(clean, est),
                "latency_ms": latency_ms,
                "acc": acc,
                "sigma_err": sigma_err,
                "cer": cer_val,
                "wer": wer_val,
                "ocr_conf": conf_val,
            }
        )
        if doc_lang in lang_records:
            lang_records[doc_lang].setdefault(key, []).append(
                {
                    "cer": cer_val,
                    "wer": wer_val,
                    "ocr_conf": conf_val,
                }
            )

    # ── Natural image scenarios (v0.1.0 backward compatibility) ──
    for img_path in eval_paths:
        clean = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if clean is None:
            continue
        if quick and max(clean.shape[:2]) > 256:
            scale = 256.0 / max(clean.shape[:2])
            clean = cv2.resize(
                clean,
                (int(clean.shape[1] * scale), int(clean.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )

        # 1. Salt & Pepper scenarios
        for p in sp_levels:
            scen = f"salt_pepper_p={p}"
            noisy = add_salt_pepper_noise(clean, ratio=p, rng=rng)
            _record(scen, "no_filter", clean, noisy, 0.0)
            res = pipeline.run(noisy)
            _record(
                scen,
                "adaptive_auto",
                clean,
                res.image,
                res.latency_ms,
                acc=_expected_label_matched(scen, res.detected_noises),
            )

        # 2. Gaussian scenarios
        for sigma in gauss_levels:
            scen = f"gaussian_sigma={int(sigma)}"
            noisy = add_gaussian_noise(clean, sigma=sigma, rng=rng)
            _record(scen, "no_filter", clean, noisy, 0.0)

            res_auto = pipeline.run(noisy, gaussian_mode="auto")
            _record(
                scen,
                "adaptive_auto",
                clean,
                res_auto.image,
                res_auto.latency_ms,
                acc=_expected_label_matched(scen, res_auto.detected_noises),
                sigma_err=abs(res_auto.sigma_estimate - sigma),
            )

            for mode in ("wiener", "bilateral", "nlm"):
                res_m = pipeline.run(noisy, gaussian_mode=mode)
                _record(scen, f"single_{mode}", clean, res_m.image, res_m.latency_ms)

            # Ablation: CLAHE after vs before denoise
            res_clahe_after = pipeline.run(noisy, enable_clahe=True)
            _record(
                scen,
                "ablation_clahe_after",
                clean,
                res_clahe_after.image,
                res_clahe_after.latency_ms,
            )

            clahe_before_in = apply_clahe(noisy)
            res_clahe_before = pipeline.run(clahe_before_in, enable_clahe=False)
            _record(
                scen,
                "ablation_clahe_before",
                clean,
                res_clahe_before.image,
                res_clahe_before.latency_ms,
            )

        # 3. Mixed scenarios + Ablation (S&P -> Gaussian vs Gaussian -> S&P)
        for p, sigma in mixed_levels:
            scen = f"mixed_p={p}_sigma={int(sigma)}"
            noisy = add_mixed_noise(clean, sp_ratio=p, sigma=sigma, rng=rng)
            _record(scen, "no_filter", clean, noisy, 0.0)

            res_seq = pipeline.run(noisy, gaussian_mode="auto")
            _record(
                scen,
                "adaptive_auto",
                clean,
                res_seq.image,
                res_seq.latency_ms,
                acc=_expected_label_matched(scen, res_seq.detected_noises),
            )

            rev_img, rev_latency = _run_reverse_mixed(pipeline, noisy)
            _record(scen, "ablation_reverse_gaussian_first", clean, rev_img, rev_latency)

        # 4. Burst scenarios
        for n_frames in burst_counts:
            scen = f"burst_n={n_frames}_sigma=20"
            frames = generate_burst_sequence(clean, num_frames=n_frames, sigma=20.0, rng=rng)
            _record(scen, "no_filter", clean, frames[0], 0.0)
            res_burst = pipeline.run(frames)
            _record(
                scen,
                "adaptive_auto",
                clean,
                res_burst.image,
                res_burst.latency_ms,
                acc=_expected_label_matched(scen, res_burst.detected_noises),
            )

    # ── Document scenarios & OCR Ablation Study (v0.2.0 M4) ──
    # Pipeline NEVER reads <stem>.txt; gt_text is passed ONLY to _record for post-hoc OCR metrics.
    for doc_path in eval_doc_paths:
        clean_doc = cv2.imread(str(doc_path), cv2.IMREAD_UNCHANGED)
        if clean_doc is None:
            continue
        doc_lang = _doc_language(doc_path)
        if doc_lang in lang_docs:
            lang_docs[doc_lang].append(doc_path.name)
        gt_path = doc_path.with_suffix(".txt")
        gt_text = gt_path.read_text(encoding="utf-8") if gt_path.is_file() else None

        # 5. Document Shadow (uneven lighting + Gaussian sigma=10)
        scen_shadow = "document_shadow_sigma=10"
        shadow_in = add_document_shadow(clean_doc, rng=rng, mode="auto", min_gain=0.35)
        shadow_noisy = add_gaussian_noise(shadow_in, sigma=10.0, rng=rng)
        _record(
            scen_shadow,
            "no_filter",
            clean_doc,
            shadow_noisy,
            0.0,
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        for mode in ("wiener", "bilateral", "nlm"):
            res_m = pipeline_v020.run(
                shadow_noisy,
                gaussian_mode=mode,
                step_overrides=_SINGLE_FILTER_OVERRIDES,
            )
            _record(
                scen_shadow,
                f"single_{mode}",
                clean_doc,
                res_m.image,
                res_m.latency_ms,
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

        clahe_before_img = apply_clahe(shadow_noisy)
        res_cb = pipeline_v020.run(clahe_before_img, enable_clahe=False)
        _record(
            scen_shadow,
            "ablation_clahe_before",
            clean_doc,
            res_cb.image,
            res_cb.latency_ms,
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        illum_before_img, illum_before_ms = _run_illum_before_denoise(pipeline_v020, shadow_noisy)
        _record(
            scen_shadow,
            "ablation_illum_before_denoise",
            clean_doc,
            illum_before_img,
            illum_before_ms,
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        res_v010 = pipeline_v010.run(shadow_noisy)
        _record(
            scen_shadow,
            "adaptive_auto_v010",
            clean_doc,
            res_v010.image,
            res_v010.latency_ms,
            acc=_expected_label_matched(scen_shadow, res_v010.detected_noises),
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        res_v020 = pipeline_v020.run(shadow_noisy)
        _record(
            scen_shadow,
            "adaptive_auto_v020",
            clean_doc,
            res_v020.image,
            res_v020.latency_ms,
            acc=_expected_label_matched(scen_shadow, res_v020.detected_noises),
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        # 6. Document Combo (Shadow + Mixed S&P + Gaussian)
        for p, sigma in doc_combo_levels:
            scen_combo = f"document_combo_p={p}_sigma={int(sigma)}"
            combo_in = add_document_shadow(clean_doc, rng=rng, mode="auto", min_gain=0.40)
            combo_noisy = add_mixed_noise(combo_in, sp_ratio=p, sigma=sigma, rng=rng)
            _record(
                scen_combo,
                "no_filter",
                clean_doc,
                combo_noisy,
                0.0,
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

            for mode in ("wiener", "bilateral", "nlm"):
                res_m = pipeline_v020.run(
                    combo_noisy,
                    gaussian_mode=mode,
                    step_overrides=_SINGLE_FILTER_OVERRIDES,
                )
                _record(
                    scen_combo,
                    f"single_{mode}",
                    clean_doc,
                    res_m.image,
                    res_m.latency_ms,
                    ground_truth_text=gt_text,
                    doc_lang=doc_lang,
                )

            clahe_before_combo = apply_clahe(combo_noisy)
            res_cb_combo = pipeline_v020.run(clahe_before_combo, enable_clahe=False)
            _record(
                scen_combo,
                "ablation_clahe_before",
                clean_doc,
                res_cb_combo.image,
                res_cb_combo.latency_ms,
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

            rev_img, rev_ms = _run_reverse_mixed(
                pipeline_v020, combo_noisy, apply_post_stages=True
            )
            _record(
                scen_combo,
                "ablation_reverse_gaussian_first",
                clean_doc,
                rev_img,
                rev_ms,
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

            illum_before_img, illum_before_ms = _run_illum_before_denoise(
                pipeline_v020, combo_noisy
            )
            _record(
                scen_combo,
                "ablation_illum_before_denoise",
                clean_doc,
                illum_before_img,
                illum_before_ms,
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

            res_v010 = pipeline_v010.run(combo_noisy)
            _record(
                scen_combo,
                "adaptive_auto_v010",
                clean_doc,
                res_v010.image,
                res_v010.latency_ms,
                acc=_expected_label_matched(scen_combo, res_v010.detected_noises),
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

            res_v020 = pipeline_v020.run(combo_noisy)
            _record(
                scen_combo,
                "adaptive_auto_v020",
                clean_doc,
                res_v020.image,
                res_v020.latency_ms,
                acc=_expected_label_matched(scen_combo, res_v020.detected_noises),
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

        # 7. Document OCR Stress (Severe Shadow min_gain=0.22 + Mixed S&P p=0.15 + Gaussian sigma=25)
        scen_stress = "document_ocr_stress_p=0.15_sigma=25"
        stress_in = add_document_shadow(clean_doc, rng=rng, mode="auto", min_gain=0.22)
        stress_noisy = add_mixed_noise(stress_in, sp_ratio=0.15, sigma=25.0, rng=rng)
        _record(
            scen_stress,
            "no_filter",
            clean_doc,
            stress_noisy,
            0.0,
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        for mode in ("wiener", "bilateral", "nlm"):
            res_m = pipeline_v020.run(
                stress_noisy,
                gaussian_mode=mode,
                step_overrides=_SINGLE_FILTER_OVERRIDES,
            )
            _record(
                scen_stress,
                f"single_{mode}",
                clean_doc,
                res_m.image,
                res_m.latency_ms,
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

        clahe_before_stress = apply_clahe(stress_noisy)
        res_cb_stress = pipeline_v020.run(clahe_before_stress, enable_clahe=False)
        _record(
            scen_stress,
            "ablation_clahe_before",
            clean_doc,
            res_cb_stress.image,
            res_cb_stress.latency_ms,
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        rev_stress_img, rev_stress_ms = _run_reverse_mixed(
            pipeline_v020, stress_noisy, apply_post_stages=True
        )
        _record(
            scen_stress,
            "ablation_reverse_gaussian_first",
            clean_doc,
            rev_stress_img,
            rev_stress_ms,
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        illum_stress_img, illum_stress_ms = _run_illum_before_denoise(pipeline_v020, stress_noisy)
        _record(
            scen_stress,
            "ablation_illum_before_denoise",
            clean_doc,
            illum_stress_img,
            illum_stress_ms,
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        res_v010_s = pipeline_v010.run(stress_noisy)
        _record(
            scen_stress,
            "adaptive_auto_v010",
            clean_doc,
            res_v010_s.image,
            res_v010_s.latency_ms,
            acc=_expected_label_matched(scen_stress, res_v010_s.detected_noises),
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        res_v020_s = pipeline_v020.run(stress_noisy)
        _record(
            scen_stress,
            "adaptive_auto_v020",
            clean_doc,
            res_v020_s.image,
            res_v020_s.latency_ms,
            acc=_expected_label_matched(scen_stress, res_v020_s.detected_noises),
            ground_truth_text=gt_text,
            doc_lang=doc_lang,
        )

        # 8. Document Burst (low light 0.65 + hand shake +-4px / +-1.5deg + Gaussian sigma=20)
        for n_frames in burst_counts:
            scen_db = f"document_burst_n={n_frames}_sigma=20"
            frames = generate_burst_sequence(
                clean_doc,
                num_frames=n_frames,
                sigma=20.0,
                rng=rng,
                max_shift_px=4.0,
                max_angle_deg=1.5,
                brightness_scale=0.65,
            )
            _record(
                scen_db,
                "no_filter",
                clean_doc,
                frames[0],
                0.0,
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

            res_v010_b = pipeline_v010.run(frames)
            _record(
                scen_db,
                "adaptive_auto_v010",
                clean_doc,
                res_v010_b.image,
                res_v010_b.latency_ms,
                acc=_expected_label_matched(scen_db, res_v010_b.detected_noises),
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

            res_v020_b = pipeline_v020.run(frames)
            _record(
                scen_db,
                "adaptive_auto_v020",
                clean_doc,
                res_v020_b.image,
                res_v020_b.latency_ms,
                acc=_expected_label_matched(scen_db, res_v020_b.detected_noises),
                ground_truth_text=gt_text,
                doc_lang=doc_lang,
            )

    entries: list[BenchmarkEntry] = []
    for (scenario, method), rows in records.items():
        accs = [float(r["acc"]) for r in rows if r["acc"] is not None]
        errs = [float(r["sigma_err"]) for r in rows if r["sigma_err"] is not None]
        cers = [float(r["cer"]) for r in rows if r["cer"] is not None]
        wers = [float(r["wer"]) for r in rows if r["wer"] is not None]
        confs = [float(r["ocr_conf"]) for r in rows if r["ocr_conf"] is not None]
        entries.append(
            BenchmarkEntry(
                scenario=scenario,
                method=method,
                count=len(rows),
                mean_psnr_db=float(np.mean([float(r["psnr"]) for r in rows])),
                mean_ssim=float(np.mean([float(r["ssim"]) for r in rows])),
                mean_latency_ms=float(np.mean([float(r["latency_ms"]) for r in rows])),
                classification_accuracy=float(np.mean(accs)) if accs else None,
                sigma_mae=float(np.mean(errs)) if errs else None,
                mean_cer=float(np.mean(cers)) if cers else None,
                mean_wer=float(np.mean(wers)) if wers else None,
                mean_ocr_confidence=float(np.mean(confs)) if confs else None,
            )
        )

    ocr_by_language: dict[str, dict[str, Any]] = {}
    for lang_key in ("en", "vi"):
        l_recs = lang_records[lang_key]
        lang_results: list[dict[str, Any]] = []
        by_method_rows: dict[str, list[dict[str, float | None]]] = {}
        for (scenario, method), rows in l_recs.items():
            lang_results.append(
                {
                    "scenario": scenario,
                    "method": method,
                    "count": len(rows),
                    "mean_cer": _mean_or_none([r["cer"] for r in rows]),
                    "mean_wer": _mean_or_none([r["wer"] for r in rows]),
                    "mean_ocr_confidence": _mean_or_none([r["ocr_conf"] for r in rows]),
                }
            )
            by_method_rows.setdefault(method, []).extend(rows)

        ordered_methods = [m for m in _ABLATION_METHOD_ORDER if m in by_method_rows]
        for m in by_method_rows:
            if m not in ordered_methods:
                ordered_methods.append(m)

        summary_by_method: dict[str, dict[str, Any]] = {}
        for m in ordered_methods:
            m_rows = by_method_rows[m]
            summary_by_method[m] = {
                "count": len(m_rows),
                "mean_cer": _mean_or_none([r["cer"] for r in m_rows]),
                "mean_wer": _mean_or_none([r["wer"] for r in m_rows]),
                "mean_ocr_confidence": _mean_or_none([r["ocr_conf"] for r in m_rows]),
            }

        ocr_by_language[lang_key] = {
            "documents": lang_docs[lang_key],
            "summary_by_method": summary_by_method,
            "results": lang_results,
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "quick": quick,
        "ocr_engine": ocr_engine_label,
        "ocr_profile": resolved_ocr_profile if with_ocr else None,
        "eval_images": [p.name for p in eval_paths],
        "eval_document_images": [p.name for p in eval_doc_paths],
        "ocr_by_language": ocr_by_language,
        "results": [asdict(e) for e in entries],
    }

    json_path = output_dir / "benchmark_report.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        f"# Benchmark Report (`noise-filter-cv` v{SCHEMA_VERSION})",
        "",
        f"- **Schema Version:** `{SCHEMA_VERSION}`",
        f"- **Seed:** `{seed}`",
        f"- **Quick Mode:** `{quick}`",
        f"- **OCR Engine:** `{ocr_engine_label or 'disabled'}`",
        f"- **OCR Profile:** `{resolved_ocr_profile if with_ocr else 'disabled'}`",
        f"- **Eval natural images ({len(eval_paths)}):** {', '.join(p.name for p in eval_paths)}",
        (
            f"- **Eval document images ({len(eval_doc_paths)}):** "
            f"{', '.join(p.name for p in eval_doc_paths)}"
        ),
        "",
        "## Summary 1 — Single-Frame Document Ablation",
        "",
        "| Method | Scenarios | PSNR (dB) | SSIM | Latency (ms) | CER ↓ | WER ↓ | OCR Conf ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    single_frame_doc_entries = [
        e
        for e in entries
        if e.scenario.startswith("document_") and not e.scenario.startswith("document_burst_")
    ]
    method_scenario_sets = [
        {e.scenario for e in single_frame_doc_entries if e.method == m}
        for m in _SINGLE_FRAME_COMMON_METHODS
    ]
    non_empty_sets = [s for s in method_scenario_sets if s]
    common_sf_scenarios = set.intersection(*non_empty_sets) if non_empty_sets else set()

    for method in _SINGLE_FRAME_COMMON_METHODS:
        m_rows = [
            e
            for e in single_frame_doc_entries
            if e.method == method and e.scenario in common_sf_scenarios
        ]
        if not m_rows:
            continue
        m_psnr = float(np.mean([e.mean_psnr_db for e in m_rows]))
        m_ssim = float(np.mean([e.mean_ssim for e in m_rows]))
        m_lat = float(np.mean([e.mean_latency_ms for e in m_rows]))
        m_cer = _mean_or_none([e.mean_cer for e in m_rows])
        m_wer = _mean_or_none([e.mean_wer for e in m_rows])
        m_conf = _mean_or_none([e.mean_ocr_confidence for e in m_rows])
        md_lines.append(
            f"| `{method}` | {len(m_rows)} | {m_psnr:.2f} | {m_ssim:.4f} | {m_lat:.1f} | "
            f"{_format_opt_float(m_cer)} | "
            f"{_format_opt_float(m_wer)} | "
            f"{_format_opt_float(m_conf)} |"
        )

    rev_rows = [
        e for e in single_frame_doc_entries if e.method == "ablation_reverse_gaussian_first"
    ]
    if rev_rows:
        rev_scenarios = {e.scenario for e in rev_rows}
        v020_mixed_rows = [
            e
            for e in single_frame_doc_entries
            if e.method == "adaptive_auto_v020" and e.scenario in rev_scenarios
        ]
        rev_psnr = float(np.mean([e.mean_psnr_db for e in rev_rows]))
        rev_ssim = float(np.mean([e.mean_ssim for e in rev_rows]))
        rev_lat = float(np.mean([e.mean_latency_ms for e in rev_rows]))
        rev_cer = _format_opt_float(_mean_or_none([e.mean_cer for e in rev_rows]))
        rev_wer = _format_opt_float(_mean_or_none([e.mean_wer for e in rev_rows]))
        rev_conf = _format_opt_float(_mean_or_none([e.mean_ocr_confidence for e in rev_rows]))
        v020_psnr = float(np.mean([e.mean_psnr_db for e in v020_mixed_rows]))
        v020_ssim = float(np.mean([e.mean_ssim for e in v020_mixed_rows]))
        v020_cer = _format_opt_float(_mean_or_none([e.mean_cer for e in v020_mixed_rows]))
        v020_wer = _format_opt_float(_mean_or_none([e.mean_wer for e in v020_mixed_rows]))
        v020_conf = _format_opt_float(_mean_or_none([e.mean_ocr_confidence for e in v020_mixed_rows]))
        md_lines.extend(
            [
                "",
                (
                    f"> **Note (`ablation_reverse_gaussian_first`):** Evaluated only on the "
                    f"{len(rev_rows)} mixed-noise single-frame document scenarios "
                    f"(`document_combo_*`, `document_ocr_stress_*`) rather than "
                    f"`document_shadow_*`, so it is excluded from the {len(common_sf_scenarios)}-"
                    f"scenario common table above. Mixed-only mean: PSNR={rev_psnr:.2f} dB, "
                    f"SSIM={rev_ssim:.4f}, Latency={rev_lat:.1f} ms, CER={rev_cer}, "
                    f"WER={rev_wer}, OCR Conf={rev_conf} (vs `adaptive_auto_v020` on the same "
                    f"{len(rev_rows)} scenarios: PSNR={v020_psnr:.2f} dB, SSIM={v020_ssim:.4f}, "
                    f"CER={v020_cer}, WER={v020_wer}, OCR Conf={v020_conf}; see Full Results Table)."
                ),
            ]
        )

    md_lines.extend(
        [
            "",
            "## Summary 2 — Document Burst Comparison",
            "",
            "| Method | Scenarios | PSNR (dB) | SSIM | Latency (ms) | CER ↓ | WER ↓ | OCR Conf ↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    burst_doc_entries = [e for e in entries if e.scenario.startswith("document_burst_")]
    for method in _BURST_COMPARISON_METHODS:
        m_rows = [e for e in burst_doc_entries if e.method == method]
        if not m_rows:
            continue
        m_psnr = float(np.mean([e.mean_psnr_db for e in m_rows]))
        m_ssim = float(np.mean([e.mean_ssim for e in m_rows]))
        m_lat = float(np.mean([e.mean_latency_ms for e in m_rows]))
        m_cer = _mean_or_none([e.mean_cer for e in m_rows])
        m_wer = _mean_or_none([e.mean_wer for e in m_rows])
        m_conf = _mean_or_none([e.mean_ocr_confidence for e in m_rows])
        md_lines.append(
            f"| `{method}` | {len(m_rows)} | {m_psnr:.2f} | {m_ssim:.4f} | {m_lat:.1f} | "
            f"{_format_opt_float(m_cer)} | "
            f"{_format_opt_float(m_wer)} | "
            f"{_format_opt_float(m_conf)} |"
        )

    md_lines.extend(
        [
            "",
            "## OCR Language Breakdown (EN vs VI)",
            "",
            (
                "> **OCR Profile Note (`PP-OCRv4 ch` vs `PP-OCRv6 vi`):** Default "
                "`ch_v4` (`PP-OCRv4 ch`) reads English Latin text and digits accurately (`EN`), "
                "but lacks Vietnamese diacritic training (`VI`). Pass `--ocr-profile vi_v6` "
                "(or select `PP-OCRv6 vi` in the Studio UI) for diacritic-accurate Vietnamese OCR."
            ),
        ]
    )
    for lang_key, lang_title in (("en", "English Documents (EN)"), ("vi", "Vietnamese Documents (VI)")):
        lang_section = ocr_by_language[lang_key]
        docs_str = ", ".join(lang_section["documents"]) if lang_section["documents"] else "none"
        md_lines.extend(
            [
                "",
                f"### {lang_title}",
                "",
                f"- **Documents ({len(lang_section['documents'])}):** {docs_str}",
                "",
                "| Method | Evaluations | CER ↓ | WER ↓ | OCR Conf ↑ |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for method, stats in lang_section["summary_by_method"].items():
            md_lines.append(
                f"| `{method}` | {stats['count']} | "
                f"{_format_opt_float(stats['mean_cer'])} | "
                f"{_format_opt_float(stats['mean_wer'])} | "
                f"{_format_opt_float(stats['mean_ocr_confidence'])} |"
            )

    md_lines.extend(
        [
            "",
            "## Full Results Table",
            "",
            "| Scenario | Method | PSNR (dB) | SSIM | Latency (ms) | Cls Acc | Sigma MAE | CER ↓ | WER ↓ | OCR Conf ↑ |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for e in entries:
        acc_str = f"{e.classification_accuracy:.2f}" if e.classification_accuracy is not None else "-"
        mae_str = f"{e.sigma_mae:.2f}" if e.sigma_mae is not None else "-"
        md_lines.append(
            f"| {e.scenario} | {e.method} | {e.mean_psnr_db:.2f} | {e.mean_ssim:.4f} | "
            f"{e.mean_latency_ms:.1f} | {acc_str} | {mae_str} | "
            f"{_format_opt_float(e.mean_cer)} | {_format_opt_float(e.mean_wer)} | "
            f"{_format_opt_float(e.mean_ocr_confidence)} |"
        )
    md_path = output_dir / "benchmark_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run adaptive-noise-filter-cv benchmark suite.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--doc-dir",
        type=Path,
        default=None,
        help="Directory of clean document PNGs + <stem>.txt (defaults to <raw-dir>/documents).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/outputs"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick", action="store_true", help="Run a smaller subset for fast smoke check."
    )
    parser.add_argument(
        "--with-ocr",
        action="store_true",
        help="Evaluate CER/WER/confidence using optional [ocr] extra (rapidocr-onnxruntime).",
    )
    parser.add_argument(
        "--ocr-profile",
        choices=["ch_v4", "vi_v6"],
        default="ch_v4",
        help="OCR recognition profile: default 'ch_v4' (PP-OCRv4 ch) or 'vi_v6' (PP-OCRv6 vi).",
    )
    args = parser.parse_args(argv)

    report = run_benchmark(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        seed=args.seed,
        quick=args.quick,
        doc_dir=args.doc_dir,
        with_ocr=args.with_ocr,
        ocr_profile=args.ocr_profile,
    )
    print(
        f"Benchmark complete (schema v{report['schema_version']}) on "
        f"{len(report['eval_images'])} natural + {len(report['eval_document_images'])} document "
        f"images ({len(report['results'])} rows, ocr={report['ocr_engine'] or 'off'}). "
        f"Saved to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
