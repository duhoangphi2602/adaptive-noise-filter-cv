from __future__ import annotations

import html
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from noise_filter_cv.metrics.benchmark import (
    add_document_shadow,
    add_gaussian_noise,
    add_salt_pepper_noise,
    ensure_sample_document_images,
    ensure_sample_raw_images,
)

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_VALID_BENCHMARK_GROUPS = {"all", "salt_pepper", "gaussian", "mixed", "shadow", "burst"}
_VALID_STUDIO_STEPS = {
    "adaptive_median",
    "gaussian",
    "illumination",
    "clahe",
    "sharpening",
}
_VALID_STEP_MODES = {"Auto", "Force On", "Off"}


def to_display_rgb(image: np.ndarray) -> np.ndarray:
    """Convert uint8 or float32 [0, 1] image (2D, (H, W, 1), or 3D BGR) to contiguous uint8 RGB."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3):
        raise ValueError(f"Expected 1 or 3 channels, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Image dimensions must be non-zero, got shape {arr.shape}")

    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]

    if arr.dtype == np.uint8:
        u8 = arr
    elif np.issubdtype(arr.dtype, np.floating):
        f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        if f.size > 0 and float(np.max(f)) > 1.0 + 1e-5:
            u8 = np.clip(np.rint(f), 0.0, 255.0).astype(np.uint8)
        else:
            u8 = np.clip(np.rint(f * 255.0), 0.0, 255.0).astype(np.uint8)
    else:
        u8 = np.clip(arr, 0, 255).astype(np.uint8)

    if u8.ndim == 2:
        rgb = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(u8, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def overlay_sp_mask(
    image: np.ndarray,
    sp_mask: np.ndarray | None,
    alpha: float = 0.5,
    color: tuple[int, int, int] = (255, 0, 128),
) -> np.ndarray:
    """Blend translucent highlight color over pixels where ``sp_mask`` is True."""
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")

    rgb_in = to_display_rgb(image)
    if sp_mask is None:
        return rgb_in.copy()

    mask = np.asarray(sp_mask)
    if mask.ndim != 2 or mask.shape[:2] != rgb_in.shape[:2]:
        raise ValueError(
            f"sp_mask must be 2D with shape {rgb_in.shape[:2]}, got shape {mask.shape}"
        )

    mask_bool = mask.astype(bool)
    if not np.any(mask_bool):
        return rgb_in.copy()

    out = rgb_in.astype(np.float32)
    col = np.asarray(color, dtype=np.float32)
    out[mask_bool] = (1.0 - float(alpha)) * out[mask_bool] + float(alpha) * col
    return np.ascontiguousarray(np.clip(np.rint(out), 0.0, 255.0), dtype=np.uint8)


def crop_loupe_pair(
    before_img: np.ndarray,
    after_img: np.ndarray,
    x_pct: float,
    y_pct: float,
    patch_px: int = 64,
    scale: int = 4,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Crop synchronized ROI from before/after images and upscale using nearest-neighbor."""
    if int(patch_px) < 1:
        raise ValueError(f"patch_px must be >= 1, got {patch_px}")
    if int(scale) < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")

    before_rgb = to_display_rgb(before_img)
    after_rgb = to_display_rgb(after_img)

    h = min(before_rgb.shape[0], after_rgb.shape[0])
    w = min(before_rgb.shape[1], after_rgb.shape[1])

    pw = min(int(patch_px), w)
    ph = min(int(patch_px), h)

    x_pct_c = float(np.clip(x_pct, 0.0, 100.0))
    y_pct_c = float(np.clip(y_pct, 0.0, 100.0))

    cx = round((x_pct_c / 100.0) * max(0, w - 1))
    cy = round((y_pct_c / 100.0) * max(0, h - 1))

    x0 = max(0, min(w - pw, cx - pw // 2))
    y0 = max(0, min(h - ph, cy - ph // 2))
    x1 = x0 + pw
    y1 = y0 + ph

    crop_b = before_rgb[y0:y1, x0:x1]
    crop_a = after_rgb[y0:y1, x0:x1]

    target_size = (pw * int(scale), ph * int(scale))
    zoom_b = cv2.resize(crop_b, target_size, interpolation=cv2.INTER_NEAREST)
    zoom_a = cv2.resize(crop_a, target_size, interpolation=cv2.INTER_NEAREST)

    return (
        np.ascontiguousarray(zoom_b, dtype=np.uint8),
        np.ascontiguousarray(zoom_a, dtype=np.uint8),
        (int(x0), int(y0), int(x1), int(y1)),
    )


def draw_roi_box(
    image: np.ndarray,
    roi_box: tuple[int, int, int, int],
    color: tuple[int, int, int] = (0, 220, 255),
) -> np.ndarray:
    """Draw ROI bounding box on an RGB copy of ``image``."""
    rgb = to_display_rgb(image).copy()
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = roi_box

    x0_c = max(0, min(w - 1, int(x0)))
    y0_c = max(0, min(h - 1, int(y0)))
    x1_c = max(x0_c, min(w - 1, int(x1) - 1))
    y1_c = max(y0_c, min(h - 1, int(y1) - 1))

    thickness = max(2, min(h, w) // 180)
    col = (int(color[0]), int(color[1]), int(color[2]))
    cv2.rectangle(rgb, (x0_c, y0_c), (x1_c, y1_c), color=col, thickness=thickness)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def render_ocr_diff_html(diff_tokens: list[dict[str, str]]) -> str:
    """Render HTML-escaped token-level OCR diff with WCAG non-color-only cues."""
    container_style = (
        "font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; "
        "line-height: 1.75; padding: 10px 12px; border: 1px solid #cbd5e1; "
        "border-radius: 6px; background: #f8fafc; color: #0f172a; white-space: pre-wrap;"
    )
    if not diff_tokens:
        return (
            f'<div class="ocr-diff-container" style="{container_style}">'
            "<em>No OCR tokens detected.</em></div>"
        )

    parts: list[str] = []
    for token in diff_tokens:
        op = str(token.get("op", "equal"))
        before = html.escape(str(token.get("before", "")))
        after = html.escape(str(token.get("after", "")))
        if op == "equal":
            text = after if after else before
            parts.append(
                f'<span class="ocr-diff-equal" data-op="equal" style="padding:1px 2px;">'
                f"{text}</span>"
            )
        elif op == "delete":
            parts.append(
                '<span class="ocr-diff-delete" data-op="delete" title="Removed token" '
                'style="background:#ffe4e6;color:#b91c1c;text-decoration:line-through;'
                'padding:1px 4px;border-radius:3px;">'
                '<span aria-label="removed">\u2212</span> '
                f"{before}</span>"
            )
        elif op == "insert":
            parts.append(
                '<span class="ocr-diff-insert" data-op="insert" title="Added token" '
                'style="background:#dcfce7;color:#15803d;font-weight:600;'
                'padding:1px 4px;border-radius:3px;">'
                '<span aria-label="added">+</span> '
                f"{after}</span>"
            )
        elif op == "replace":
            parts.append(
                '<span class="ocr-diff-replace" data-op="replace" title="Replaced token" '
                'style="background:#fef3c7;color:#b45309;padding:1px 4px;border-radius:3px;">'
                f'<del style="color:#b91c1c;opacity:0.85;">{before}</del> &rarr; '
                f"<strong>{after}</strong></span>"
            )
        else:
            fallback = after if after else before
            parts.append(f"<span>{fallback}</span>")

    return f'<div class="ocr-diff-container" style="{container_style}">{" ".join(parts)}</div>'


def filter_benchmark_results(
    results: list[dict[str, Any]],
    group: str,
) -> list[dict[str, Any]]:
    """Filter benchmark result entries by scenario group."""
    g = str(group).strip().lower()
    if g not in _VALID_BENCHMARK_GROUPS:
        raise ValueError(
            f"Unsupported benchmark group {group!r}; expected one of {sorted(_VALID_BENCHMARK_GROUPS)}"
        )
    if g == "all":
        return list(results)

    prefixes_map: dict[str, tuple[str, ...]] = {
        "salt_pepper": ("salt_pepper",),
        "gaussian": ("gaussian",),
        "mixed": ("mixed",),
        "shadow": ("document_shadow", "document_combo", "document_ocr_stress"),
        "burst": ("burst", "document_burst"),
    }
    prefixes = prefixes_map[g]
    return [row for row in results if str(row.get("scenario", "")).startswith(prefixes)]


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray | None:
    """Safely decode raw image bytes into BGR/grayscale numpy array, or None on error."""
    if not raw_bytes:
        return None
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    if buf.size == 0:
        return None
    try:
        decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    except cv2.error:
        return None
    if decoded is None or decoded.size == 0:
        return None
    if decoded.ndim == 3 and decoded.shape[2] == 4:
        decoded = cv2.cvtColor(decoded, cv2.COLOR_BGRA2BGR)
    if decoded.ndim not in (2, 3) or (decoded.ndim == 3 and decoded.shape[2] not in (1, 3)):
        return None
    return decoded


def load_sample_catalog(
    raw_dir: Path | str = Path("data/raw"),
    doc_dir: Path | str = Path("data/raw/documents"),
) -> list[dict[str, Any]]:
    """Load sample documents and natural images, auto-populating empty directories."""
    raw_path = Path(raw_dir)
    doc_path = Path(doc_dir)

    doc_files: list[Path] = []
    if doc_path.is_dir():
        doc_files = sorted(
            p for p in doc_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
    if not doc_files:
        try:
            doc_files = ensure_sample_document_images(doc_path)
        except (OSError, RuntimeError, ValueError):
            doc_files = []

    raw_files: list[Path] = []
    if raw_path.is_dir():
        raw_files = sorted(
            p for p in raw_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
        )
    if not raw_files:
        try:
            raw_files = ensure_sample_raw_images(raw_path)
        except (OSError, RuntimeError, ValueError):
            raw_files = []

    catalog: list[dict[str, Any]] = []
    for p in sorted(doc_files, key=lambda item: item.name):
        gt_path = p.with_suffix(".txt")
        gt_text = gt_path.read_text(encoding="utf-8").strip() if gt_path.is_file() else ""
        catalog.append(
            {
                "label": f"[Doc] {p.name}",
                "name": p.name,
                "path": p,
                "category": "document",
                "ground_truth": gt_text,
            }
        )
    for p in sorted(raw_files, key=lambda item: item.name):
        catalog.append(
            {
                "label": f"[Sample] {p.name}",
                "name": p.name,
                "path": p,
                "category": "natural",
                "ground_truth": "",
            }
        )
    return catalog


def apply_synthetic_degradation(
    image: np.ndarray,
    sp_ratio: float = 0.0,
    gaussian_sigma: float = 0.0,
    shadow_mode: str = "off",
    seed: int = 42,
    min_gain: float = 0.30,
) -> np.ndarray:
    """Apply deterministic synthetic shadow, Gaussian, and Salt & Pepper degradations."""
    rng = np.random.default_rng(seed)
    out = np.asarray(image).copy()
    if shadow_mode != "off":
        out = add_document_shadow(out, rng=rng, mode=shadow_mode, min_gain=min_gain)
    if gaussian_sigma > 0.0:
        out = add_gaussian_noise(out, sigma=float(gaussian_sigma), rng=rng)
    if sp_ratio > 0.0:
        out = add_salt_pepper_noise(out, ratio=float(sp_ratio), rng=rng)
    return out


def parse_benchmark_report_json(
    raw_content: str | bytes,
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse and validate a benchmark_report.json payload defensively."""
    try:
        text = raw_content.decode("utf-8") if isinstance(raw_content, (bytes, bytearray)) else raw_content
    except UnicodeDecodeError as exc:
        return None, f"Could not decode JSON file as UTF-8: {exc}"

    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"Malformed JSON file: {exc}"

    if not isinstance(payload, dict):
        return None, "Invalid benchmark JSON: top-level value must be an object."
    results = payload.get("results")
    if not isinstance(results, list):
        return None, "Invalid benchmark JSON: missing required list field `'results'`."
    return payload, None


def discover_config_files(configs_dir: Path | str = Path("configs")) -> list[str]:
    """Discover YAML configuration files, prioritizing configs/default.yaml."""
    cdir = Path(configs_dir)
    if not cdir.is_dir():
        return ["configs/default.yaml"]
    found = sorted(
        str(p) for p in cdir.iterdir() if p.is_file() and p.suffix.lower() in {".yaml", ".yml"}
    )
    default_cfg = str(cdir / "default.yaml")
    if default_cfg in found:
        found.remove(default_cfg)
        found.insert(0, default_cfg)
    return found or ["configs/default.yaml"]


def find_text_focus_roi(image: np.ndarray, patch_px: int = 64) -> tuple[int, int]:
    """Locate high-stroke-energy text ROI percentages ``(x_pct, y_pct)`` for 4x loupe focus."""
    if int(patch_px) < 1:
        raise ValueError(f"patch_px must be >= 1, got {patch_px}")

    rgb = to_display_rgb(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    pw = min(int(patch_px), w)
    ph = min(int(patch_px), h)

    if min(h, w) >= 3:
        gray = cv2.medianBlur(gray, 3)

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = np.abs(gx) + np.abs(gy)
    box_energy = cv2.boxFilter(energy, ddepth=-1, ksize=(pw, ph), normalize=True)

    if w > pw and h > ph:
        y_off = ph // 2
        x_off = pw // 2
        search_map = box_energy[y_off : h - y_off, x_off : w - x_off]
    else:
        y_off = 0
        x_off = 0
        search_map = box_energy

    if search_map.size == 0 or float(np.max(search_map)) <= 1e-3:
        return (50, 50)

    rel_y, rel_x = np.unravel_index(int(np.argmax(search_map)), search_map.shape)
    best_y = int(rel_y) + y_off
    best_x = int(rel_x) + x_off

    x_pct = round((best_x / (w - 1)) * 100.0) if w > 1 else 50
    y_pct = round((best_y / (h - 1)) * 100.0) if h > 1 else 50
    return (max(0, min(100, x_pct)), max(0, min(100, y_pct)))


def estimate_uneven_illumination(
    image: np.ndarray,
    grid_size: int = 4,
    spread_threshold: float = 0.16,
    *,
    is_document: bool = True,
) -> bool:
    """Detect uneven shadows or dark document backgrounds using median-guarded grid p90."""
    if not is_document:
        return False

    rgb = to_display_rgb(image)
    gray_u8 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray_u8.shape[:2]
    if min(h, w) >= 3:
        gray_u8 = cv2.medianBlur(gray_u8, 3)

    gray_01 = gray_u8.astype(np.float32) / 255.0
    g = max(1, min(int(grid_size), min(h, w)))

    block_p90s: list[float] = []
    for row_band in np.array_split(gray_01, g, axis=0):
        for block in np.array_split(row_band, g, axis=1):
            if block.size > 0:
                block_p90s.append(float(np.percentile(block, 90)))

    if not block_p90s:
        return False

    spread = max(block_p90s) - min(block_p90s)
    median_p90 = float(np.median(block_p90s))
    return bool(spread >= float(spread_threshold) or median_p90 < 0.72)


def get_studio_presets() -> dict[str, dict[str, Any]]:
    """Return built-in 1-click presets for Tab 1 (Document Studio & X-Ray)."""
    return {
        "Demo: Mixed Noise + Shadow": {
            "sample_prefix": "doc_en_invoice_01.png",
            "sp_ratio": 0.05,
            "gauss_sigma": 15.0,
            "shadow_mode": "diagonal",
            "seed": 42,
            "auto_restore": True,
            "gaussian_mode": "auto",
            "clahe_mode": "auto",
            "steps": "Auto",
        },
        "Demo: Heavy S&P + Gaussian": {
            "sample_prefix": "doc_en_report_02.png",
            "sp_ratio": 0.12,
            "gauss_sigma": 20.0,
            "shadow_mode": "off",
            "seed": 42,
            "auto_restore": True,
            "gaussian_mode": "auto",
            "clahe_mode": "auto",
            "steps": "Auto",
        },
        "Demo: Low-Light Receipt": {
            "sample_prefix": "doc_en_receipt_06.png",
            "sp_ratio": 0.02,
            "gauss_sigma": 10.0,
            "shadow_mode": "radial",
            "seed": 42,
            "auto_restore": True,
            "gaussian_mode": "auto",
            "clahe_mode": "auto",
            "steps": "Auto",
        },
        "Clean Document (Auto-Skip)": {
            "sample_prefix": "doc_en_invoice_01.png",
            "sp_ratio": 0.0,
            "gauss_sigma": 0.0,
            "shadow_mode": "off",
            "seed": 42,
            "auto_restore": True,
            "gaussian_mode": "auto",
            "clahe_mode": "auto",
            "steps": "Auto",
        },
        "Custom": {"custom": True},
    }


def get_burst_presets() -> dict[str, dict[str, Any]]:
    """Return built-in 1-click presets for Tab 2 (Burst Document Lab)."""
    return {
        "Hand-Held Dark Receipt (5 Frames)": {
            "num_frames": 5,
            "sigma": 20.0,
            "max_shift_px": 3.0,
            "brightness_scale": 0.65,
            "seed": 42,
            "illumination": True,
            "clahe_mode": "auto",
        },
        "Heavy Shake + Low Light (7 Frames)": {
            "num_frames": 7,
            "sigma": 28.0,
            "max_shift_px": 5.5,
            "brightness_scale": 0.50,
            "seed": 42,
            "illumination": True,
            "clahe_mode": "auto",
        },
        "Fallback Demo (<3 Frames)": {
            "num_frames": 2,
            "sigma": 20.0,
            "max_shift_px": 3.0,
            "brightness_scale": 0.65,
            "seed": 42,
            "illumination": True,
            "clahe_mode": "auto",
        },
        "Custom": {"custom": True},
    }


def resolve_studio_step_overrides(
    step_modes: dict[str, str],
    uneven_illum: bool,
) -> dict[str, bool]:
    """Resolve UI step modes (``Auto`` | ``Force On`` | ``Off``) into ``step_overrides``."""
    unknown_steps = set(step_modes.keys()) - _VALID_STUDIO_STEPS
    if unknown_steps:
        raise ValueError(
            f"Unknown studio step(s): {sorted(unknown_steps)}; "
            f"expected subset of {sorted(_VALID_STUDIO_STEPS)}"
        )

    overrides: dict[str, bool] = {}
    for step, mode in step_modes.items():
        if mode not in _VALID_STEP_MODES:
            raise ValueError(
                f"Unsupported mode {mode!r} for step {step!r}; "
                f"expected one of {sorted(_VALID_STEP_MODES)}"
            )
        if step == "illumination":
            if mode == "Auto":
                overrides[step] = bool(uneven_illum)
            elif mode == "Force On":
                overrides[step] = True
            else:
                overrides[step] = False
        else:
            if mode == "Force On":
                overrides[step] = True
            elif mode == "Off":
                overrides[step] = False
    return overrides


def explain_pipeline_stages(result: Any) -> list[dict[str, str]]:
    """Generate ordered plain-language stage status explanations from a PipelineResult."""
    raw_noises = getattr(result, "detected_noises", None) or []
    noise_vals = {str(getattr(n, "value", n)) for n in raw_noises}
    applied = [str(f) for f in (getattr(result, "applied_filters", None) or [])]
    sigma = float(getattr(result, "sigma_estimate", 0.0) or 0.0)
    telemetry = getattr(result, "telemetry", None)
    telemetry_dict = telemetry if isinstance(telemetry, dict) else {}
    overrides = telemetry_dict.get("step_overrides")
    overrides_dict = overrides if isinstance(overrides, dict) else {}
    sp_mask = getattr(result, "sp_mask", None)

    stages: list[dict[str, str]] = []

    burst_method = telemetry_dict.get("burst_method")
    has_burst = (
        bool(burst_method)
        or "burst_fallback_single_frame" in applied
        or "burst" in noise_vals
        or any(f.startswith("burst_") for f in applied)
    )
    if has_burst:
        if burst_method:
            stages.append(
                {
                    "stage": "Burst Alignment",
                    "status": "Ran",
                    "detail": f"Aligned and merged burst frames via `{burst_method}`.",
                }
            )
        else:
            stages.append(
                {
                    "stage": "Burst Alignment",
                    "status": "Skipped",
                    "detail": "Fell back to single-frame processing (< 3 frames or burst disabled).",
                }
            )

    if "adaptive_median" in applied:
        if sp_mask is not None:
            flagged = int(np.sum(np.asarray(sp_mask, dtype=bool)))
            amf_detail = (
                f"Removed isolated impulse pixels ({flagged} px flagged) while preserving strokes."
            )
        elif overrides_dict.get("adaptive_median") is True:
            amf_detail = "Forced on to suppress isolated impulse pixels while preserving edges."
        else:
            amf_detail = "Removed detected Salt & Pepper impulses while preserving sharp edges."
        stages.append({"stage": "Adaptive Median (M1)", "status": "Ran", "detail": amf_detail})
    else:
        amf_skip = (
            "Disabled via step override."
            if overrides_dict.get("adaptive_median") is False
            else "No significant Salt & Pepper impulse noise detected."
        )
        stages.append({"stage": "Adaptive Median (M1)", "status": "Skipped", "detail": amf_skip})

    g_filter = next((f for f in applied if f in {"wiener", "bilateral", "nlm"}), None)
    if g_filter is not None:
        reason_map = {
            "wiener": "local variance Wiener smoothing for light noise",
            "bilateral": "edge-preserving bilateral smoothing for moderate noise",
            "nlm": "Non-Local Means patch averaging for stronger Gaussian grain",
        }
        stages.append(
            {
                "stage": "Gaussian Denoiser",
                "status": "Ran",
                "detail": (
                    f"Selected `{g_filter}` ({reason_map[g_filter]}; sigma={sigma:.2f})."
                ),
            }
        )
    else:
        g_skip = (
            "Disabled via step override."
            if overrides_dict.get("gaussian") is False
            else f"Estimated Gaussian noise below threshold (sigma={sigma:.2f})."
        )
        stages.append({"stage": "Gaussian Denoiser", "status": "Skipped", "detail": g_skip})

    illum_ran = (
        "illumination_normalize" in applied
        or telemetry_dict.get("illumination_applied") is True
    )
    if illum_ran:
        stages.append(
            {
                "stage": "Illumination Norm (M2)",
                "status": "Ran",
                "detail": "Normalized uneven background lighting and shadow gradients after denoising.",
            }
        )
    else:
        illum_skip = (
            "Skipped (uniform background, non-document input, or disabled)."
            if overrides_dict.get("illumination") is False
            else "Illumination normalization was not enabled."
        )
        stages.append(
            {"stage": "Illumination Norm (M2)", "status": "Skipped", "detail": illum_skip}
        )

    clahe_ran = "clahe" in applied or telemetry_dict.get("clahe_triggered") is True
    clahe_mode = str(telemetry_dict.get("clahe_mode", "auto"))
    clahe_reason = telemetry_dict.get("clahe_reason")
    if clahe_ran:
        reason_txt = f" ({clahe_reason})" if clahe_reason else ""
        stages.append(
            {
                "stage": "CLAHE Contrast (M3)",
                "status": "Ran",
                "detail": f"Boosted local text contrast in `{clahe_mode}` mode{reason_txt}.",
            }
        )
    else:
        if overrides_dict.get("clahe") is False or clahe_mode == "off":
            clahe_skip = f"Skipped (CLAHE mode is `{clahe_mode}` or disabled)."
        else:
            clahe_skip = (
                f"Skipped automatically (luminance & contrast already healthy; mode=`{clahe_mode}`)."
            )
        stages.append({"stage": "CLAHE Contrast (M3)", "status": "Skipped", "detail": clahe_skip})

    s_filter = next((f for f in applied if f.startswith("sharpen_")), None)
    if s_filter is not None:
        stages.append(
            {
                "stage": "Unsharp Sharpening",
                "status": "Ran",
                "detail": f"Crispened text and edge contours via `{s_filter}`.",
            }
        )
    else:
        s_skip = (
            "Disabled via step override."
            if overrides_dict.get("sharpening") is False
            else "Skipped automatically (no upstream filters ran on clean input)."
        )
        stages.append({"stage": "Unsharp Sharpening", "status": "Skipped", "detail": s_skip})

    return stages


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def summarize_benchmark_takeaways(
    results: list[dict[str, Any]],
    ocr_by_language: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize key PSNR, EN CER, and burst gains without crashing on partial payloads."""
    rows = [r for r in results if isinstance(r, dict)]
    total_rows = len(rows)
    total_scenarios = len({str(r["scenario"]) for r in rows if r.get("scenario") is not None})

    by_scenario: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        scen = row.get("scenario")
        method = row.get("method")
        if scen is not None and method is not None:
            by_scenario[str(scen)][str(method)] = row

    gains_by_method: dict[str, list[float]] = defaultdict(list)
    burst_gains: list[float] = []

    for scen, method_map in by_scenario.items():
        nf_psnr = _finite_float(method_map.get("no_filter", {}).get("mean_psnr_db"))
        if nf_psnr is None:
            continue

        other_psnrs: list[float] = []
        for method, row in method_map.items():
            if method == "no_filter":
                continue
            val = _finite_float(row.get("mean_psnr_db"))
            if val is not None:
                gains_by_method[method].append(val - nf_psnr)
                other_psnrs.append(val)

        if scen.startswith(("burst", "document_burst")) and other_psnrs:
            burst_gains.append(max(other_psnrs) - nf_psnr)

    best_psnr_method: str | None = None
    best_psnr_gain_db: float | None = None
    if gains_by_method:
        best_psnr_method, best_psnr_gain_db = max(
            ((m, sum(vals) / len(vals)) for m, vals in gains_by_method.items()),
            key=lambda item: (item[1], item[0]),
        )

    burst_vs_single_psnr_gain_db: float | None = (
        sum(burst_gains) / len(burst_gains) if burst_gains else None
    )

    best_en_cer_method: str | None = None
    best_en_cer_drop: float | None = None
    if isinstance(ocr_by_language, dict):
        en_section = ocr_by_language.get("en")
        summary = en_section.get("summary_by_method") if isinstance(en_section, dict) else None
        if isinstance(summary, dict):
            nf_entry = summary.get("no_filter")
            nf_cer = _finite_float(nf_entry.get("mean_cer")) if isinstance(nf_entry, dict) else None
            if nf_cer is not None:
                cer_drops: list[tuple[str, float]] = []
                for method, stats in summary.items():
                    if method == "no_filter" or not isinstance(stats, dict):
                        continue
                    cer = _finite_float(stats.get("mean_cer"))
                    if cer is not None:
                        cer_drops.append((str(method), nf_cer - cer))
                if cer_drops:
                    best_en_cer_method, best_en_cer_drop = max(
                        cer_drops,
                        key=lambda item: (item[1], item[0]),
                    )

    return {
        "best_psnr_method": best_psnr_method,
        "best_psnr_gain_db": best_psnr_gain_db,
        "best_en_cer_method": best_en_cer_method,
        "best_en_cer_drop": best_en_cer_drop,
        "burst_vs_single_psnr_gain_db": burst_vs_single_psnr_gain_db,
        "total_scenarios": total_scenarios,
        "total_rows": total_rows,
    }


def format_benchmark_value(value: Any, *, decimals: int = 2) -> str:
    """Format numeric benchmark metrics cleanly, returning ``—`` for null or non-finite values."""
    if int(decimals) < 0:
        raise ValueError(f"decimals must be >= 0, got {decimals}")
    num = _finite_float(value)
    if num is None:
        return "\u2014"
    return f"{num:.{int(decimals)}f}"
