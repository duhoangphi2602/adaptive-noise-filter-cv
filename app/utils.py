from __future__ import annotations

import base64
import html
import importlib.util
import json
import math
import sys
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
    "perspective",
    "deskew",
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


def _sobel_energy_map(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return median-guarded grayscale uint8 image and Sobel ``|gx| + |gy|`` energy map."""
    rgb = to_display_rgb(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    if min(h, w) >= 3:
        gray = cv2.medianBlur(gray, 3)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    energy = np.abs(gx) + np.abs(gy)
    return gray, energy


def _coords_to_pct(best_x: int, best_y: int, w: int, h: int) -> tuple[int, int]:
    x_pct = round((best_x / (w - 1)) * 100.0) if w > 1 else 50
    y_pct = round((best_y / (h - 1)) * 100.0) if h > 1 else 50
    return (max(0, min(100, x_pct)), max(0, min(100, y_pct)))


def get_loupe_patch_options(image_shape: tuple[int, ...]) -> list[int]:
    """Return valid loupe patch sizes in ``32..256`` safely clamped to image dimensions."""
    if len(image_shape) < 2:
        raise ValueError(f"Expected image shape with at least 2 dimensions, got {image_shape}")
    h, w = int(image_shape[0]), int(image_shape[1])
    max_side = min(256, max(1, min(h, w)))
    opts = [p for p in (32, 64, 96, 128, 192, 256) if p <= max_side]
    return opts if opts else [max_side]


def default_loupe_zoom(patch_px: int) -> int:
    """Return smart default loupe magnification (2x for >=128 px patches, else 4x)."""
    return 2 if int(patch_px) >= 128 else 4


def find_text_focus_roi(image: np.ndarray, patch_px: int = 64) -> tuple[int, int]:
    """Locate high-stroke-energy text ROI percentages ``(x_pct, y_pct)`` for loupe focus."""
    if int(patch_px) < 1:
        raise ValueError(f"patch_px must be >= 1, got {patch_px}")

    gray, energy = _sobel_energy_map(image)
    h, w = gray.shape[:2]
    pw = min(int(patch_px), w)
    ph = min(int(patch_px), h)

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
    return _coords_to_pct(int(rel_x) + x_off, int(rel_y) + y_off, w, h)


def _detect_text_vertical_span(energy: np.ndarray) -> tuple[int, int] | None:
    """Return (y_min, y_max) of rows carrying meaningful median-guarded stroke energy."""
    if energy.size == 0:
        return None
    row_e = np.mean(energy, axis=1)
    max_e = float(np.max(row_e))
    if max_e <= 1e-3:
        return None
    active = np.where(row_e >= max(2.0, 0.2 * max_e))[0]
    if active.size == 0:
        return None
    return (int(active[0]), int(active[-1]))


def find_top_text_roi(image: np.ndarray, patch_px: int = 64) -> tuple[int, int]:
    """Locate highest-stroke-energy text ROI in the upper band of actual text, with fallback."""
    if int(patch_px) < 1:
        raise ValueError(f"patch_px must be >= 1, got {patch_px}")

    gray, energy = _sobel_energy_map(image)
    h, w = gray.shape[:2]
    pw = min(int(patch_px), w)
    ph = min(int(patch_px), h)

    box_energy = cv2.boxFilter(energy, ddepth=-1, ksize=(pw, ph), normalize=True)
    y_off = ph // 2 if h > ph else 0
    x_off = pw // 2 if w > pw else 0
    y_end_valid = (h - y_off) if h > ph else h
    x_end_valid = (w - x_off) if w > pw else w

    span = _detect_text_vertical_span(energy)
    if span is not None and y_end_valid > y_off:
        text_y_min, text_y_max = span
        band_half = max(ph // 2, int(0.35 * (text_y_max - text_y_min)))
        y_start = min(max(y_off, text_y_min), y_end_valid - 1)
        y_end = max(y_start + 1, min(y_end_valid, text_y_min + band_half + 1))
        if text_y_min < int(0.45 * h):
            y_end = max(y_start + 1, min(y_end, max(y_start + 1, int(0.45 * h))))
        search_map = box_energy[y_start:y_end, x_off:x_end_valid]
    else:
        y_start = y_off
        top_limit = max(ph, int(0.45 * h))
        y_end = max(y_off + 1, min(y_end_valid, top_limit)) if y_end_valid > y_off else y_end_valid
        search_map = box_energy[y_start:y_end, x_off:x_end_valid]

    if search_map.size == 0 or float(np.max(search_map)) <= 1e-3:
        return find_text_focus_roi(image, patch_px=patch_px)

    rel_y, rel_x = np.unravel_index(int(np.argmax(search_map)), search_map.shape)
    return _coords_to_pct(int(rel_x) + x_off, int(rel_y) + y_start, w, h)


def find_bottom_text_roi(image: np.ndarray, patch_px: int = 64) -> tuple[int, int]:
    """Locate highest-stroke-energy text ROI in the lower band of actual text, with fallback."""
    if int(patch_px) < 1:
        raise ValueError(f"patch_px must be >= 1, got {patch_px}")

    gray, energy = _sobel_energy_map(image)
    h, w = gray.shape[:2]
    pw = min(int(patch_px), w)
    ph = min(int(patch_px), h)

    box_energy = cv2.boxFilter(energy, ddepth=-1, ksize=(pw, ph), normalize=True)
    y_off = ph // 2 if h > ph else 0
    x_off = pw // 2 if w > pw else 0
    y_end_valid = (h - y_off) if h > ph else h
    x_end_valid = (w - x_off) if w > pw else w

    span = _detect_text_vertical_span(energy)
    if span is None:
        return find_text_focus_roi(image, patch_px=patch_px)

    text_y_min, text_y_max = span
    if text_y_max < int(0.55 * h) and (text_y_max - text_y_min) <= ph:
        return find_text_focus_roi(image, patch_px=patch_px)

    band_half = max(ph // 2, int(0.35 * (text_y_max - text_y_min)))
    band_top = max(y_off, text_y_max - band_half)
    band_bot = min(y_end_valid, max(band_top + 1, text_y_max + 1))
    if text_y_max >= int(0.55 * h):
        band_top = max(band_top, min(max(y_off, y_end_valid - 1), int(0.55 * h)))
        band_bot = max(band_top + 1, band_bot)
    y_start = min(band_top, max(y_off, y_end_valid - 1))
    search_map = box_energy[y_start:band_bot, x_off:x_end_valid]

    if search_map.size == 0 or float(np.max(search_map)) <= 1e-3:
        return find_text_focus_roi(image, patch_px=patch_px)

    rel_y, rel_x = np.unravel_index(int(np.argmax(search_map)), search_map.shape)
    return _coords_to_pct(int(rel_x) + x_off, int(rel_y) + y_start, w, h)


def find_paper_background_roi(image: np.ndarray, patch_px: int = 64) -> tuple[int, int]:
    """Locate flat, bright paper background ROI using flatness + brightness scoring."""
    if int(patch_px) < 1:
        raise ValueError(f"patch_px must be >= 1, got {patch_px}")

    gray, energy = _sobel_energy_map(image)
    h, w = gray.shape[:2]
    if float(np.ptp(gray)) < 1e-6:
        return (50, 50)

    pw = min(int(patch_px), w)
    ph = min(int(patch_px), h)
    box_energy = cv2.boxFilter(energy, ddepth=-1, ksize=(pw, ph), normalize=True)
    box_mean = cv2.boxFilter(gray.astype(np.float32), ddepth=-1, ksize=(pw, ph), normalize=True)

    y_off = ph // 2 if h > ph else 0
    x_off = pw // 2 if w > pw else 0
    y_end_valid = (h - y_off) if h > ph else h
    x_end_valid = (w - x_off) if w > pw else w

    sub_energy = box_energy[y_off:y_end_valid, x_off:x_end_valid]
    sub_mean = box_mean[y_off:y_end_valid, x_off:x_end_valid]
    if sub_energy.size == 0 or (
        float(np.ptp(sub_energy)) < 1e-6 and float(np.ptp(sub_mean)) < 1e-6
    ):
        return (50, 50)

    norm_energy = sub_energy / max(1e-3, float(np.max(sub_energy)))
    norm_mean_gray = sub_mean / 255.0
    score = -norm_energy + 0.25 * norm_mean_gray

    rel_y, rel_x = np.unravel_index(int(np.argmax(score)), score.shape)
    return _coords_to_pct(int(rel_x) + x_off, int(rel_y) + y_off, w, h)


def compute_roi_stroke_energy(
    image: np.ndarray,
    roi_box: tuple[int, int, int, int],
) -> float:
    """Compute mean median-guarded Sobel gradient energy inside ``roi_box = (x0, y0, x1, y1)``."""
    rgb = to_display_rgb(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]

    x0, y0, x1, y1 = roi_box
    x0_c = max(0, min(w, int(x0)))
    y0_c = max(0, min(h, int(y0)))
    x1_c = max(0, min(w, int(x1)))
    y1_c = max(0, min(h, int(y1)))
    if x1_c <= x0_c or y1_c <= y0_c:
        return 0.0

    patch = gray[y0_c:y1_c, x0_c:x1_c]
    if min(patch.shape[:2]) >= 3:
        patch = cv2.medianBlur(patch, 3)

    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.abs(gx) + np.abs(gy)))


def is_blank_roi(
    image: np.ndarray,
    roi_box: tuple[int, int, int, int],
    *,
    energy_threshold: float = 12.0,
) -> bool:
    """Return True when the ROI lacks meaningful text strokes (low gradient energy)."""
    return compute_roi_stroke_energy(image, roi_box) < float(energy_threshold)


def compose_split_comparison(
    before_img: np.ndarray,
    after_img: np.ndarray,
    split_pct: float = 50.0,
    *,
    divider_color: tuple[int, int, int] = (0, 220, 255),
) -> np.ndarray:
    """Composite a single RGB Before|After split comparison frame with a 2px vertical divider."""
    before_rgb = to_display_rgb(before_img)
    after_rgb = to_display_rgb(after_img)
    h, w = after_rgb.shape[:2]

    if before_rgb.shape[:2] != (h, w):
        interp = cv2.INTER_AREA if (before_rgb.shape[0] > h or before_rgb.shape[1] > w) else cv2.INTER_LINEAR
        before_rgb = cv2.resize(before_rgb, (w, h), interpolation=interp)

    pct = float(np.clip(split_pct, 0.0, 100.0))
    split_x = max(0, min(w, round((pct / 100.0) * w)))

    out = after_rgb.copy()
    if split_x > 0:
        out[:, :split_x] = before_rgb[:, :split_x]

    if w > 0:
        x_start = max(0, min(w - 1, split_x - 1))
        x_end = min(w, x_start + 2)
        col = np.asarray(
            [int(divider_color[0]), int(divider_color[1]), int(divider_color[2])],
            dtype=np.uint8,
        )
        out[:, x_start:x_end] = col

    return np.ascontiguousarray(out, dtype=np.uint8)


def _encode_rgb_png_base64(rgb: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:  # pragma: no cover - defensive OpenCV guard
        raise RuntimeError("Failed to encode PNG buffer for split comparison.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_split_comparison_html(
    before_img: np.ndarray,
    after_img: np.ndarray,
    *,
    before_label: str = "Before",
    after_label: str = "After",
    initial_split_pct: float = 50.0,
) -> str:
    """Build a self-contained HTML5/CSS/JS Before/After split-comparison slider widget."""
    before_rgb = to_display_rgb(before_img)
    after_rgb = to_display_rgb(after_img)
    h, w = after_rgb.shape[:2]

    if before_rgb.shape[:2] != (h, w):
        interp = cv2.INTER_AREA if (before_rgb.shape[0] > h or before_rgb.shape[1] > w) else cv2.INTER_LINEAR
        before_rgb = cv2.resize(before_rgb, (w, h), interpolation=interp)

    before_b64 = _encode_rgb_png_base64(before_rgb)
    after_b64 = _encode_rgb_png_base64(after_rgb)
    safe_before = html.escape(str(before_label))
    safe_after = html.escape(str(after_label))
    init_pct = float(np.clip(initial_split_pct, 0.0, 100.0))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; }}
  html, body {{
    margin: 0;
    padding: 0;
    background: transparent;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  .split-wrap {{
    width: 100%;
    max-width: 100%;
    display: flex;
    flex-direction: column;
  }}
  .split-stage {{
    position: relative;
    width: 100%;
    aspect-ratio: {w} / {h};
    max-height: 100vh;
    overflow: hidden;
    border-radius: 8px;
    border: 1px solid rgba(148, 163, 184, 0.35);
    background: #0f172a;
    user-select: none;
    touch-action: none;
    cursor: ew-resize;
    --split: {init_pct:.2f}%;
  }}
  .split-stage:focus-visible {{
    outline: 2px solid #00dcff;
    outline-offset: -2px;
  }}
  .split-stage img {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    pointer-events: none;
    display: block;
  }}
  .split-before {{
    clip-path: inset(0 calc(100% - var(--split)) 0 0);
  }}
  .split-divider {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: var(--split);
    width: 2px;
    background: #00dcff;
    box-shadow: 0 0 6px rgba(0, 0, 0, 0.55);
    transform: translateX(-1px);
    pointer-events: none;
  }}
  .split-handle {{
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 30px;
    height: 30px;
    border-radius: 999px;
    background: #00dcff;
    color: #0f172a;
    font-weight: 700;
    font-size: 13px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.45);
    border: 2px solid #ffffff;
  }}
  .split-badge {{
    position: absolute;
    top: 10px;
    padding: 3px 8px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
    background: rgba(15, 23, 42, 0.78);
    color: #f8fafc;
    pointer-events: none;
  }}
  .split-badge-left {{ left: 10px; }}
  .split-badge-right {{ right: 10px; }}
</style>
</head>
<body>
<div class="split-wrap">
  <div class="split-stage" id="split-stage" tabindex="0" role="slider"
       aria-label="Before and After split position percentage"
       aria-valuemin="0" aria-valuemax="100" aria-valuenow="{init_pct:.0f}">
    <img src="data:image/png;base64,{after_b64}" alt="{safe_after}" />
    <img class="split-before" src="data:image/png;base64,{before_b64}" alt="{safe_before}" />
    <div class="split-divider"><div class="split-handle">&harr;</div></div>
    <span class="split-badge split-badge-left">{safe_before}</span>
    <span class="split-badge split-badge-right">{safe_after}</span>
  </div>
</div>
<script>
  (function () {{
    var stage = document.getElementById("split-stage");
    var dragging = false;
    var currentPct = {init_pct:.2f};

    function setSplit(pct) {{
      var clamped = Math.max(0, Math.min(100, Number(pct)));
      currentPct = clamped;
      stage.style.setProperty("--split", clamped.toFixed(2) + "%");
      stage.setAttribute("aria-valuenow", String(Math.round(clamped)));
    }}

    function updateFromClientX(clientX) {{
      var rect = stage.getBoundingClientRect();
      if (rect.width <= 0) return;
      var pct = ((clientX - rect.left) / rect.width) * 100.0;
      setSplit(pct);
    }}

    stage.addEventListener("pointerdown", function (e) {{
      dragging = true;
      if (stage.setPointerCapture) stage.setPointerCapture(e.pointerId);
      updateFromClientX(e.clientX);
    }});
    stage.addEventListener("pointermove", function (e) {{
      if (!dragging) return;
      updateFromClientX(e.clientX);
    }});
    stage.addEventListener("pointerup", function () {{ dragging = false; }});
    stage.addEventListener("pointercancel", function () {{ dragging = false; }});
    stage.addEventListener("keydown", function (e) {{
      if (e.key === "ArrowLeft") {{
        e.preventDefault();
        setSplit(currentPct - 2);
      }} else if (e.key === "ArrowRight") {{
        e.preventDefault();
        setSplit(currentPct + 2);
      }} else if (e.key === "Home") {{
        e.preventDefault();
        setSplit(0);
      }} else if (e.key === "End") {{
        e.preventDefault();
        setSplit(100);
      }}
    }});
    setSplit({init_pct:.2f});
  }})();
</script>
</body>
</html>
"""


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

    persp_ran = (
        "perspective_correct" in applied
        or telemetry_dict.get("perspective_applied") is True
    )
    if persp_ran or "perspective" in overrides_dict:
        if persp_ran:
            stages.append(
                {
                    "stage": "Perspective Correction",
                    "status": "Ran",
                    "detail": "Rectified 4-corner document quadrilateral via homography.",
                }
            )
        else:
            persp_skip = (
                "Disabled via step override."
                if overrides_dict.get("perspective") is False
                else "No clear 4-corner document contour detected; kept original framing."
            )
            stages.append(
                {
                    "stage": "Perspective Correction",
                    "status": "Skipped",
                    "detail": persp_skip,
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

    deskew_ran = "deskew" in applied or telemetry_dict.get("deskew_applied") is True
    if deskew_ran or "deskew" in overrides_dict:
        deskew_angle = float(telemetry_dict.get("deskew_angle_deg", 0.0) or 0.0)
        if deskew_ran:
            stages.append(
                {
                    "stage": "Document Deskew",
                    "status": "Ran",
                    "detail": f"Rotated by {deskew_angle:+.2f}° to straighten horizontal text lines.",
                }
            )
        else:
            deskew_skip = (
                "Disabled via step override."
                if overrides_dict.get("deskew") is False
                else "Skew angle below correction threshold; kept original orientation."
            )
            stages.append(
                {
                    "stage": "Document Deskew",
                    "status": "Skipped",
                    "detail": deskew_skip,
                }
            )

    g_filter = next(
        (f for f in applied if f in {"wiener", "bilateral", "nlm", "hybrid_onnx"}),
        None,
    )
    if g_filter is not None:
        reason_map = {
            "wiener": "local variance Wiener smoothing for light noise",
            "bilateral": "edge-preserving bilateral smoothing for moderate noise",
            "nlm": "Non-Local Means patch averaging for stronger Gaussian grain",
            "hybrid_onnx": "finetuned Vietnamese document Residual U-Net (ONNX) for heavy noise",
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


def is_pypdfium2_available() -> bool:
    """Return True when the optional ``pypdfium2`` PDF renderer is importable."""
    if "pypdfium2" in sys.modules:
        return sys.modules["pypdfium2"] is not None
    try:
        return importlib.util.find_spec("pypdfium2") is not None
    except (ImportError, ValueError):
        return False


def render_pdf_pages(
    pdf_bytes: bytes,
    *,
    dpi: int = 200,
    max_pages: int = 50,
) -> list[np.ndarray]:
    """Render PDF bytes into contiguous ``uint8`` BGR page images using lazy ``pypdfium2``."""
    if int(dpi) < 36:
        raise ValueError(f"dpi must be >= 36, got {dpi}")
    if int(max_pages) < 1:
        raise ValueError(f"max_pages must be >= 1, got {max_pages}")
    if not pdf_bytes:
        raise ValueError("PDF payload is empty.")

    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'pypdfium2' is not installed. Run: uv sync --extra demo"
        ) from exc

    raw_bytes = bytes(pdf_bytes)
    doc = None
    pages_bgr: list[np.ndarray] = []
    scale = float(dpi) / 72.0

    try:
        doc = pdfium.PdfDocument(raw_bytes)
        total_pages = len(doc)
        if total_pages <= 0:
            raise ValueError("PDF document contains 0 pages.")
        render_count = min(total_pages, int(max_pages))
        for page_idx in range(render_count):
            page = doc[page_idx]
            bitmap = None
            try:
                bitmap = page.render(scale=scale)
                pil_img = bitmap.to_pil().convert("RGB")
                rgb = np.asarray(pil_img, dtype=np.uint8)
                bgr = np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dtype=np.uint8)
                pages_bgr.append(bgr)
            finally:
                if bitmap is not None and hasattr(bitmap, "close"):
                    bitmap.close()
                if hasattr(page, "close"):
                    page.close()
    except (ValueError, RuntimeError, OSError) as exc:
        if isinstance(exc, ValueError):
            raise
        raise ValueError(f"Could not render PDF document: {exc}") from exc
    finally:
        if doc is not None and hasattr(doc, "close"):
            doc.close()

    return pages_bgr


def _count_pdf_pages_safe(pdf_bytes: bytes) -> int | None:
    try:
        import pypdfium2 as pdfium
    except ImportError:
        return None
    doc = None
    try:
        doc = pdfium.PdfDocument(bytes(pdf_bytes))
        return len(doc)
    except (ValueError, RuntimeError, OSError):
        return None
    finally:
        if doc is not None and hasattr(doc, "close"):
            doc.close()


def load_uploaded_document_pages(
    files: list[tuple[str, bytes]],
    *,
    pdf_dpi: int = 200,
    max_pages_per_pdf: int = 50,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Load mixed image and PDF uploads into ordered page dicts and non-fatal warnings/errors."""
    if int(pdf_dpi) < 36:
        raise ValueError(f"pdf_dpi must be >= 36, got {pdf_dpi}")
    if int(max_pages_per_pdf) < 1:
        raise ValueError(f"max_pages_per_pdf must be >= 1, got {max_pages_per_pdf}")

    pages: list[dict[str, Any]] = []
    errors: list[str] = []

    for filename, raw_bytes in files:
        name = str(filename or "upload")
        suffix = Path(name).suffix.lower()
        base_stem = Path(name).stem or "page"

        if suffix == ".pdf":
            try:
                rendered = render_pdf_pages(
                    raw_bytes,
                    dpi=int(pdf_dpi),
                    max_pages=int(max_pages_per_pdf),
                )
            except ImportError as exc:
                errors.append(f"Cannot render PDF '{name}': {exc}")
                continue
            except (ValueError, RuntimeError, OSError) as exc:
                errors.append(f"Failed to load PDF '{name}': {exc}")
                continue

            if len(rendered) == int(max_pages_per_pdf):
                total_pages = _count_pdf_pages_safe(raw_bytes)
                if total_pages is not None and total_pages > int(max_pages_per_pdf):
                    errors.append(
                        f"PDF '{name}' has {total_pages} pages; truncated to first "
                        f"{int(max_pages_per_pdf)} pages."
                    )

            for page_idx, page_img in enumerate(rendered, start=1):
                pages.append(
                    {
                        "source_name": name,
                        "page_index": page_idx,
                        "label": f"{name} — Page {page_idx}",
                        "stem": f"{base_stem}_p{page_idx:03d}",
                        "image": page_img,
                    }
                )
        elif suffix in _IMAGE_EXTENSIONS:
            decoded = decode_uploaded_image(raw_bytes)
            if decoded is None:
                errors.append(
                    f"Could not decode image '{name}': file is empty, corrupted, or unsupported."
                )
                continue
            pages.append(
                {
                    "source_name": name,
                    "page_index": 1,
                    "label": name,
                    "stem": base_stem,
                    "image": decoded,
                }
            )
        else:
            errors.append(
                f"Unsupported file format for '{name}'. Supported: "
                f"{', '.join(sorted(_IMAGE_EXTENSIONS))} and .pdf."
            )

    return pages, errors
