from __future__ import annotations

import html
import json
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
    """Render HTML-escaped token-level OCR diff with semantic color badges."""
    container_style = (
        "font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; "
        "line-height: 1.75; padding: 10px 12px; border: 1px solid #cbd5e1; "
        "border-radius: 6px; background: #f8fafc; color: #0f172a; white-space: pre-wrap;"
    )
    if not diff_tokens:
        return f'<div class="ocr-diff-container" style="{container_style}"><em>No OCR tokens detected.</em></div>'

    parts: list[str] = []
    for token in diff_tokens:
        op = str(token.get("op", "equal"))
        before = html.escape(str(token.get("before", "")))
        after = html.escape(str(token.get("after", "")))
        if op == "equal":
            text = after if after else before
            parts.append(f'<span class="ocr-diff-equal" style="padding:1px 2px;">{text}</span>')
        elif op == "delete":
            parts.append(
                '<span class="ocr-diff-delete" '
                'style="background:#ffe4e6;color:#b91c1c;text-decoration:line-through;'
                'padding:1px 4px;border-radius:3px;">'
                f"{before}</span>"
            )
        elif op == "insert":
            parts.append(
                '<span class="ocr-diff-insert" '
                'style="background:#dcfce7;color:#15803d;font-weight:600;'
                'padding:1px 4px;border-radius:3px;">'
                f"{after}</span>"
            )
        elif op == "replace":
            parts.append(
                '<span class="ocr-diff-replace" '
                'style="background:#fef3c7;color:#b45309;padding:1px 4px;border-radius:3px;">'
                f'<del style="color:#b91c1c;opacity:0.85;">{before}</del> &rarr; '
                f"<strong>{after}</strong></span>"
            )
        else:
            fallback = html.escape(after or before)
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
