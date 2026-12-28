from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

_DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "vi_doc_denoiser.onnx"
_SESSION_CACHE: dict[str, Any] = {}


def resolve_dl_model_path(model_path: str | Path | None = None) -> Path:
    """Resolve the ONNX denoiser model path, falling back to models/vi_doc_denoiser.onnx."""
    if model_path is None:
        return _DEFAULT_MODEL_PATH
    path = Path(model_path)
    if path.is_absolute() or path.exists():
        return path
    repo_relative = Path(__file__).resolve().parents[3] / path
    return repo_relative if repo_relative.exists() else path


def is_onnx_denoiser_available(model_path: str | Path | None = None) -> bool:
    """Return True if onnxruntime is importable and the ONNX denoiser file exists."""
    resolved = resolve_dl_model_path(model_path)
    if not resolved.is_file():
        return False
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _get_onnx_session(model_path: Path) -> Any:
    key = str(model_path.resolve())
    if key in _SESSION_CACHE:
        return _SESSION_CACHE[key]
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "onnxruntime is required for hybrid_onnx denoising "
            "(install optional [ocr] extra or `pip install onnxruntime`)."
        ) from exc

    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX denoiser model not found: {model_path}")

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    session = ort.InferenceSession(
        str(model_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    _SESSION_CACHE[key] = session
    return session


def _to_rgb_01(image: np.ndarray) -> tuple[np.ndarray, np.dtype[Any], bool, bool]:
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3):
        raise ValueError(f"Expected 1 or 3 channels, got shape {arr.shape}")

    orig_dtype = arr.dtype
    has_singleton = arr.ndim == 3 and arr.shape[2] == 1
    is_gray = arr.ndim == 2 or has_singleton
    core = arr[:, :, 0] if has_singleton else arr

    if orig_dtype == np.uint8:
        norm = core.astype(np.float32) / 255.0
    else:
        norm = core.astype(np.float32)
        if float(np.max(norm)) > 1.0 + 1e-5:
            norm = norm / 255.0
    norm = np.clip(norm, 0.0, 1.0).astype(np.float32)

    if is_gray:
        rgb = np.repeat(norm[:, :, np.newaxis], 3, axis=2)
    else:
        rgb = cv2.cvtColor(norm, cv2.COLOR_BGR2RGB)
    return rgb, orig_dtype, is_gray, has_singleton


def _restore_from_rgb_01(
    rgb_01: np.ndarray,
    orig_dtype: np.dtype[Any],
    is_gray: bool,
    has_singleton: bool,
) -> np.ndarray:
    clipped = np.clip(rgb_01, 0.0, 1.0).astype(np.float32)
    if is_gray:
        out: np.ndarray = cv2.cvtColor(clipped, cv2.COLOR_RGB2GRAY)
        if has_singleton:
            out = out[:, :, np.newaxis]
    else:
        out = cv2.cvtColor(clipped, cv2.COLOR_RGB2BGR)

    out = np.clip(out, 0.0, 1.0)
    if orig_dtype == np.uint8:
        return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)
    if orig_dtype == np.float32:
        return out.astype(np.float32)
    return out.astype(orig_dtype)


def dl_denoise_filter(
    image: np.ndarray,
    model_path: str | Path | None = None,
) -> np.ndarray:
    """Denoise a 2D/3D document image using the finetuned ONNX Residual U-Net."""
    arr = np.asarray(image)
    if arr.size == 0:
        return arr.copy()

    rgb_01, orig_dtype, is_gray, has_singleton = _to_rgb_01(arr)
    h, w = rgb_01.shape[:2]

    # Pad to multiple of 8 for 3-scale U-Net pooling/upsampling alignment
    pad_h = (8 - (h % 8)) % 8
    pad_w = (8 - (w % 8)) % 8
    if pad_h > 0 or pad_w > 0:
        padded = cv2.copyMakeBorder(
            rgb_01,
            0,
            pad_h,
            0,
            pad_w,
            borderType=cv2.BORDER_REFLECT_101,
        )
    else:
        padded = rgb_01

    nchw = np.transpose(padded, (2, 0, 1))[np.newaxis, ...].astype(np.float32)
    resolved = resolve_dl_model_path(model_path)
    session = _get_onnx_session(resolved)
    input_name = session.get_inputs()[0].name
    pred_nchw = session.run(None, {input_name: nchw})[0]

    pred_hwc = np.transpose(pred_nchw[0], (1, 2, 0))[:h, :w, :]
    return _restore_from_rgb_01(pred_hwc, orig_dtype, is_gray, has_singleton)
