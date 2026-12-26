from __future__ import annotations

import cv2
import numpy as np


def _normalize_channel_01(
    plane: np.ndarray,
    method: str,
    kernel_size: int | None,
    gaussian_sigma: float,
    target_bg: float,
    eps: float,
) -> np.ndarray:
    """Estimate smooth background illumination on a 2D float32 [0, 1] plane and divide it out."""
    h, w = plane.shape
    if min(h, w) < 5 or float(np.ptp(plane)) < 1e-6:
        return plane.copy()

    if method == "morphology_divide":
        if kernel_size is None:
            k = max(15, min(65, (min(h, w) // 16) | 1))
        else:
            k = max(3, int(kernel_size) | 1)
        k = min(k, min(h, w) if min(h, w) % 2 == 1 else max(3, min(h, w) - 1))
        se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        bg_raw = cv2.morphologyEx(plane, cv2.MORPH_CLOSE, se)
        smooth_sigma = max(1.0, k / 6.0)
        bg = cv2.GaussianBlur(
            bg_raw,
            (0, 0),
            sigmaX=smooth_sigma,
            borderType=cv2.BORDER_REFLECT_101,
        )
    elif method == "gaussian_divide":
        k = (max(3, int(kernel_size) | 1)) if kernel_size is not None else 0
        bg = cv2.GaussianBlur(
            plane,
            (k, k),
            sigmaX=float(gaussian_sigma),
            borderType=cv2.BORDER_REFLECT_101,
        )
    else:
        raise ValueError(
            f"Unsupported illumination method {method!r}; "
            "expected 'morphology_divide' or 'gaussian_divide'."
        )

    denom = np.maximum(bg.astype(np.float32), float(eps))
    normalized = (plane / denom) * float(target_bg)
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def normalize_illumination(
    image: np.ndarray,
    method: str = "morphology_divide",
    kernel_size: int | None = None,
    gaussian_sigma: float = 35.0,
    target_bg: float = 0.92,
    eps: float = 1e-3,
) -> np.ndarray:
    """Normalize uneven document lighting/shadows via background division on float32 [0, 1].

    Supports 2D grayscale, (H, W, 1), and 3D BGR images (normalizes LAB L channel to preserve
    ink/stamp colors). Preserves the input dtype and shape when called standalone.
    """
    if method not in ("morphology_divide", "gaussian_divide"):
        raise ValueError(
            f"Unsupported illumination method {method!r}; "
            "expected 'morphology_divide' or 'gaussian_divide'."
        )
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3):
        raise ValueError(f"Expected 1 or 3 channels, got shape {arr.shape}")

    orig_dtype = arr.dtype
    has_singleton = arr.ndim == 3 and arr.shape[2] == 1
    work = arr[:, :, 0] if has_singleton else arr

    if orig_dtype == np.uint8:
        work_01 = work.astype(np.float32) / 255.0
    elif np.issubdtype(orig_dtype, np.floating):
        work_01 = work.astype(np.float32)
        if work_01.size > 0 and float(np.max(work_01)) > 1.0 + 1e-5:
            work_01 = work_01 / 255.0
    else:
        work_01 = work.astype(np.float32) / 255.0
    work_01 = np.clip(work_01, 0.0, 1.0).astype(np.float32)

    if work_01.ndim == 2:
        out_01 = _normalize_channel_01(
            work_01,
            method=method,
            kernel_size=kernel_size,
            gaussian_sigma=gaussian_sigma,
            target_bg=target_bg,
            eps=eps,
        )
    else:
        if min(work_01.shape[:2]) < 5 or float(np.ptp(work_01)) < 1e-6:
            out_01 = work_01.copy()
        else:
            # OpenCV float32 BGR -> LAB produces L in [0, 100]
            lab = cv2.cvtColor(work_01, cv2.COLOR_BGR2LAB)
            l_01 = np.clip(lab[:, :, 0] / 100.0, 0.0, 1.0).astype(np.float32)
            l_norm_01 = _normalize_channel_01(
                l_01,
                method=method,
                kernel_size=kernel_size,
                gaussian_sigma=gaussian_sigma,
                target_bg=target_bg,
                eps=eps,
            )
            lab[:, :, 0] = np.clip(l_norm_01 * 100.0, 0.0, 100.0)
            out_01 = np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0).astype(np.float32)

    if has_singleton and out_01.ndim == 2:
        out_01 = out_01[:, :, np.newaxis]

    if orig_dtype == np.uint8:
        return np.clip(np.rint(out_01 * 255.0), 0, 255).astype(np.uint8)
    if orig_dtype == np.float32:
        return out_01.astype(np.float32)
    return out_01.astype(orig_dtype)
