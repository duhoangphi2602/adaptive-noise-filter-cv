from __future__ import annotations

import cv2
import numpy as np


def sharpen_image(
    image: np.ndarray,
    method: str = "unsharp_mask",
    amount: float = 1.2,
    radius: float = 1.0,
    threshold: int = 2,
) -> np.ndarray:
    """Sharpen a float32 [0, 1] image using unsharp mask (with soft coring) or laplacian."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Unsupported image shape for sharpen_image: {arr.shape}")

    if amount <= 0.0:
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    squeezed = False
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
        squeezed = True

    thresh_01 = float(threshold) / 255.0

    if method == "unsharp_mask":
        sigma = max(0.1, float(radius))
        blurred = cv2.GaussianBlur(arr, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
        detail = arr - blurred
        if thresh_01 > 0.0:
            # Soft coring: suppress low-amplitude flat-region noise
            mask = np.abs(detail) >= thresh_01
            detail = np.where(mask, detail, 0.0)
        out = arr + float(amount) * detail
    elif method == "laplacian":
        lap = cv2.Laplacian(arr, ddepth=cv2.CV_32F, ksize=3)
        if thresh_01 > 0.0:
            lap = np.where(np.abs(lap) >= thresh_01, lap, 0.0)
        out = arr - float(amount) * 0.25 * lap
    else:
        raise ValueError(f"Unknown sharpening method: {method!r}. Use 'unsharp_mask' or 'laplacian'.")

    out = np.clip(out, 0.0, 1.0).astype(np.float32)
    if squeezed:
        return out[:, :, np.newaxis]
    return out
