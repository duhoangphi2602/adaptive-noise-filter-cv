from __future__ import annotations

import cv2
import numpy as np


def bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply edge-preserving Bilateral filter on float32 [0, 1] image."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Unsupported image shape for bilateral_filter: {arr.shape}")

    squeezed = False
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
        squeezed = True

    min_dim = min(arr.shape[:2])
    if min_dim < 2:
        result = arr.copy()
    else:
        d_clamped = max(1, min(int(d), min_dim))
        sigma_color_01 = float(sigma_color) / 255.0 if sigma_color > 1.0 else float(sigma_color)
        result = cv2.bilateralFilter(
            arr,
            d=d_clamped,
            sigmaColor=sigma_color_01,
            sigmaSpace=float(sigma_space),
        )
        result = np.clip(result, 0.0, 1.0).astype(np.float32)

    if squeezed:
        return result[:, :, np.newaxis]
    return result
