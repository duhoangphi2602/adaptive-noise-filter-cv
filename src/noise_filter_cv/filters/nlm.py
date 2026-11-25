from __future__ import annotations

import cv2
import numpy as np


def _clamp_odd(value: int, max_dim: int) -> int:
    limit = max(1, max_dim)
    if limit < 3:
        return 1
    v = min(max(3, int(value)), limit)
    if v % 2 == 0:
        v -= 1
    return max(3, v)


def nlm_filter(
    image: np.ndarray,
    h: float = 10.0,
    template_window_size: int = 7,
    search_window_size: int = 21,
) -> np.ndarray:
    """Apply Non-Local Means denoising on float32 [0, 1] 2D or 3D BGR image."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Unsupported image shape for nlm_filter: {arr.shape}")

    squeezed = False
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
        squeezed = True

    min_dim = min(arr.shape[:2])
    if min_dim < 3:
        result = arr.copy()
    else:
        t_win = _clamp_odd(template_window_size, min_dim)
        s_win = max(t_win, _clamp_odd(search_window_size, min_dim))
        u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)

        if u8.ndim == 2:
            denoised_u8 = cv2.fastNlMeansDenoising(
                u8,
                None,
                h=float(h),
                templateWindowSize=t_win,
                searchWindowSize=s_win,
            )
        elif u8.ndim == 3 and u8.shape[2] == 3:
            denoised_u8 = cv2.fastNlMeansDenoisingColored(
                u8,
                None,
                h=float(h),
                hColor=float(h),
                templateWindowSize=t_win,
                searchWindowSize=s_win,
            )
        else:
            raise ValueError(f"Unsupported channel count for nlm_filter: {arr.shape}")

        result = (denoised_u8.astype(np.float32) / 255.0).clip(0.0, 1.0)

    if squeezed:
        return result[:, :, np.newaxis]
    return result
