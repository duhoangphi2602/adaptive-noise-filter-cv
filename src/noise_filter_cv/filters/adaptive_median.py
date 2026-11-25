from __future__ import annotations

import cv2
import numpy as np


def _normalize_odd_window(size: int, max_allowed: int) -> int:
    """Clamp window size to an odd integer >= 3 (or 1 if image is tiny)."""
    limit = max(1, max_allowed)
    if limit < 3:
        return 1
    clamped = min(max(3, size), limit)
    if clamped % 2 == 0:
        clamped -= 1
    return max(3, clamped)


def _adaptive_median_2d(channel: np.ndarray, initial_window: int, max_window: int) -> np.ndarray:
    """Vectorized Adaptive Median Filter on a 2D float32 [0, 1] channel."""
    h, w = channel.shape
    min_dim = min(h, w)
    if min_dim < 3:
        return channel.copy()

    w_init = _normalize_odd_window(initial_window, min_dim)
    w_max = max(w_init, _normalize_odd_window(max_window, min_dim))

    # cv2.medianBlur with ksize > 5 requires uint8; run morphology/median in float32/uint8 cleanly
    u8 = np.clip(np.rint(channel * 255.0), 0, 255).astype(np.uint8)
    out = channel.copy()
    resolved = np.zeros((h, w), dtype=bool)

    for ksize in range(w_init, w_max + 1, 2):
        kernel = np.ones((ksize, ksize), dtype=np.uint8)
        z_min = cv2.erode(channel, kernel, borderType=cv2.BORDER_REFLECT)
        z_max = cv2.dilate(channel, kernel, borderType=cv2.BORDER_REFLECT)
        if ksize <= 5:
            z_med = cv2.medianBlur(channel, ksize)
        else:
            z_med = cv2.medianBlur(u8, ksize).astype(np.float32) / 255.0

        # Stage A: check if median itself is non-impulse
        stage_a = (z_med > z_min) & (z_med < z_max)
        # Stage B: keep original pixel if it is not an impulse
        stage_b_keep = (channel > z_min) & (channel < z_max)

        active = (~resolved) & stage_a
        out[active & stage_b_keep] = channel[active & stage_b_keep]
        out[active & (~stage_b_keep)] = z_med[active & (~stage_b_keep)]
        resolved |= active

        if bool(np.all(resolved)):
            break

        if ksize == w_max:
            remaining = ~resolved
            out[remaining] = z_med[remaining]

    return np.clip(out, 0.0, 1.0).astype(np.float32)


def adaptive_median_filter(
    image: np.ndarray,
    initial_window: int = 3,
    max_window: int = 7,
) -> np.ndarray:
    """Apply Adaptive Median Filter to remove Salt & Pepper noise while preserving details."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        return _adaptive_median_2d(arr, initial_window, max_window)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return _adaptive_median_2d(arr[:, :, 0], initial_window, max_window)[:, :, np.newaxis]
    if arr.ndim == 3 and arr.shape[2] == 3:
        channels = [
            _adaptive_median_2d(arr[:, :, c], initial_window, max_window) for c in range(3)
        ]
        return np.stack(channels, axis=-1).astype(np.float32)
    raise ValueError(f"Unsupported image shape for adaptive_median_filter: {arr.shape}")
