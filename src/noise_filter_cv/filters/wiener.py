from __future__ import annotations

import cv2
import numpy as np


def _wiener_2d(
    channel: np.ndarray,
    kernel_size: int,
    noise_sigma: float | None = None,
) -> np.ndarray:
    """Local adaptive Wiener filter on a 2D float32 [0, 1] channel."""
    h, w = channel.shape
    k = min(max(1, int(kernel_size)), h, w)
    if k % 2 == 0 and k > 1:
        k -= 1
    if k < 3:
        return channel.copy()

    local_mean = cv2.boxFilter(channel, ddepth=cv2.CV_32F, ksize=(k, k), borderType=cv2.BORDER_REFLECT)
    local_sq_mean = cv2.boxFilter(
        channel * channel, ddepth=cv2.CV_32F, ksize=(k, k), borderType=cv2.BORDER_REFLECT
    )
    local_var = np.maximum(local_sq_mean - local_mean * local_mean, 0.0)

    if noise_sigma is not None and noise_sigma > 0.0:
        sigma_01 = float(noise_sigma) / 255.0 if noise_sigma > 1.0 else float(noise_sigma)
        noise_var = sigma_01 * sigma_01
    else:
        noise_var = float(np.mean(local_var))

    if noise_var <= 1e-10:
        return channel.copy()

    eps = 1e-8
    gain = np.maximum(local_var - noise_var, 0.0) / np.maximum(local_var, eps)
    out = local_mean + gain * (channel - local_mean)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def wiener_filter(
    image: np.ndarray,
    kernel_size: int = 5,
    noise_sigma: float | None = None,
) -> np.ndarray:
    """Apply local Wiener filter to 2D grayscale or 3D BGR float32 [0, 1] image."""
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 2:
        return _wiener_2d(arr, kernel_size, noise_sigma)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return _wiener_2d(arr[:, :, 0], kernel_size, noise_sigma)[:, :, np.newaxis]
    if arr.ndim == 3 and arr.shape[2] == 3:
        channels = [_wiener_2d(arr[:, :, c], kernel_size, noise_sigma) for c in range(3)]
        return np.stack(channels, axis=-1).astype(np.float32)
    raise ValueError(f"Unsupported image shape for wiener_filter: {arr.shape}")
