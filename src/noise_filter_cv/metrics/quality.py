from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from skimage.metrics import structural_similarity


def _to_float01_pair(clean: np.ndarray, denoised: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(clean)
    b = np.asarray(denoised)
    if a.shape != b.shape:
        raise ValueError(f"Image shapes must match: {a.shape} vs {b.shape}")

    def _norm(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.uint8:
            return arr.astype(np.float32) / 255.0
        f = arr.astype(np.float32)
        if float(np.max(f)) > 1.0 + 1e-5:
            return np.clip(f / 255.0, 0.0, 1.0)
        return np.clip(f, 0.0, 1.0)

    return _norm(a), _norm(b)


def compute_psnr(clean: np.ndarray, denoised: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between clean reference and denoised image."""
    ref, est = _to_float01_pair(clean, denoised)
    mse = float(np.mean((ref - est) ** 2))
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(1.0 / mse))


def compute_ssim(clean: np.ndarray, denoised: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) in [0, 1]."""
    ref, est = _to_float01_pair(clean, denoised)
    if ref.ndim == 3 and ref.shape[2] == 1:
        ref = ref[:, :, 0]
        est = est[:, :, 0]

    min_dim = min(ref.shape[:2])
    win_size = min(7, min_dim)
    if win_size % 2 == 0:
        win_size = max(3, win_size - 1)
    if min_dim < 3:
        return 1.0 if np.allclose(ref, est) else 0.0

    channel_axis = -1 if ref.ndim == 3 else None
    score = structural_similarity(
        ref,
        est,
        data_range=1.0,
        win_size=win_size,
        channel_axis=channel_axis,
    )
    return float(score)


def measure_latency(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 1,
    repeats: int = 5,
    **kwargs: Any,
) -> dict[str, float]:
    """Measure execution latency (ms) of a callable with warmup runs."""
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    for _ in range(max(0, warmup)):
        fn(*args, **kwargs)

    timings_ms: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn(*args, **kwargs)
        timings_ms.append((time.perf_counter() - start) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(arr)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "std_ms": float(np.std(arr)),
    }
