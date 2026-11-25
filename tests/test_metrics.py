import time

import numpy as np

from noise_filter_cv.metrics import compute_psnr, compute_ssim, measure_latency


def test_psnr_and_ssim_identical_and_noisy() -> None:
    rng = np.random.default_rng(5)
    clean = rng.integers(20, 230, size=(64, 64, 3), dtype=np.uint8)
    assert compute_psnr(clean, clean) == float("inf")
    assert compute_ssim(clean, clean) == 1.0

    noisy = np.clip(clean.astype(np.int16) + rng.integers(-15, 16, clean.shape), 0, 255).astype(
        np.uint8
    )
    psnr = compute_psnr(clean, noisy)
    ssim = compute_ssim(clean, noisy)
    assert 20.0 < psnr < 45.0
    assert 0.5 < ssim < 1.0


def test_measure_latency_returns_stats() -> None:
    stats = measure_latency(lambda: time.sleep(0.002), warmup=1, repeats=3)
    assert set(stats.keys()) == {"mean_ms", "min_ms", "max_ms", "std_ms"}
    assert stats["mean_ms"] >= 1.0
    assert stats["min_ms"] <= stats["mean_ms"] <= stats["max_ms"]
