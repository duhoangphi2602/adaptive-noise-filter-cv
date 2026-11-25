import cv2
import numpy as np
import pytest

from noise_filter_cv.filters import (
    adaptive_median_filter,
    align_and_merge_burst_with_info,
    bilateral_filter,
    nlm_filter,
    wiener_filter,
)
from noise_filter_cv.metrics import compute_psnr
from noise_filter_cv.postprocessing import sharpen_image
from noise_filter_cv.preprocessing import apply_clahe


def _make_textured_image(h: int = 96, w: int = 96) -> np.ndarray:
    img = np.full((h, w, 3), 0.3, dtype=np.float32)
    cv2.rectangle(img, (16, 16), (48, 48), (0.85, 0.2, 0.2), -1)
    cv2.circle(img, (68, 68), 16, (0.2, 0.8, 0.9), -1)
    cv2.line(img, (10, 80), (85, 15), (0.9, 0.9, 0.1), 2)
    return img


def test_adaptive_median_removes_salt_pepper() -> None:
    rng = np.random.default_rng(7)
    clean = _make_textured_image()
    noisy = clean.copy()
    mask = rng.random(clean.shape[:2])
    noisy[mask < 0.05] = 0.0
    noisy[mask > 0.95] = 1.0

    filtered = adaptive_median_filter(noisy, initial_window=3, max_window=7)
    assert filtered.dtype == np.float32
    assert filtered.shape == clean.shape
    assert compute_psnr(clean, filtered) > compute_psnr(clean, noisy) + 5.0


@pytest.mark.parametrize(
    "fn,kwargs",
    [
        (wiener_filter, {"kernel_size": 5, "noise_sigma": 15.0}),
        (bilateral_filter, {"d": 7, "sigma_color": 50.0, "sigma_space": 50.0}),
        (nlm_filter, {"h": 10.0, "template_window_size": 7, "search_window_size": 21}),
    ],
)
def test_gaussian_filters_improve_psnr(fn, kwargs) -> None:
    rng = np.random.default_rng(9)
    clean = _make_textured_image()
    noisy = np.clip(clean + rng.normal(0.0, 15.0 / 255.0, clean.shape), 0.0, 1.0).astype(np.float32)

    out = fn(noisy, **kwargs)
    assert out.dtype == np.float32
    assert out.shape == clean.shape
    assert compute_psnr(clean, out) > compute_psnr(clean, noisy)


def test_small_image_nlm_does_not_crash() -> None:
    tiny = np.full((12, 12), 0.5, dtype=np.float32)
    out = nlm_filter(tiny, h=10.0, template_window_size=7, search_window_size=21)
    assert out.shape == tiny.shape
    assert out.dtype == np.float32


def test_burst_alignment_and_fallback() -> None:
    rng = np.random.default_rng(11)
    clean = _make_textured_image(128, 128)
    frames = []
    for i in range(4):
        shift = np.float32([[1.0, 0.0, float(i - 1)], [0.0, 1.0, float(1 - i)]])
        shifted = cv2.warpAffine(clean, shift, (128, 128), borderMode=cv2.BORDER_REFLECT)
        noisy = np.clip(shifted + rng.normal(0.0, 20.0 / 255.0, shifted.shape), 0.0, 1.0).astype(
            np.float32
        )
        frames.append(noisy)

    merged, method = align_and_merge_burst_with_info(
        frames,
        min_inliers=10,
        fallback_method="phase_correlation",
    )
    assert merged.shape == clean.shape
    assert merged.dtype == np.float32
    assert method.startswith("burst_")

    # Smooth low-feature frames must trigger fallback cleanly
    smooth = np.linspace(0.2, 0.8, 64 * 64, dtype=np.float32).reshape(64, 64)
    smooth_frames = [
        np.clip(smooth + rng.normal(0.0, 0.05, smooth.shape), 0.0, 1.0).astype(np.float32)
        for _ in range(3)
    ]
    merged_fb, method_fb = align_and_merge_burst_with_info(
        smooth_frames,
        min_inliers=20,
        fallback_method="template_matching",
    )
    assert merged_fb.shape == smooth.shape
    assert "template_matching" in method_fb


def test_postprocessing_sharpen_and_clahe() -> None:
    img_f32 = _make_textured_image(64, 64)
    sharp_um = sharpen_image(img_f32, method="unsharp_mask", amount=1.0, radius=1.0, threshold=2)
    sharp_lap = sharpen_image(img_f32, method="laplacian", amount=1.0, threshold=2)
    assert sharp_um.shape == img_f32.shape and sharp_um.dtype == np.float32
    assert sharp_lap.shape == img_f32.shape and sharp_lap.dtype == np.float32

    u8 = (img_f32 * 255).astype(np.uint8)
    clahe_out = apply_clahe(u8)
    assert clahe_out.shape == u8.shape and clahe_out.dtype == np.uint8
