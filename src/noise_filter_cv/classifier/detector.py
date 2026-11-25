from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import cv2
import numpy as np


class NoiseType(str, Enum):
    """Supported noise classification labels."""

    CLEAN = "clean"
    SALT_PEPPER = "salt_pepper"
    GAUSSIAN = "gaussian"
    MIXED = "mixed"
    BURST = "burst"


@dataclass(frozen=True)
class NoiseReport:
    """Detailed noise analysis report for a single image."""

    labels: list[NoiseType]
    sigma_estimate: float
    salt_pepper_ratio: float
    is_clean: bool


def _to_gray_255(image: np.ndarray) -> np.ndarray:
    """Convert 2D/3D image (uint8 or float32 [0, 1]) to float32 grayscale on [0, 255]."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim == 3:
        if arr.dtype == np.uint8:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        else:
            f32 = arr.astype(np.float32)
            gray = cv2.cvtColor(f32, cv2.COLOR_BGR2GRAY)
            if float(np.max(gray)) <= 1.0 + 1e-5 and arr.dtype != np.uint8:
                gray = gray * 255.0
    elif arr.ndim == 2:
        gray = arr.astype(np.float32)
        if arr.dtype != np.uint8 and float(np.max(gray)) <= 1.0 + 1e-5:
            gray = gray * 255.0
    else:
        raise ValueError(f"Unsupported image shape for noise detection: {arr.shape}")
    return np.clip(gray, 0.0, 255.0)


def _haar_hh1_mad(gray_255: np.ndarray) -> float:
    """Estimate Gaussian sigma using 2D Haar wavelet HH1 subband MAD."""
    h, w = gray_255.shape
    h_even = h - (h % 2)
    w_even = w - (w % 2)
    if h_even < 2 or w_even < 2:
        return 0.0

    img = gray_255[:h_even, :w_even]
    # 2D Haar detail HH1: (I[0::2, 0::2] - I[0::2, 1::2] - I[1::2, 0::2] + I[1::2, 1::2]) / 2.0
    hh1 = 0.5 * (img[0::2, 0::2] - img[0::2, 1::2] - img[1::2, 0::2] + img[1::2, 1::2])
    mad = float(np.median(np.abs(hh1)))
    if mad == 0.0:
        return 0.0
    return mad / 0.6745


def _flat_patch_sigma(gray_255: np.ndarray, patch_size: int) -> float | None:
    """Estimate noise std from the flattest patches using local variance."""
    h, w = gray_255.shape
    ps = min(patch_size, h, w)
    if ps < 4:
        return None

    # Compute local standard deviations over non-overlapping patches
    stds: list[float] = []
    for y in range(0, h - ps + 1, ps):
        for x in range(0, w - ps + 1, ps):
            patch = gray_255[y : y + ps, x : x + ps]
            stds.append(float(np.std(patch)))

    if not stds:
        return None
    # Use the 10th percentile (flattest patches) to avoid texture/edges inflating sigma
    return float(np.percentile(stds, 10))


class NoiseClassifier:
    """Multi-label noise detector for Salt & Pepper and Gaussian noise."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        sp_cfg = cfg.get("salt_pepper", {})
        g_cfg = cfg.get("gaussian", {})
        burst_cfg = cfg.get("burst", {})

        self.extreme_low: float = float(sp_cfg.get("extreme_low", 5))
        self.extreme_high: float = float(sp_cfg.get("extreme_high", 250))
        self.median_diff_threshold: float = float(sp_cfg.get("median_diff_threshold", 40))
        self.min_noise_ratio: float = float(sp_cfg.get("min_noise_ratio", 0.005))

        self.min_sigma: float = float(g_cfg.get("min_sigma", 4.0))
        self.patch_size: int = int(g_cfg.get("patch_size", 16))

        self.min_frames: int = int(burst_cfg.get("min_frames", 3))

    def detect_salt_pepper(self, gray_255: np.ndarray) -> tuple[bool, float]:
        """Detect impulse (Salt & Pepper) noise ratio using extreme values and 3x3 median."""
        if gray_255.size == 0:
            return False, 0.0

        # Guard against constant images (all 0 or all 255)
        if float(np.ptp(gray_255)) < 1e-6:
            return False, 0.0

        u8 = np.clip(np.rint(gray_255), 0, 255).astype(np.uint8)
        local_med = cv2.medianBlur(u8, 3).astype(np.float32)

        extreme_mask = (gray_255 <= self.extreme_low) | (gray_255 >= self.extreme_high)
        diff_mask = np.abs(gray_255 - local_med) >= self.median_diff_threshold
        sp_mask = extreme_mask & diff_mask

        ratio = float(np.mean(sp_mask))
        return ratio >= self.min_noise_ratio, ratio

    def estimate_gaussian_sigma(self, gray_255: np.ndarray) -> float:
        """Estimate Gaussian noise standard deviation (0-255 scale) via Wavelet MAD."""
        if gray_255.size == 0 or float(np.ptp(gray_255)) < 1e-6:
            return 0.0

        wavelet_sigma = _haar_hh1_mad(gray_255)
        patch_sigma = _flat_patch_sigma(gray_255, self.patch_size)
        if patch_sigma is not None and patch_sigma > 0.0:
            # Wavelet MAD is robust against gentle gradients; flat patch std guards against
            # overestimation on images dominated by fine high-frequency textures.
            return float(min(wavelet_sigma, patch_sigma * 1.35)) if wavelet_sigma > patch_sigma * 1.5 else wavelet_sigma
        return wavelet_sigma

    def estimate_gaussian_sigma_image(self, image: np.ndarray) -> float:
        """Estimate Gaussian noise sigma (0-255 scale) accurately for 2D or 3D BGR images."""
        arr = np.asarray(image)
        if arr.ndim == 3 and arr.shape[2] == 3:
            f32 = arr.astype(np.float32)
            if arr.dtype != np.uint8 and float(np.max(f32)) <= 1.0 + 1e-5:
                f32 = f32 * 255.0
            f32 = np.clip(f32, 0.0, 255.0)
            sigmas = [self.estimate_gaussian_sigma(f32[:, :, c]) for c in range(3)]
            return float(np.median(sigmas))
        return self.estimate_gaussian_sigma(_to_gray_255(arr))

    def detect(self, image: np.ndarray) -> NoiseReport:
        """Analyze a single image and return multi-label NoiseReport."""
        gray_255 = _to_gray_255(image)
        has_sp, sp_ratio = self.detect_salt_pepper(gray_255)
        sigma = self.estimate_gaussian_sigma_image(image)
        has_gaussian = sigma >= self.min_sigma

        labels: list[NoiseType] = []
        if has_sp and has_gaussian:
            labels.extend([NoiseType.SALT_PEPPER, NoiseType.GAUSSIAN, NoiseType.MIXED])
        elif has_sp:
            labels.append(NoiseType.SALT_PEPPER)
        elif has_gaussian:
            labels.append(NoiseType.GAUSSIAN)
        else:
            labels.append(NoiseType.CLEAN)

        return NoiseReport(
            labels=labels,
            sigma_estimate=sigma,
            salt_pepper_ratio=sp_ratio,
            is_clean=(labels == [NoiseType.CLEAN]),
        )
