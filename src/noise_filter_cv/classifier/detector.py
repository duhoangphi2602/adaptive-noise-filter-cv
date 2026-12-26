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
    # v0.2.0 M1 extensions (defaults preserve v0.1.0 backward compatibility)
    sp_mask: np.ndarray | None = None
    mean_brightness: float = 0.0
    contrast_std: float = 0.0
    dynamic_range: float = 0.0
    low_light_ratio: float = 0.0
    saturated_border_ratio: float = 0.0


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


def _flat_patch_sigma_with_ratio(
    gray_255: np.ndarray,
    patch_size: int,
    sat_low: float = 2.0,
    sat_high: float = 253.0,
    max_saturated_ratio: float = 0.85,
) -> tuple[float | None, float]:
    """Estimate noise std from flat non-saturated patches and report discarded border ratio."""
    h, w = gray_255.shape
    ps = min(patch_size, h, w)
    if ps < 4:
        return None, 0.0

    total_patches = 0
    discarded_patches = 0
    stds: list[float] = []
    for y in range(0, h - ps + 1, ps):
        for x in range(0, w - ps + 1, ps):
            patch = gray_255[y : y + ps, x : x + ps]
            total_patches += 1
            sat_ratio = float(np.mean((patch <= sat_low) | (patch >= sat_high)))
            if sat_ratio >= max_saturated_ratio:
                discarded_patches += 1
                continue
            stds.append(float(np.std(patch)))

    saturated_border_ratio = float(discarded_patches) / float(max(1, total_patches))
    if not stds:
        return None, saturated_border_ratio
    # Use the 10th percentile (flattest valid patches) to avoid texture/edges inflating sigma
    return float(np.percentile(stds, 10)), saturated_border_ratio


def _flat_patch_sigma(
    gray_255: np.ndarray,
    patch_size: int,
    sat_low: float = 2.0,
    sat_high: float = 253.0,
    max_saturated_ratio: float = 0.85,
) -> float | None:
    """Estimate noise std from the flattest non-saturated patches using local variance."""
    sigma, _ = _flat_patch_sigma_with_ratio(
        gray_255,
        patch_size=patch_size,
        sat_low=sat_low,
        sat_high=sat_high,
        max_saturated_ratio=max_saturated_ratio,
    )
    return sigma


def _connected_component_areas(mask: np.ndarray) -> np.ndarray:
    """Return an array matching mask.shape containing 8-connected component area per pixel."""
    if not np.any(mask):
        return np.zeros(mask.shape, dtype=np.int32)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    areas = stats[:, cv2.CC_STAT_AREA].astype(np.int32)
    areas[0] = 0
    return areas[labels]


def _count_8_neighbors(binary_mask: np.ndarray) -> np.ndarray:
    """Count True values in the 8-neighborhood (excluding center) for each pixel."""
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.float32)
    return cv2.filter2D(
        binary_mask.astype(np.float32),
        ddepth=cv2.CV_32F,
        kernel=kernel,
        borderType=cv2.BORDER_CONSTANT,
    )


class NoiseClassifier:
    """Multi-label noise detector for Salt & Pepper and Gaussian noise (document-safe)."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        sp_cfg = cfg.get("salt_pepper", {})
        g_cfg = cfg.get("gaussian", {})
        burst_cfg = cfg.get("burst", {})

        self.extreme_low: float = float(sp_cfg.get("extreme_low", 5))
        self.extreme_high: float = float(sp_cfg.get("extreme_high", 250))
        self.median_diff_threshold: float = float(sp_cfg.get("median_diff_threshold", 40))
        self.min_noise_ratio: float = float(sp_cfg.get("min_noise_ratio", 0.005))

        # v0.2.0 M1 document-safe stroke guard
        self.stroke_guard_enabled: bool = bool(sp_cfg.get("stroke_guard_enabled", True))
        self.stroke_tol: float = float(sp_cfg.get("stroke_tol", 20.0))
        self.max_same_neighbors: int = int(sp_cfg.get("max_same_neighbors", 2))
        self.max_sp_area: int = int(sp_cfg.get("max_sp_area", 3))
        self.opposite_density_bypass: float = float(sp_cfg.get("opposite_density_bypass", 0.02))
        self.same_density_bypass: float = float(sp_cfg.get("same_density_bypass", 0.015))

        self.min_sigma: float = float(g_cfg.get("min_sigma", 4.0))
        self.patch_size: int = int(g_cfg.get("patch_size", 16))
        self.sat_low: float = float(g_cfg.get("sat_low", 2.0))
        self.sat_high: float = float(g_cfg.get("sat_high", 253.0))
        self.max_saturated_ratio: float = float(g_cfg.get("max_saturated_ratio", 0.85))

        self.min_frames: int = int(burst_cfg.get("min_frames", 3))

    def detect_salt_pepper_mask(self, gray_255: np.ndarray) -> tuple[bool, float, np.ndarray]:
        """Detect isolated impulse (Salt & Pepper) pixels and return (has_sp, ratio, sp_mask)."""
        if gray_255.size == 0:
            return False, 0.0, np.zeros(gray_255.shape, dtype=bool)

        # Guard against constant images (all 0 or all 255)
        if float(np.ptp(gray_255)) < 1e-6:
            return False, 0.0, np.zeros(gray_255.shape, dtype=bool)

        u8 = np.clip(np.rint(gray_255), 0, 255).astype(np.uint8)
        local_med = cv2.medianBlur(u8, 3).astype(np.float32)

        extreme_low_mask = gray_255 <= self.extreme_low
        extreme_high_mask = gray_255 >= self.extreme_high
        diff_mask = np.abs(gray_255 - local_med) >= self.median_diff_threshold

        c_pepper = extreme_low_mask & diff_mask
        c_salt = extreme_high_mask & diff_mask

        if self.stroke_guard_enabled and (np.any(c_pepper) or np.any(c_salt)):
            dark_mask = gray_255 <= (self.extreme_low + self.stroke_tol)
            bright_mask = gray_255 >= (self.extreme_high - self.stroke_tol)
            same_dark_8 = _count_8_neighbors(dark_mask)
            same_bright_8 = _count_8_neighbors(bright_mask)

            # Connected component area on the full same-polarity extreme mask prevents
            # stroke tips detached by the 3x3 median from looking like 1px impulses.
            area_pepper = _connected_component_areas(dark_mask)
            area_salt = _connected_component_areas(bright_mask)

            iso_pepper = (
                c_pepper & (same_dark_8 < self.max_same_neighbors) & (area_pepper <= self.max_sp_area)
            )
            iso_salt = (
                c_salt & (same_bright_8 < self.max_same_neighbors) & (area_salt <= self.max_sp_area)
            )

            # High-density bypass uses isolated opposite-polarity candidates so white paper
            # background and white stroke-intersection corners do not disable stroke_guard.
            r_opp_pepper = cv2.boxFilter(
                iso_salt.astype(np.float32),
                ddepth=cv2.CV_32F,
                ksize=(7, 7),
                normalize=True,
                borderType=cv2.BORDER_REFLECT_101,
            )
            r_opp_salt = cv2.boxFilter(
                iso_pepper.astype(np.float32),
                ddepth=cv2.CV_32F,
                ksize=(7, 7),
                normalize=True,
                borderType=cv2.BORDER_REFLECT_101,
            )

            # Same-polarity strictly isolated impulse density (15x15) ensures heavy S&P on
            # bright/white paper (where salt pixels blend into white background) still bypasses
            # stroke_guard for pepper clusters.
            strict_iso_pepper = c_pepper & (same_dark_8 == 0)
            strict_iso_salt = c_salt & (same_bright_8 == 0)
            r_same_pepper = cv2.boxFilter(
                strict_iso_pepper.astype(np.float32),
                ddepth=cv2.CV_32F,
                ksize=(15, 15),
                normalize=True,
                borderType=cv2.BORDER_REFLECT_101,
            )
            r_same_salt = cv2.boxFilter(
                strict_iso_salt.astype(np.float32),
                ddepth=cv2.CV_32F,
                ksize=(15, 15),
                normalize=True,
                borderType=cv2.BORDER_REFLECT_101,
            )

            keep_pepper = iso_pepper | (
                c_pepper
                & (
                    (r_opp_pepper >= self.opposite_density_bypass)
                    | (r_same_pepper >= self.same_density_bypass)
                )
            )
            keep_salt = iso_salt | (
                c_salt
                & (
                    (r_opp_salt >= self.opposite_density_bypass)
                    | (r_same_salt >= self.same_density_bypass)
                )
            )
            sp_mask = keep_pepper | keep_salt
        else:
            sp_mask = c_pepper | c_salt

        ratio = float(np.mean(sp_mask))
        return ratio >= self.min_noise_ratio, ratio, sp_mask.astype(bool)

    def detect_salt_pepper(self, gray_255: np.ndarray) -> tuple[bool, float]:
        """Detect impulse (Salt & Pepper) noise ratio using extreme values and 3x3 median."""
        has_sp, ratio, _ = self.detect_salt_pepper_mask(gray_255)
        return has_sp, ratio

    def estimate_gaussian_sigma(self, gray_255: np.ndarray) -> float:
        """Estimate Gaussian noise standard deviation (0-255 scale) via Wavelet MAD."""
        if gray_255.size == 0 or float(np.ptp(gray_255)) < 1e-6:
            return 0.0

        wavelet_sigma = _haar_hh1_mad(gray_255)
        patch_sigma, _ = _flat_patch_sigma_with_ratio(
            gray_255,
            self.patch_size,
            sat_low=self.sat_low,
            sat_high=self.sat_high,
            max_saturated_ratio=self.max_saturated_ratio,
        )
        if patch_sigma is not None and patch_sigma > 0.0:
            # Wavelet MAD is robust against gentle gradients; flat patch std guards against
            # overestimation on images dominated by fine high-frequency textures.
            return (
                float(min(wavelet_sigma, patch_sigma * 1.35))
                if wavelet_sigma > patch_sigma * 1.5
                else wavelet_sigma
            )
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

    def compute_luminance_stats(self, gray_255: np.ndarray) -> dict[str, float]:
        """Compute brightness and contrast summary statistics on [0, 255] grayscale image."""
        if gray_255.size == 0:
            return {
                "mean_brightness": 0.0,
                "contrast_std": 0.0,
                "dynamic_range": 0.0,
                "p99_p1_range": 0.0,
                "low_light_ratio": 0.0,
            }
        p1, p5, p95, p99 = np.percentile(gray_255, [1, 5, 95, 99])
        return {
            "mean_brightness": float(np.mean(gray_255)),
            "contrast_std": float(np.std(gray_255)),
            "dynamic_range": float(p95 - p5),
            "p99_p1_range": float(p99 - p1),
            "low_light_ratio": float(np.mean(gray_255 < 60.0)),
        }

    def detect(self, image: np.ndarray, *, return_mask: bool = False) -> NoiseReport:
        """Analyze a single image and return multi-label NoiseReport."""
        gray_255 = _to_gray_255(image)
        has_sp, sp_ratio, sp_mask = self.detect_salt_pepper_mask(gray_255)
        sigma = self.estimate_gaussian_sigma_image(image)
        has_gaussian = sigma >= self.min_sigma

        stats = self.compute_luminance_stats(gray_255)
        _, sat_border_ratio = _flat_patch_sigma_with_ratio(
            gray_255,
            self.patch_size,
            sat_low=self.sat_low,
            sat_high=self.sat_high,
            max_saturated_ratio=self.max_saturated_ratio,
        )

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
            sp_mask=sp_mask if return_mask else None,
            mean_brightness=stats["mean_brightness"],
            contrast_std=stats["contrast_std"],
            dynamic_range=stats["dynamic_range"],
            low_light_ratio=stats["low_light_ratio"],
            saturated_border_ratio=sat_border_ratio,
        )
