from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from noise_filter_cv.classifier.detector import NoiseClassifier, NoiseType
from noise_filter_cv.filters.adaptive_median import adaptive_median_filter
from noise_filter_cv.filters.bilateral import bilateral_filter
from noise_filter_cv.filters.burst import align_and_merge_burst_with_info
from noise_filter_cv.filters.nlm import nlm_filter
from noise_filter_cv.filters.wiener import wiener_filter
from noise_filter_cv.postprocessing.sharpening import sharpen_image
from noise_filter_cv.preprocessing.clahe import apply_clahe

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class PipelineResult:
    """Output container from AdaptiveNoiseFilterPipeline.run()."""

    image: np.ndarray
    detected_noises: list[NoiseType]
    sigma_estimate: float
    applied_filters: list[str]
    latency_ms: float


def _normalize_input_image(image: np.ndarray) -> tuple[np.ndarray, np.dtype[Any], bool]:
    """Normalize input image to float32 [0, 1] and record original dtype and channel squeeze."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3):
        raise ValueError(f"Expected 1 or 3 channels, got shape {arr.shape}")

    orig_dtype = arr.dtype
    has_singleton_channel = arr.ndim == 3 and arr.shape[2] == 1
    if has_singleton_channel:
        arr = arr[:, :, 0]

    if orig_dtype == np.uint8:
        norm = arr.astype(np.float32) / 255.0
    elif np.issubdtype(orig_dtype, np.floating):
        norm = arr.astype(np.float32)
        if float(np.max(norm)) > 1.0 + 1e-5:
            norm = norm / 255.0
    else:
        norm = arr.astype(np.float32) / 255.0

    return np.clip(norm, 0.0, 1.0).astype(np.float32), orig_dtype, has_singleton_channel


def _restore_output_image(
    image_01: np.ndarray,
    orig_dtype: np.dtype[Any],
    has_singleton_channel: bool,
) -> np.ndarray:
    """Restore internal float32 [0, 1] image back to original dtype and shape."""
    clipped = np.clip(image_01, 0.0, 1.0)
    if has_singleton_channel and clipped.ndim == 2:
        clipped = clipped[:, :, np.newaxis]

    if orig_dtype == np.uint8:
        return np.clip(np.rint(clipped * 255.0), 0, 255).astype(np.uint8)
    if orig_dtype == np.float32:
        return clipped.astype(np.float32)
    return clipped.astype(orig_dtype)


class AdaptiveNoiseFilterPipeline:
    """End-to-end adaptive noise classification, routing, and post-processing pipeline."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = config or {}
        self.classifier = NoiseClassifier(self.config.get("classifier", {}))
        self.filters_cfg: dict[str, Any] = self.config.get("filters", {})
        self.post_cfg: dict[str, Any] = self.config.get("postprocessing", {})

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> AdaptiveNoiseFilterPipeline:
        path = Path(config_path)
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(data)

    def _select_gaussian_filter(self, sigma: float, mode: str) -> str:
        valid_modes = {"auto", "wiener", "bilateral", "nlm"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported gaussian_mode {mode!r}; expected one of {valid_modes}")
        if mode != "auto":
            return mode

        router_cfg = self.filters_cfg.get("gaussian_router", {})
        nlm_thresh = float(router_cfg.get("nlm_sigma_threshold", 12.0))
        if sigma >= nlm_thresh:
            return "nlm"
        if sigma >= max(4.0, nlm_thresh * 0.65):
            return "bilateral"
        return "wiener"

    def _apply_gaussian_filter(
        self,
        image_01: np.ndarray,
        filter_name: str,
        sigma: float,
    ) -> np.ndarray:
        if filter_name == "wiener":
            cfg = self.filters_cfg.get("wiener", {})
            return wiener_filter(
                image_01,
                kernel_size=int(cfg.get("kernel_size", 5)),
                noise_sigma=sigma,
            )
        if filter_name == "bilateral":
            cfg = self.filters_cfg.get("bilateral", {})
            return bilateral_filter(
                image_01,
                d=int(cfg.get("d", 9)),
                sigma_color=float(cfg.get("sigma_color", 75.0)),
                sigma_space=float(cfg.get("sigma_space", 75.0)),
            )
        if filter_name == "nlm":
            cfg = self.filters_cfg.get("nlm", {})
            base_h = float(cfg.get("h", 10.0))
            effective_h = max(base_h, float(sigma) * 0.9) if sigma > 0.0 else base_h
            return nlm_filter(
                image_01,
                h=effective_h,
                template_window_size=int(cfg.get("template_window_size", 7)),
                search_window_size=int(cfg.get("search_window_size", 21)),
            )
        raise ValueError(f"Unknown Gaussian filter: {filter_name}")

    def run(
        self,
        input_data: np.ndarray | list[np.ndarray],
        gaussian_mode: str | None = None,
        enable_clahe: bool | None = None,
    ) -> PipelineResult:
        start_time = time.perf_counter()
        applied_filters: list[str] = []
        detected_noises: list[NoiseType] = []

        if isinstance(input_data, list):
            if not input_data:
                raise ValueError("input_data list cannot be empty.")
            ref_shape = np.asarray(input_data[0]).shape
            for idx, frame in enumerate(input_data):
                if np.asarray(frame).shape != ref_shape:
                    raise ValueError(
                        f"Inconsistent frame shape in burst at index {idx}: "
                        f"{np.asarray(frame).shape} vs {ref_shape}"
                    )

            norm_frames = [_normalize_input_image(f) for f in input_data]
            _, orig_dtype, has_singleton = norm_frames[0]

            if len(norm_frames) >= self.classifier.min_frames:
                detected_noises.append(NoiseType.BURST)
                burst_cfg = self.filters_cfg.get("burst_alignment", {})
                working, burst_method = align_and_merge_burst_with_info(
                    [nf[0] for nf in norm_frames],
                    max_features=int(burst_cfg.get("max_features", 1000)),
                    good_match_ratio=float(burst_cfg.get("good_match_ratio", 0.15)),
                    min_inliers=int(burst_cfg.get("min_inliers", 10)),
                    fallback_method=str(burst_cfg.get("fallback_method", "phase_correlation")),
                )
                applied_filters.append(burst_method)
            else:
                working = norm_frames[0][0]
                applied_filters.append("burst_fallback_single_frame")
        else:
            working, orig_dtype, has_singleton = _normalize_input_image(input_data)

        report = self.classifier.detect(working)
        for label in report.labels:
            if label not in detected_noises and not (
                label == NoiseType.CLEAN and NoiseType.BURST in detected_noises
            ):
                detected_noises.append(label)

        sigma = report.sigma_estimate
        has_sp = NoiseType.SALT_PEPPER in report.labels

        # Sequential Mixed-Noise Removal: Salt & Pepper first, then re-estimate sigma
        if has_sp:
            amf_cfg = self.filters_cfg.get("adaptive_median", {})
            working = adaptive_median_filter(
                working,
                initial_window=int(amf_cfg.get("initial_window", 3)),
                max_window=int(amf_cfg.get("max_window", 7)),
            )
            applied_filters.append("adaptive_median")
            sigma = self.classifier.estimate_gaussian_sigma_image(working)

        router_cfg = self.filters_cfg.get("gaussian_router", {})
        effective_mode = gaussian_mode or str(router_cfg.get("mode", "auto"))

        # Run Gaussian denoising if sigma >= min_sigma or manual filter override is requested
        should_denoise_gaussian = (
            sigma >= self.classifier.min_sigma or effective_mode != "auto"
        )
        if should_denoise_gaussian:
            chosen = self._select_gaussian_filter(sigma, effective_mode)
            working = self._apply_gaussian_filter(working, chosen, sigma)
            applied_filters.append(chosen)

        # Optional CLAHE post-denoising
        clahe_cfg = self.post_cfg.get("clahe", {})
        clahe_active = (
            enable_clahe if enable_clahe is not None else bool(clahe_cfg.get("enabled", False))
        )
        if clahe_active:
            u8 = np.clip(np.rint(working * 255.0), 0, 255).astype(np.uint8)
            tile_grid = tuple(int(x) for x in clahe_cfg.get("tile_grid_size", [8, 8]))
            enhanced_u8 = apply_clahe(
                u8,
                clip_limit=float(clahe_cfg.get("clip_limit", 2.0)),
                tile_grid_size=(tile_grid[0], tile_grid[1]),
            )
            working = (enhanced_u8.astype(np.float32) / 255.0).clip(0.0, 1.0)
            applied_filters.append("clahe")

        # Optional sharpening after denoising (skip on untouched CLEAN images)
        sharp_cfg = self.post_cfg.get("sharpening", {})
        denoised_or_enhanced = any(
            f not in ("burst_fallback_single_frame",) for f in applied_filters
        )
        if bool(sharp_cfg.get("enabled", False)) and denoised_or_enhanced:
            method = str(sharp_cfg.get("method", "unsharp_mask"))
            working = sharpen_image(
                working,
                method=method,
                amount=float(sharp_cfg.get("amount", 1.2)),
                radius=float(sharp_cfg.get("radius", 1.0)),
                threshold=int(sharp_cfg.get("threshold", 2)),
            )
            applied_filters.append(f"sharpen_{method}")

        out_image = _restore_output_image(working, orig_dtype, has_singleton)
        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return PipelineResult(
            image=out_image,
            detected_noises=detected_noises,
            sigma_estimate=float(sigma),
            applied_filters=applied_filters,
            latency_ms=float(latency_ms),
        )


def _load_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m noise_filter_cv.pipeline",
        description="Adaptive Noise Classification and Filtering Pipeline CLI",
    )
    parser.add_argument("--input", required=True, help="Input image file or directory")
    parser.add_argument("--output", required=True, help="Output image file or directory")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML configuration (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--gaussian-mode",
        choices=["auto", "wiener", "bilateral", "nlm"],
        default=None,
        help="Override Gaussian filter routing mode",
    )
    parser.add_argument(
        "--clahe",
        action="store_true",
        default=None,
        help="Enable CLAHE post-processing after denoising",
    )
    parser.add_argument(
        "--burst",
        action="store_true",
        help="Treat all images in --input directory as a single burst sequence",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_cli_parser()
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    pipeline = (
        AdaptiveNoiseFilterPipeline.from_yaml(config_path)
        if config_path.exists()
        else AdaptiveNoiseFilterPipeline()
    )

    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.exists():
        print(f"Error: input path does not exist: {in_path}", file=sys.stderr)
        return 1

    if in_path.is_file():
        img = _load_image(in_path)
        res = pipeline.run(img, gaussian_mode=args.gaussian_mode, enable_clahe=args.clahe)
        target = out_path / in_path.name if out_path.is_dir() or str(args.output).endswith("/") else out_path
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), res.image)
        print(
            f"Processed {in_path.name} -> {target} | noises={[n.value for n in res.detected_noises]} "
            f"| filters={res.applied_filters} | sigma={res.sigma_estimate:.2f} | {res.latency_ms:.1f}ms"
        )
        return 0

    image_files = sorted(
        p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if not image_files:
        print(f"Error: no supported images found in {in_path}", file=sys.stderr)
        return 1

    if args.burst:
        frames = [_load_image(p) for p in image_files]
        res = pipeline.run(frames, gaussian_mode=args.gaussian_mode, enable_clahe=args.clahe)
        target = out_path / "burst_merged.png" if out_path.suffix == "" else out_path
        target.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(target), res.image)
        print(
            f"Processed burst ({len(frames)} frames) -> {target} | "
            f"filters={res.applied_filters} | sigma={res.sigma_estimate:.2f} | {res.latency_ms:.1f}ms"
        )
        return 0

    out_path.mkdir(parents=True, exist_ok=True)
    for img_file in image_files:
        img = _load_image(img_file)
        res = pipeline.run(img, gaussian_mode=args.gaussian_mode, enable_clahe=args.clahe)
        target = out_path / img_file.name
        cv2.imwrite(str(target), res.image)
        print(
            f"Processed {img_file.name} -> {target} | noises={[n.value for n in res.detected_noises]} "
            f"| filters={res.applied_filters} | {res.latency_ms:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
