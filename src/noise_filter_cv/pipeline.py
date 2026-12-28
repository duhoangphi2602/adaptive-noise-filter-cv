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

from noise_filter_cv.classifier.detector import NoiseClassifier, NoiseType, _to_gray_255
from noise_filter_cv.filters.adaptive_median import adaptive_median_filter
from noise_filter_cv.filters.bilateral import bilateral_filter
from noise_filter_cv.filters.burst import align_and_merge_burst_with_info
from noise_filter_cv.filters.dl_denoiser import dl_denoise_filter, is_onnx_denoiser_available
from noise_filter_cv.filters.nlm import nlm_filter
from noise_filter_cv.filters.wiener import wiener_filter
from noise_filter_cv.postprocessing.sharpening import sharpen_image
from noise_filter_cv.preprocessing.clahe import apply_clahe
from noise_filter_cv.preprocessing.geometry import correct_perspective, deskew_document
from noise_filter_cv.preprocessing.illumination import normalize_illumination

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
_VALID_STEP_OVERRIDES = {
    "burst",
    "perspective",
    "adaptive_median",
    "deskew",
    "gaussian",
    "illumination",
    "clahe",
    "sharpening",
}
_VALID_CLAHE_MODES = {"off", "on", "auto"}


@dataclass
class PipelineResult:
    """Output container from AdaptiveNoiseFilterPipeline.run()."""

    image: np.ndarray
    detected_noises: list[NoiseType]
    sigma_estimate: float
    applied_filters: list[str]
    latency_ms: float
    # v0.2.0 M3 extensions (defaults preserve v0.1.0 backward compatibility)
    sp_mask: np.ndarray | None = None
    intermediates: dict[str, np.ndarray] | None = None
    telemetry: dict[str, Any] | None = None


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
        self.pre_cfg: dict[str, Any] = self.config.get("preprocessing", {})
        self.filters_cfg: dict[str, Any] = self.config.get("filters", {})
        self.post_cfg: dict[str, Any] = self.config.get("postprocessing", {})

    @classmethod
    def from_yaml(cls, config_path: str | Path) -> AdaptiveNoiseFilterPipeline:
        path = Path(config_path)
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(data)

    def _select_gaussian_filter(self, sigma: float, mode: str) -> str:
        valid_modes = {"auto", "hybrid_auto", "wiener", "bilateral", "nlm", "hybrid_onnx"}
        if mode not in valid_modes:
            raise ValueError(f"Unsupported gaussian_mode {mode!r}; expected one of {valid_modes}")
        if mode in {"wiener", "bilateral", "nlm", "hybrid_onnx"}:
            return mode

        router_cfg = self.filters_cfg.get("gaussian_router", {})
        hybrid_active = mode == "hybrid_auto" or bool(router_cfg.get("hybrid_enabled", False))
        if hybrid_active:
            hybrid_thresh = float(router_cfg.get("hybrid_sigma_threshold", 20.0))
            dl_cfg = self.filters_cfg.get("dl_denoiser", {})
            model_path = dl_cfg.get("model_path")
            if sigma >= hybrid_thresh and is_onnx_denoiser_available(model_path):
                return "hybrid_onnx"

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
        if filter_name == "hybrid_onnx":
            cfg = self.filters_cfg.get("dl_denoiser", {})
            return dl_denoise_filter(image_01, model_path=cfg.get("model_path"))
        raise ValueError(f"Unknown Gaussian filter: {filter_name}")

    def _resolve_clahe_decision(
        self,
        working_01: np.ndarray,
        clahe_cfg: dict[str, Any],
        enable_clahe: bool | None,
        override: bool | None,
    ) -> tuple[bool, str, str | None]:
        """Resolve whether CLAHE runs, returning (active, mode, reason)."""
        mode = str(clahe_cfg.get("mode", "off"))
        if mode not in _VALID_CLAHE_MODES:
            raise ValueError(f"Unsupported clahe.mode {mode!r}; expected one of {_VALID_CLAHE_MODES}")

        if override is not None:
            return bool(override), mode, "override" if override else None
        if enable_clahe is not None:
            return bool(enable_clahe), mode, "override" if enable_clahe else None
        if mode == "on":
            return True, mode, "manual_on"
        if mode == "off":
            enabled = bool(clahe_cfg.get("enabled", False))
            return enabled, mode, "manual_on" if enabled else None

        # mode == "auto": evaluate on current image (after denoise and illumination normalization)
        gray_255 = _to_gray_255(working_01)
        stats = self.classifier.compute_luminance_stats(gray_255)
        if stats["dynamic_range"] < 1e-3:
            return False, mode, None

        b_thresh = float(clahe_cfg.get("auto_brightness_threshold", 110.0))
        c_thresh = float(clahe_cfg.get("auto_contrast_threshold", 35.0))
        p99_p1_thresh = float(clahe_cfg.get("auto_p99_p1_threshold", 120.0))
        ll_thresh = float(clahe_cfg.get("auto_low_light_ratio", 0.35))

        if stats["mean_brightness"] < b_thresh:
            return True, mode, "auto_low_brightness"
        if stats["contrast_std"] < c_thresh and stats["p99_p1_range"] < p99_p1_thresh:
            return True, mode, "auto_low_contrast"
        if stats["low_light_ratio"] >= ll_thresh:
            return True, mode, "auto_low_light_ratio"
        return False, mode, None

    def run(
        self,
        input_data: np.ndarray | list[np.ndarray],
        gaussian_mode: str | None = None,
        enable_clahe: bool | None = None,
        return_intermediates: bool = False,
        step_overrides: dict[str, bool] | None = None,
    ) -> PipelineResult:
        if step_overrides is not None:
            unknown = set(step_overrides.keys()) - _VALID_STEP_OVERRIDES
            if unknown:
                raise ValueError(
                    f"Unknown step_overrides key(s): {sorted(unknown)}; "
                    f"expected subset of {sorted(_VALID_STEP_OVERRIDES)}"
                )
        overrides: dict[str, bool] = dict(step_overrides) if step_overrides else {}

        start_time = time.perf_counter()
        applied_filters: list[str] = []
        detected_noises: list[NoiseType] = []
        intermediates: dict[str, np.ndarray] | None = {} if return_intermediates else None
        burst_method: str | None = None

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
            if intermediates is not None:
                intermediates["input"] = _restore_output_image(
                    norm_frames[0][0], orig_dtype, has_singleton
                )

            burst_allowed = overrides.get("burst", True)
            enough_frames = (
                len(norm_frames) >= 2
                if overrides.get("burst") is True
                else len(norm_frames) >= self.classifier.min_frames
            )
            if burst_allowed and enough_frames:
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
                if intermediates is not None:
                    intermediates["burst_merged"] = _restore_output_image(
                        working, orig_dtype, has_singleton
                    )
            else:
                working = norm_frames[0][0]
                applied_filters.append("burst_fallback_single_frame")
        else:
            working, orig_dtype, has_singleton = _normalize_input_image(input_data)
            if intermediates is not None:
                intermediates["input"] = _restore_output_image(working, orig_dtype, has_singleton)

        # Optional 4-corner perspective rectification BEFORE noise detection to crop desk borders
        persp_cfg = self.pre_cfg.get("perspective", {})
        persp_active = (
            bool(overrides["perspective"])
            if "perspective" in overrides
            else bool(persp_cfg.get("enabled", False))
        )
        persp_applied = False
        if persp_active:
            working, persp_applied = correct_perspective(
                working,
                min_area_ratio=float(persp_cfg.get("min_area_ratio", 0.20)),
                return_applied=True,
            )
            if persp_applied:
                applied_filters.append("perspective_correct")
                if intermediates is not None:
                    intermediates["perspective_corrected"] = _restore_output_image(
                        working, orig_dtype, has_singleton
                    )

        report = self.classifier.detect(working, return_mask=return_intermediates)
        for label in report.labels:
            if label not in detected_noises and not (
                label == NoiseType.CLEAN and NoiseType.BURST in detected_noises
            ):
                detected_noises.append(label)

        sigma = report.sigma_estimate
        has_sp = NoiseType.SALT_PEPPER in report.labels

        # Sequential Mixed-Noise Removal: Salt & Pepper first, then deskew, then re-estimate sigma
        amf_active = (
            bool(overrides["adaptive_median"]) if "adaptive_median" in overrides else has_sp
        )
        if amf_active:
            amf_cfg = self.filters_cfg.get("adaptive_median", {})
            working = adaptive_median_filter(
                working,
                initial_window=int(amf_cfg.get("initial_window", 3)),
                max_window=int(amf_cfg.get("max_window", 7)),
            )
            applied_filters.append("adaptive_median")
            if intermediates is not None:
                intermediates["adaptive_median"] = _restore_output_image(
                    working, orig_dtype, has_singleton
                )

        # Optional document deskew AFTER S&P removal so bicubic rotation never smears impulses
        deskew_cfg = self.pre_cfg.get("deskew", {})
        deskew_active = (
            bool(overrides["deskew"])
            if "deskew" in overrides
            else bool(deskew_cfg.get("enabled", False))
        )
        deskew_applied = False
        deskew_angle_deg = 0.0
        if deskew_active:
            min_ang = float(deskew_cfg.get("min_angle_deg", 0.3))
            working, deskew_angle_deg = deskew_document(
                working,
                max_angle_deg=float(deskew_cfg.get("max_angle_deg", 15.0)),
                min_angle_deg=min_ang,
                method=str(deskew_cfg.get("method", "auto")),
                return_angle=True,
            )
            if abs(deskew_angle_deg) >= min_ang:
                deskew_applied = True
                applied_filters.append("deskew")
                if intermediates is not None:
                    intermediates["deskewed"] = _restore_output_image(
                        working, orig_dtype, has_singleton
                    )

        if amf_active or deskew_applied:
            sigma = self.classifier.estimate_gaussian_sigma_image(working)

        router_cfg = self.filters_cfg.get("gaussian_router", {})
        effective_mode = gaussian_mode or str(router_cfg.get("mode", "auto"))

        # Run Gaussian denoising if sigma >= min_sigma or manual filter override is requested
        default_gaussian = sigma >= self.classifier.min_sigma or effective_mode != "auto"
        should_denoise_gaussian = (
            bool(overrides["gaussian"]) if "gaussian" in overrides else default_gaussian
        )
        if should_denoise_gaussian:
            chosen = self._select_gaussian_filter(sigma, effective_mode)
            working = self._apply_gaussian_filter(working, chosen, sigma)
            applied_filters.append(chosen)
            if intermediates is not None:
                intermediates["gaussian_denoised"] = _restore_output_image(
                    working, orig_dtype, has_singleton
                )

        # M2: Document illumination normalization (AFTER denoising, BEFORE CLAHE & sharpening)
        illum_cfg = self.pre_cfg.get("illumination", {})
        illum_active = (
            bool(overrides["illumination"])
            if "illumination" in overrides
            else bool(illum_cfg.get("enabled", False))
        )
        if illum_active:
            raw_k = illum_cfg.get("kernel_size", None)
            working = normalize_illumination(
                working,
                method=str(illum_cfg.get("method", "morphology_divide")),
                kernel_size=int(raw_k) if raw_k is not None else None,
                gaussian_sigma=float(illum_cfg.get("gaussian_sigma", 35.0)),
                target_bg=float(illum_cfg.get("target_bg", 0.92)),
                eps=float(illum_cfg.get("eps", 1e-3)),
            )
            applied_filters.append("illumination_normalize")
            if intermediates is not None:
                intermediates["illumination_normalized"] = _restore_output_image(
                    working, orig_dtype, has_singleton
                )

        # M3: Optional CLAHE post-denoising (supports off | on | auto)
        clahe_cfg = self.post_cfg.get("clahe", {})
        clahe_active, clahe_mode, clahe_reason = self._resolve_clahe_decision(
            working,
            clahe_cfg=clahe_cfg,
            enable_clahe=enable_clahe,
            override=overrides.get("clahe"),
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
            if intermediates is not None:
                intermediates["clahe"] = _restore_output_image(
                    working, orig_dtype, has_singleton
                )

        # Optional sharpening after denoising (skip on untouched CLEAN images unless overridden)
        sharp_cfg = self.post_cfg.get("sharpening", {})
        denoised_or_enhanced = any(
            f not in ("burst_fallback_single_frame",) for f in applied_filters
        )
        sharp_active = (
            bool(overrides["sharpening"])
            if "sharpening" in overrides
            else (bool(sharp_cfg.get("enabled", False)) and denoised_or_enhanced)
        )
        if sharp_active:
            method = str(sharp_cfg.get("method", "unsharp_mask"))
            working = sharpen_image(
                working,
                method=method,
                amount=float(sharp_cfg.get("amount", 1.2)),
                radius=float(sharp_cfg.get("radius", 1.0)),
                threshold=int(sharp_cfg.get("threshold", 2)),
            )
            applied_filters.append(f"sharpen_{method}")
            if intermediates is not None:
                intermediates["sharpened"] = _restore_output_image(
                    working, orig_dtype, has_singleton
                )

        out_image = _restore_output_image(working, orig_dtype, has_singleton)
        if intermediates is not None:
            intermediates["final"] = out_image.copy()

        telemetry: dict[str, Any] | None = None
        if return_intermediates:
            telemetry = {
                "burst_method": burst_method,
                "noise_stats": {
                    "mean_brightness": report.mean_brightness,
                    "contrast_std": report.contrast_std,
                    "dynamic_range": report.dynamic_range,
                    "low_light_ratio": report.low_light_ratio,
                    "saturated_border_ratio": report.saturated_border_ratio,
                },
                "clahe_mode": clahe_mode,
                "clahe_triggered": clahe_active,
                "clahe_reason": clahe_reason,
                "perspective_applied": persp_applied,
                "deskew_applied": deskew_applied,
                "deskew_angle_deg": float(deskew_angle_deg),
                "illumination_applied": illum_active,
                "step_overrides": overrides,
            }

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return PipelineResult(
            image=out_image,
            detected_noises=detected_noises,
            sigma_estimate=float(sigma),
            applied_filters=applied_filters,
            latency_ms=float(latency_ms),
            sp_mask=report.sp_mask.copy() if (return_intermediates and report.sp_mask is not None) else None,
            intermediates=intermediates,
            telemetry=telemetry,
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
        choices=["auto", "hybrid_auto", "wiener", "bilateral", "nlm", "hybrid_onnx"],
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
        "--clahe-mode",
        choices=["off", "on", "auto"],
        default=None,
        help="Override postprocessing.clahe.mode",
    )
    parser.add_argument(
        "--illumination",
        action="store_true",
        default=None,
        help="Enable document illumination normalization after denoising",
    )
    parser.add_argument(
        "--perspective",
        action="store_true",
        default=None,
        help="Enable 4-corner document perspective correction before noise detection",
    )
    parser.add_argument(
        "--deskew",
        action="store_true",
        default=None,
        help="Enable classical DIP document deskew after impulse removal",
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

    if args.clahe_mode is not None:
        pipeline.post_cfg.setdefault("clahe", {})["mode"] = args.clahe_mode

    cli_overrides: dict[str, bool] = {}
    if args.illumination:
        cli_overrides["illumination"] = True
    if args.perspective:
        cli_overrides["perspective"] = True
    if args.deskew:
        cli_overrides["deskew"] = True
    step_overrides: dict[str, bool] | None = cli_overrides or None

    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.exists():
        print(f"Error: input path does not exist: {in_path}", file=sys.stderr)
        return 1

    if in_path.is_file():
        img = _load_image(in_path)
        res = pipeline.run(
            img,
            gaussian_mode=args.gaussian_mode,
            enable_clahe=args.clahe,
            step_overrides=step_overrides,
        )
        target = (
            out_path / in_path.name
            if out_path.is_dir() or str(args.output).endswith("/")
            else out_path
        )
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
        res = pipeline.run(
            frames,
            gaussian_mode=args.gaussian_mode,
            enable_clahe=args.clahe,
            step_overrides=step_overrides,
        )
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
        res = pipeline.run(
            img,
            gaussian_mode=args.gaussian_mode,
            enable_clahe=args.clahe,
            step_overrides=step_overrides,
        )
        target = out_path / img_file.name
        cv2.imwrite(str(target), res.image)
        print(
            f"Processed {img_file.name} -> {target} | noises={[n.value for n in res.detected_noises]} "
            f"| filters={res.applied_filters} | {res.latency_ms:.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
