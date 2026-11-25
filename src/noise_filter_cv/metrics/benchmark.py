from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage import data as skimage_data

from noise_filter_cv.classifier.detector import NoiseType
from noise_filter_cv.filters.adaptive_median import adaptive_median_filter
from noise_filter_cv.metrics.quality import compute_psnr, compute_ssim
from noise_filter_cv.pipeline import (
    AdaptiveNoiseFilterPipeline,
    _normalize_input_image,
    _restore_output_image,
)
from noise_filter_cv.preprocessing.clahe import apply_clahe

_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def add_salt_pepper_noise(
    image: np.ndarray,
    ratio: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add Salt & Pepper impulse noise to an image, preserving original dtype."""
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be in [0, 1], got {ratio}")
    arr = np.asarray(image).copy()
    if ratio == 0.0:
        return arr

    h, w = arr.shape[:2]
    probs = rng.random((h, w))
    salt_mask = probs < (ratio / 2.0)
    pepper_mask = (probs >= (ratio / 2.0)) & (probs < ratio)

    high_val: float | int = 255 if arr.dtype == np.uint8 else 1.0
    low_val: float | int = 0 if arr.dtype == np.uint8 else 0.0

    arr[salt_mask] = high_val
    arr[pepper_mask] = low_val
    return arr


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add zero-mean Gaussian noise with std `sigma` (0-255 scale), preserving dtype."""
    if sigma < 0.0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    arr = np.asarray(image)
    if sigma == 0.0:
        return arr.copy()

    norm, orig_dtype, has_singleton = _normalize_input_image(arr)
    noise = rng.normal(loc=0.0, scale=sigma / 255.0, size=norm.shape).astype(np.float32)
    noisy = np.clip(norm + noise, 0.0, 1.0)
    return _restore_output_image(noisy, orig_dtype, has_singleton)


def add_mixed_noise(
    image: np.ndarray,
    sp_ratio: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add Gaussian noise followed by Salt & Pepper impulse noise."""
    noisy_gauss = add_gaussian_noise(image, sigma=sigma, rng=rng)
    return add_salt_pepper_noise(noisy_gauss, ratio=sp_ratio, rng=rng)


def generate_burst_sequence(
    image: np.ndarray,
    num_frames: int,
    sigma: float,
    rng: np.random.Generator,
    max_shift_px: float = 3.0,
    max_angle_deg: float = 1.5,
) -> list[np.ndarray]:
    """Generate a synthetic burst sequence with small affine motion + independent Gaussian noise."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be >= 1, got {num_frames}")

    base = np.asarray(image)
    h, w = base.shape[:2]
    center = (w / 2.0, h / 2.0)

    frames: list[np.ndarray] = [add_gaussian_noise(base, sigma=sigma, rng=rng)]
    for _ in range(1, num_frames):
        dx = float(rng.uniform(-max_shift_px, max_shift_px))
        dy = float(rng.uniform(-max_shift_px, max_shift_px))
        angle = float(rng.uniform(-max_angle_deg, max_angle_deg))
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        mat[0, 2] += dx
        mat[1, 2] += dy
        warped = cv2.warpAffine(
            base,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        frames.append(add_gaussian_noise(warped, sigma=sigma, rng=rng))
    return frames


def ensure_sample_raw_images(raw_dir: Path) -> list[Path]:
    """Ensure `raw_dir` contains clean reference images; populate from skimage.data if empty."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS
    )
    if existing:
        return existing

    samples: dict[str, np.ndarray] = {
        "camera_gray.png": skimage_data.camera(),
        "astronaut_bgr.png": cv2.cvtColor(skimage_data.astronaut(), cv2.COLOR_RGB2BGR),
        "chelsea_bgr.png": cv2.cvtColor(skimage_data.chelsea(), cv2.COLOR_RGB2BGR),
        "coffee_bgr.png": cv2.cvtColor(skimage_data.coffee(), cv2.COLOR_RGB2BGR),
    }
    created: list[Path] = []
    for filename, img in samples.items():
        out_path = raw_dir / filename
        cv2.imwrite(str(out_path), img)
        created.append(out_path)
    return created


def split_raw_images(
    image_paths: list[Path],
    tune_ratio: float = 0.5,
) -> tuple[list[Path], list[Path]]:
    """Split images deterministically by scene stem to prevent near-duplicate data leakage."""
    if not image_paths:
        return [], []
    if len(image_paths) == 1:
        return [], list(image_paths)

    sorted_paths = sorted(image_paths, key=lambda p: p.stem)
    split_idx = max(1, min(len(sorted_paths) - 1, round(len(sorted_paths) * tune_ratio)))
    return sorted_paths[:split_idx], sorted_paths[split_idx:]


@dataclass
class BenchmarkEntry:
    """Single aggregated benchmark row."""

    scenario: str
    method: str
    count: int
    mean_psnr_db: float
    mean_ssim: float
    mean_latency_ms: float
    classification_accuracy: float | None = None
    sigma_mae: float | None = None


def _expected_label_matched(scenario: str, detected: list[NoiseType]) -> bool:
    if scenario.startswith("salt_pepper"):
        return NoiseType.SALT_PEPPER in detected
    if scenario.startswith("gaussian"):
        return NoiseType.GAUSSIAN in detected
    if scenario.startswith("mixed"):
        return NoiseType.SALT_PEPPER in detected and NoiseType.GAUSSIAN in detected
    if scenario.startswith("burst"):
        return NoiseType.BURST in detected
    return False


def _run_reverse_mixed(
    pipeline: AdaptiveNoiseFilterPipeline,
    noisy: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Ablation helper: run Gaussian filter BEFORE Adaptive Median on mixed noise."""
    import time

    start = time.perf_counter()
    working, orig_dtype, has_singleton = _normalize_input_image(noisy)
    report = pipeline.classifier.detect(working)
    mode = pipeline._select_gaussian_filter(report.sigma_estimate, "auto")
    working = pipeline._apply_gaussian_filter(working, mode, report.sigma_estimate)
    amf_cfg = pipeline.filters_cfg.get("adaptive_median", {})
    working = adaptive_median_filter(
        working,
        initial_window=int(amf_cfg.get("initial_window", 3)),
        max_window=int(amf_cfg.get("max_window", 7)),
    )
    latency_ms = (time.perf_counter() - start) * 1000.0
    return _restore_output_image(working, orig_dtype, has_singleton), latency_ms


def run_benchmark(
    raw_dir: Path,
    output_dir: Path,
    config_path: Path,
    seed: int = 42,
    quick: bool = False,
) -> dict[str, Any]:
    """Run synthetic generation, baseline comparison, and ablation study per docs/evaluation.md."""
    raw_paths = ensure_sample_raw_images(raw_dir)
    _, test_paths = split_raw_images(raw_paths, tune_ratio=0.5)
    eval_paths = test_paths[:2] if quick else test_paths

    pipeline = AdaptiveNoiseFilterPipeline.from_yaml(config_path)
    rng = np.random.default_rng(seed)

    sp_levels = [0.05, 0.15] if quick else [0.02, 0.05, 0.15, 0.30]
    gauss_levels = [10.0, 35.0] if quick else [5.0, 10.0, 20.0, 35.0, 50.0]
    mixed_levels = [(0.05, 10.0)] if quick else [(0.05, 10.0), (0.10, 25.0)]
    burst_counts = [3] if quick else [3, 5, 7]

    records: dict[tuple[str, str], list[dict[str, float | bool | None]]] = {}

    def _record(
        scenario: str,
        method: str,
        clean: np.ndarray,
        est: np.ndarray,
        latency_ms: float,
        acc: bool | None = None,
        sigma_err: float | None = None,
    ) -> None:
        key = (scenario, method)
        records.setdefault(key, []).append(
            {
                "psnr": compute_psnr(clean, est),
                "ssim": compute_ssim(clean, est),
                "latency_ms": latency_ms,
                "acc": acc,
                "sigma_err": sigma_err,
            }
        )

    for img_path in eval_paths:
        clean = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if clean is None:
            continue
        if quick and max(clean.shape[:2]) > 256:
            scale = 256.0 / max(clean.shape[:2])
            clean = cv2.resize(
                clean,
                (int(clean.shape[1] * scale), int(clean.shape[0] * scale)),
                interpolation=cv2.INTER_AREA,
            )

        # 1. Salt & Pepper scenarios
        for p in sp_levels:
            scen = f"salt_pepper_p={p}"
            noisy = add_salt_pepper_noise(clean, ratio=p, rng=rng)
            _record(scen, "no_filter", clean, noisy, 0.0)
            res = pipeline.run(noisy)
            _record(
                scen,
                "adaptive_auto",
                clean,
                res.image,
                res.latency_ms,
                acc=_expected_label_matched(scen, res.detected_noises),
            )

        # 2. Gaussian scenarios
        for sigma in gauss_levels:
            scen = f"gaussian_sigma={int(sigma)}"
            noisy = add_gaussian_noise(clean, sigma=sigma, rng=rng)
            _record(scen, "no_filter", clean, noisy, 0.0)

            res_auto = pipeline.run(noisy, gaussian_mode="auto")
            _record(
                scen,
                "adaptive_auto",
                clean,
                res_auto.image,
                res_auto.latency_ms,
                acc=_expected_label_matched(scen, res_auto.detected_noises),
                sigma_err=abs(res_auto.sigma_estimate - sigma),
            )

            for mode in ("wiener", "bilateral", "nlm"):
                res_m = pipeline.run(noisy, gaussian_mode=mode)
                _record(scen, f"single_{mode}", clean, res_m.image, res_m.latency_ms)

            # Ablation: CLAHE after vs before denoise
            res_clahe_after = pipeline.run(noisy, enable_clahe=True)
            _record(scen, "ablation_clahe_after", clean, res_clahe_after.image, res_clahe_after.latency_ms)

            clahe_before_in = apply_clahe(noisy)
            res_clahe_before = pipeline.run(clahe_before_in, enable_clahe=False)
            _record(scen, "ablation_clahe_before", clean, res_clahe_before.image, res_clahe_before.latency_ms)

        # 3. Mixed scenarios + Ablation (S&P -> Gaussian vs Gaussian -> S&P)
        for p, sigma in mixed_levels:
            scen = f"mixed_p={p}_sigma={int(sigma)}"
            noisy = add_mixed_noise(clean, sp_ratio=p, sigma=sigma, rng=rng)
            _record(scen, "no_filter", clean, noisy, 0.0)

            res_seq = pipeline.run(noisy, gaussian_mode="auto")
            _record(
                scen,
                "adaptive_auto",
                clean,
                res_seq.image,
                res_seq.latency_ms,
                acc=_expected_label_matched(scen, res_seq.detected_noises),
            )

            rev_img, rev_latency = _run_reverse_mixed(pipeline, noisy)
            _record(scen, "ablation_reverse_gaussian_first", clean, rev_img, rev_latency)

        # 4. Burst scenarios
        for n_frames in burst_counts:
            scen = f"burst_n={n_frames}_sigma=20"
            frames = generate_burst_sequence(clean, num_frames=n_frames, sigma=20.0, rng=rng)
            _record(scen, "no_filter", clean, frames[0], 0.0)
            res_burst = pipeline.run(frames)
            _record(
                scen,
                "adaptive_auto",
                clean,
                res_burst.image,
                res_burst.latency_ms,
                acc=_expected_label_matched(scen, res_burst.detected_noises),
            )

    entries: list[BenchmarkEntry] = []
    for (scenario, method), rows in records.items():
        accs = [float(r["acc"]) for r in rows if r["acc"] is not None]
        errs = [float(r["sigma_err"]) for r in rows if r["sigma_err"] is not None]
        entries.append(
            BenchmarkEntry(
                scenario=scenario,
                method=method,
                count=len(rows),
                mean_psnr_db=float(np.mean([float(r["psnr"]) for r in rows])),
                mean_ssim=float(np.mean([float(r["ssim"]) for r in rows])),
                mean_latency_ms=float(np.mean([float(r["latency_ms"]) for r in rows])),
                classification_accuracy=float(np.mean(accs)) if accs else None,
                sigma_mae=float(np.mean(errs)) if errs else None,
            )
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "seed": seed,
        "quick": quick,
        "eval_images": [p.name for p in eval_paths],
        "results": [asdict(e) for e in entries],
    }

    json_path = output_dir / "benchmark_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# Benchmark Report (`noise-filter-cv`)",
        "",
        f"- **Seed:** `{seed}`",
        f"- **Eval images ({len(eval_paths)}):** {', '.join(p.name for p in eval_paths)}",
        "",
        "| Scenario | Method | PSNR (dB) | SSIM | Latency (ms) | Cls Acc | Sigma MAE |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for e in entries:
        acc_str = f"{e.classification_accuracy:.2f}" if e.classification_accuracy is not None else "-"
        mae_str = f"{e.sigma_mae:.2f}" if e.sigma_mae is not None else "-"
        md_lines.append(
            f"| {e.scenario} | {e.method} | {e.mean_psnr_db:.2f} | {e.mean_ssim:.4f} | "
            f"{e.mean_latency_ms:.1f} | {acc_str} | {mae_str} |"
        )
    md_path = output_dir / "benchmark_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run adaptive-noise-filter-cv benchmark suite.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/outputs"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true", help="Run a smaller subset for fast smoke check.")
    args = parser.parse_args(argv)

    report = run_benchmark(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        config_path=args.config,
        seed=args.seed,
        quick=args.quick,
    )
    print(
        f"Benchmark complete on {len(report['eval_images'])} images "
        f"({len(report['results'])} rows). Saved to {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
