from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from noise_filter_cv.metrics.benchmark import (
    add_gaussian_noise,
    add_mixed_noise,
    add_salt_pepper_noise,
    generate_burst_sequence,
    run_benchmark,
    split_raw_images,
)


def _sample_image(shape: tuple[int, ...] = (64, 64, 3), dtype: type = np.uint8) -> np.ndarray:
    rng = np.random.default_rng(123)
    base = rng.integers(40, 215, size=shape, dtype=np.uint8)
    if dtype == np.float32:
        return base.astype(np.float32) / 255.0
    return base


def test_noise_generators_preserve_dtype_shape_and_seed() -> None:
    img_u8 = _sample_image((64, 64, 3), np.uint8)
    img_f32 = _sample_image((64, 64), np.float32)

    sp1 = add_salt_pepper_noise(img_u8, ratio=0.1, rng=np.random.default_rng(7))
    sp2 = add_salt_pepper_noise(img_u8, ratio=0.1, rng=np.random.default_rng(7))
    assert sp1.dtype == np.uint8
    assert sp1.shape == img_u8.shape
    assert np.array_equal(sp1, sp2)

    g1 = add_gaussian_noise(img_f32, sigma=20.0, rng=np.random.default_rng(7))
    assert g1.dtype == np.float32
    assert g1.shape == img_f32.shape
    assert 0.0 <= float(g1.min()) <= float(g1.max()) <= 1.0

    mixed = add_mixed_noise(img_u8, sp_ratio=0.05, sigma=15.0, rng=np.random.default_rng(9))
    assert mixed.dtype == np.uint8
    assert mixed.shape == img_u8.shape

    burst = generate_burst_sequence(img_u8, num_frames=4, sigma=10.0, rng=np.random.default_rng(9))
    assert len(burst) == 4
    assert all(f.shape == img_u8.shape and f.dtype == np.uint8 for f in burst)


def test_noise_generator_validation() -> None:
    img = _sample_image((32, 32), np.uint8)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        add_salt_pepper_noise(img, ratio=1.5, rng=rng)
    with pytest.raises(ValueError):
        add_gaussian_noise(img, sigma=-1.0, rng=rng)
    with pytest.raises(ValueError):
        generate_burst_sequence(img, num_frames=0, sigma=10.0, rng=rng)


def test_split_raw_images_no_overlap() -> None:
    assert split_raw_images([]) == ([], [])
    single = [Path("a.png")]
    assert split_raw_images(single) == ([], single)

    paths = [Path(f"img_{i}.png") for i in range(4)]
    tune, test = split_raw_images(paths, tune_ratio=0.5)
    assert len(tune) == 2
    assert len(test) == 2
    assert set(tune).isdisjoint(set(test))


def test_run_benchmark_quick_creates_reports_and_improves_psnr(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "outputs"
    raw_dir.mkdir()

    # Create 2 clean synthetic images so split_raw_images puts 1 in tune and 1 in test
    for idx in range(2):
        y, x = np.mgrid[0:64, 0:64]
        img = np.clip(40 + (x * 2) + (y * 1), 0, 255).astype(np.uint8)
        cv2.imwrite(str(raw_dir / f"scene_{idx}.png"), img)

    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    report = run_benchmark(
        raw_dir=raw_dir,
        output_dir=out_dir,
        config_path=config_path,
        seed=42,
        quick=True,
    )

    assert (out_dir / "benchmark_report.json").is_file()
    assert (out_dir / "benchmark_report.md").is_file()

    loaded = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    rows = {(r["scenario"], r["method"]): r for r in loaded["results"]}

    assert ("salt_pepper_p=0.15", "adaptive_auto") in rows
    assert ("gaussian_sigma=35", "single_nlm") in rows
    assert ("gaussian_sigma=35", "ablation_clahe_after") in rows
    assert ("mixed_p=0.05_sigma=10", "ablation_reverse_gaussian_first") in rows
    assert ("burst_n=3_sigma=20", "adaptive_auto") in rows

    # Adaptive pipeline must beat no_filter on S&P 0.15
    assert (
        rows[("salt_pepper_p=0.15", "adaptive_auto")]["mean_psnr_db"]
        > rows[("salt_pepper_p=0.15", "no_filter")]["mean_psnr_db"]
    )
    assert len(report["results"]) == len(loaded["results"])
