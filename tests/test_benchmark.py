from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from noise_filter_cv.metrics.benchmark import (
    add_document_shadow,
    add_gaussian_noise,
    add_mixed_noise,
    add_salt_pepper_noise,
    ensure_sample_document_images,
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


def test_add_document_shadow_preserves_dtype_shape_and_seed() -> None:
    img_u8 = np.full((64, 80, 3), 240, dtype=np.uint8)
    img_f32 = np.full((64, 80, 1), 0.9, dtype=np.float32)

    s1 = add_document_shadow(img_u8, rng=np.random.default_rng(7), mode="diagonal", min_gain=0.35)
    s2 = add_document_shadow(img_u8, rng=np.random.default_rng(7), mode="diagonal", min_gain=0.35)
    assert s1.dtype == np.uint8
    assert s1.shape == img_u8.shape
    assert np.array_equal(s1, s2)
    # Shadow must darken at least part of the uniform page without exceeding original value
    assert s1.min() < s1.max()
    assert int(s1.max()) <= 240

    sr = add_document_shadow(img_f32, rng=np.random.default_rng(11), mode="radial", min_gain=0.4)
    assert sr.dtype == np.float32
    assert sr.shape == img_f32.shape
    assert 0.0 <= float(sr.min()) < float(sr.max()) <= 0.9 + 1e-6

    sa = add_document_shadow(img_u8[:, :, 0], rng=np.random.default_rng(5), mode="auto")
    assert sa.dtype == np.uint8
    assert sa.shape == (64, 80)

    with pytest.raises(ValueError):
        add_document_shadow(img_u8, rng=np.random.default_rng(0), mode="invalid")
    with pytest.raises(ValueError):
        add_document_shadow(img_u8, rng=np.random.default_rng(0), min_gain=0.0)


def test_generate_burst_sequence_low_light_and_validation() -> None:
    img = np.full((32, 32), 200, dtype=np.uint8)
    frames = generate_burst_sequence(
        img, num_frames=3, sigma=5.0, rng=np.random.default_rng(42), brightness_scale=0.65
    )
    assert len(frames) == 3
    assert float(frames[0].mean()) == pytest.approx(200 * 0.65, abs=5.0)

    with pytest.raises(ValueError):
        generate_burst_sequence(
            img, num_frames=2, sigma=5.0, rng=np.random.default_rng(0), brightness_scale=1.5
        )


def test_ensure_sample_document_images_creates_paired_gt(tmp_path: Path) -> None:
    doc_dir = tmp_path / "docs"
    created = ensure_sample_document_images(doc_dir)
    assert len(created) == 8
    assert any("_en_" in p.stem for p in created)
    assert any("_vi_" in p.stem for p in created)
    for img_path in created:
        gt_path = img_path.with_suffix(".txt")
        assert img_path.is_file()
        assert gt_path.is_file()
        assert gt_path.read_text(encoding="utf-8").strip() != ""
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        assert img is not None and img.ndim == 3

    # Calling again is idempotent and returns existing files
    second = ensure_sample_document_images(doc_dir)
    assert second == created


def test_run_benchmark_v020_schema_and_document_scenarios(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "outputs"
    raw_dir.mkdir()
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
        with_ocr=False,
    )

    assert report["schema_version"] == "0.2.0"
    assert report["ocr_engine"] is None
    assert len(report["eval_document_images"]) >= 1

    loaded = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "0.2.0"
    assert loaded["ocr_engine"] is None

    rows = {(r["scenario"], r["method"]): r for r in loaded["results"]}
    assert ("document_shadow_sigma=10", "no_filter") in rows
    assert ("document_shadow_sigma=10", "ablation_illum_before_denoise") in rows
    assert ("document_shadow_sigma=10", "adaptive_auto_v010") in rows
    assert ("document_shadow_sigma=10", "adaptive_auto_v020") in rows
    assert ("document_combo_p=0.05_sigma=15", "single_wiener") in rows
    assert ("document_combo_p=0.05_sigma=15", "single_bilateral") in rows
    assert ("document_combo_p=0.05_sigma=15", "single_nlm") in rows
    assert ("document_combo_p=0.05_sigma=15", "ablation_clahe_before") in rows
    assert ("document_combo_p=0.05_sigma=15", "ablation_reverse_gaussian_first") in rows
    assert ("document_burst_n=3_sigma=20", "adaptive_auto_v020") in rows

    for r in loaded["results"]:
        assert r["mean_cer"] is None
        assert r["mean_wer"] is None
        assert r["mean_ocr_confidence"] is None

    md_text = (out_dir / "benchmark_report.md").read_text(encoding="utf-8")
    assert "Ablation Study Summary (Document Scenarios)" in md_text
    assert "| Method | Scenarios | PSNR (dB) |" in md_text
    assert "adaptive_auto_v020" in md_text
    assert "adaptive_auto_v010" in md_text
