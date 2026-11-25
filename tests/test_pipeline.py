from pathlib import Path

import cv2
import numpy as np
import pytest

from noise_filter_cv import AdaptiveNoiseFilterPipeline, NoiseType
from noise_filter_cv.metrics import compute_psnr
from noise_filter_cv.pipeline import main as cli_main

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _clean_bgr(h: int = 96, w: int = 96) -> np.ndarray:
    y = np.linspace(30, 210, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 30, w, dtype=np.float32)[None, :]
    gray = np.clip(y + x, 0, 255).astype(np.uint8)
    return cv2.merge([gray, gray, gray])


def test_pipeline_clean_preserves_dtype_and_skips_denoising() -> None:
    pipeline = AdaptiveNoiseFilterPipeline.from_yaml(CONFIG_PATH)

    u8_img = _clean_bgr()
    res_u8 = pipeline.run(u8_img)
    assert res_u8.image.dtype == np.uint8
    assert res_u8.detected_noises == [NoiseType.CLEAN]
    assert res_u8.applied_filters == []

    f32_img = u8_img.astype(np.float32) / 255.0
    res_f32 = pipeline.run(f32_img)
    assert res_f32.image.dtype == np.float32
    assert res_f32.detected_noises == [NoiseType.CLEAN]


def test_pipeline_mixed_noise_runs_sequentially() -> None:
    rng = np.random.default_rng(101)
    pipeline = AdaptiveNoiseFilterPipeline.from_yaml(CONFIG_PATH)
    clean = _clean_bgr()

    noisy = np.clip(clean.astype(np.float32) + rng.normal(0.0, 18.0, clean.shape), 0, 255).astype(
        np.uint8
    )
    sp_mask = rng.random(clean.shape[:2])
    noisy[sp_mask < 0.03] = 0
    noisy[sp_mask > 0.97] = 255

    res = pipeline.run(noisy, enable_clahe=True)
    assert NoiseType.SALT_PEPPER in res.detected_noises
    assert NoiseType.GAUSSIAN in res.detected_noises
    assert NoiseType.MIXED in res.detected_noises
    assert res.applied_filters[0] == "adaptive_median"
    assert res.applied_filters[1] in {"wiener", "bilateral", "nlm"}
    assert "clahe" in res.applied_filters
    assert res.applied_filters.index("clahe") > 1
    assert res.image.dtype == np.uint8


def test_pipeline_manual_gaussian_override() -> None:
    rng = np.random.default_rng(202)
    pipeline = AdaptiveNoiseFilterPipeline.from_yaml(CONFIG_PATH)
    clean = _clean_bgr()
    noisy = np.clip(clean.astype(np.float32) + rng.normal(0.0, 15.0, clean.shape), 0, 255).astype(
        np.uint8
    )

    for mode in ("wiener", "bilateral", "nlm"):
        res = pipeline.run(noisy, gaussian_mode=mode)
        assert mode in res.applied_filters
        assert compute_psnr(clean, res.image) > compute_psnr(clean, noisy)


def test_pipeline_burst_and_edge_cases() -> None:
    rng = np.random.default_rng(303)
    pipeline = AdaptiveNoiseFilterPipeline.from_yaml(CONFIG_PATH)
    clean = _clean_bgr(64, 64)

    # Burst mode (>= 3 frames)
    frames = [
        np.clip(clean.astype(np.float32) + rng.normal(0.0, 15.0, clean.shape), 0, 255).astype(
            np.uint8
        )
        for _ in range(3)
    ]
    res_burst = pipeline.run(frames)
    assert NoiseType.BURST in res_burst.detected_noises
    assert any(f.startswith("burst_") for f in res_burst.applied_filters)

    # Fewer than min_frames -> fallback single frame
    res_short = pipeline.run(frames[:2])
    assert "burst_fallback_single_frame" in res_short.applied_filters

    # Mismatched frame shapes -> ValueError
    with pytest.raises(ValueError):
        pipeline.run([clean, np.zeros((32, 32, 3), dtype=np.uint8)])

    # Singleton channel (H, W, 1) preserved
    singleton = clean[:, :, :1]
    res_single = pipeline.run(singleton)
    assert res_single.image.shape == singleton.shape


def test_pipeline_cli_single_and_burst(tmp_path: Path) -> None:
    rng = np.random.default_rng(404)
    clean = _clean_bgr(64, 64)
    noisy = np.clip(clean.astype(np.float32) + rng.normal(0.0, 15.0, clean.shape), 0, 255).astype(
        np.uint8
    )

    in_file = tmp_path / "noisy.png"
    out_file = tmp_path / "out" / "denoised.png"
    cv2.imwrite(str(in_file), noisy)

    rc = cli_main(
        [
            "--input",
            str(in_file),
            "--output",
            str(out_file),
            "--config",
            str(CONFIG_PATH),
            "--gaussian-mode",
            "bilateral",
        ]
    )
    assert rc == 0
    assert out_file.exists()

    burst_dir = tmp_path / "burst_in"
    burst_dir.mkdir()
    for i in range(3):
        cv2.imwrite(str(burst_dir / f"f{i}.png"), noisy)
    burst_out = tmp_path / "burst_out" / "merged.png"
    rc_burst = cli_main(
        [
            "--input",
            str(burst_dir),
            "--output",
            str(burst_out),
            "--config",
            str(CONFIG_PATH),
            "--burst",
        ]
    )
    assert rc_burst == 0
    assert burst_out.exists()
