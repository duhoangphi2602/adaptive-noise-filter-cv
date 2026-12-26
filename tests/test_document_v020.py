from pathlib import Path

import cv2
import numpy as np
import pytest

from noise_filter_cv import AdaptiveNoiseFilterPipeline, NoiseType
from noise_filter_cv.classifier.detector import NoiseClassifier, _flat_patch_sigma_with_ratio
from noise_filter_cv.pipeline import main as cli_main
from noise_filter_cv.preprocessing import normalize_illumination

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def _make_clean_document(h: int = 192, w: int = 256) -> np.ndarray:
    """Create a synthetic clean document: white 255 background, thin 1-2px strokes, dots, margins."""
    img = np.full((h, w), 255, dtype=np.uint8)
    # Thin horizontal/vertical 1-2px strokes simulating text lines & characters
    x_end = min(w - 24, 180)
    for row in (52, 72, 92):
        img[row, 48:x_end] = 0
        img[row + 1, 56 : min(70, x_end)] = 0
    for col in (48, 68, 92, 120, 152, 178):
        if col < w - 16:
            img[48:62, col] = 0
            img[68:82, col] = 0
    # 2x2 dots simulating Vietnamese diacritics / punctuation
    for y, x in ((44, 52), (44, 74), (64, 98), (84, 126), (104, 158)):
        if y + 2 < h and x + 2 < w:
            img[y : y + 2, x : x + 2] = 0
    return img


def _add_sp(img: np.ndarray, ratio: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = img.copy()
    p = rng.random(out.shape[:2])
    out[p < ratio / 2.0] = 0
    out[(p >= ratio / 2.0) & (p < ratio)] = 255
    return out


def test_clean_document_not_flagged_as_sp_or_gaussian() -> None:
    doc = _make_clean_document()
    clf = NoiseClassifier()
    report = clf.detect(doc, return_mask=True)

    assert report.is_clean is True
    assert report.labels == [NoiseType.CLEAN]
    assert report.salt_pepper_ratio < clf.min_noise_ratio
    assert report.sigma_estimate < clf.min_sigma
    assert report.sp_mask is not None
    assert report.sp_mask.dtype == np.bool_
    assert report.sp_mask.shape == doc.shape
    assert int(np.sum(report.sp_mask)) == 0
    assert report.saturated_border_ratio > 0.0

    # clahe.mode="auto" must NOT falsely trigger on sparse high-contrast clean document
    cfg = {
        "classifier": {},
        "preprocessing": {"illumination": {"enabled": False}},
        "postprocessing": {
            "clahe": {
                "enabled": False,
                "mode": "auto",
                "auto_brightness_threshold": 110.0,
                "auto_contrast_threshold": 35.0,
                "auto_p99_p1_threshold": 120.0,
                "auto_low_light_ratio": 0.35,
            },
            "sharpening": {"enabled": True},
        },
    }
    pipeline = AdaptiveNoiseFilterPipeline(cfg)
    res = pipeline.run(doc, return_intermediates=True)
    assert "clahe" not in res.applied_filters
    assert res.telemetry is not None
    assert res.telemetry["clahe_mode"] == "auto"
    assert res.telemetry["clahe_triggered"] is False


@pytest.mark.parametrize("ratio", [0.02, 0.15])
def test_document_salt_pepper_detected_light_and_heavy(ratio: float) -> None:
    doc = _make_clean_document()
    noisy = _add_sp(doc, ratio=ratio, seed=77)
    clf = NoiseClassifier()
    report = clf.detect(noisy, return_mask=True)

    assert NoiseType.SALT_PEPPER in report.labels
    assert report.salt_pepper_ratio >= clf.min_noise_ratio
    assert report.sp_mask is not None
    assert int(np.sum(report.sp_mask)) > 0


def test_saturated_border_patch_filtering_ratio_085() -> None:
    # 2x2 grid of 16x16 patches: top-left 100% white, others ~60% clipped white with variation
    img = np.full((32, 32), 255.0, dtype=np.float32)
    rng = np.random.default_rng(123)
    for py, px in ((0, 16), (16, 0), (16, 16)):
        patch = np.full((16, 16), 255.0, dtype=np.float32)
        # Keep ~55% saturated at 255, ~45% noisy around 220..245
        mask = rng.random((16, 16)) < 0.45
        patch[mask] = rng.uniform(220.0, 245.0, size=int(np.sum(mask)))
        img[py : py + 16, px : px + 16] = patch

    sigma, sat_ratio = _flat_patch_sigma_with_ratio(
        img,
        patch_size=16,
        sat_low=2.0,
        sat_high=253.0,
        max_saturated_ratio=0.85,
    )
    assert sigma is not None
    assert sigma > 0.0
    # Only the 100%-saturated top-left patch (1/4 = 0.25) should be discarded
    assert abs(sat_ratio - 0.25) < 1e-6


@pytest.mark.parametrize("method", ["morphology_divide", "gaussian_divide"])
def test_normalize_illumination_flattens_shadow_and_preserves_dtype(method: str) -> None:
    doc = _make_clean_document(160, 200).astype(np.float32) / 255.0
    # Diagonal shadow gradient from 0.35 (left-top) to 1.0 (right-bottom)
    yy, xx = np.mgrid[0:160, 0:200].astype(np.float32)
    shadow = 0.35 + 0.65 * (0.5 * (yy / 159.0) + 0.5 * (xx / 199.0))
    shadowed = np.clip(doc * shadow, 0.0, 1.0)

    # Background pixels mask (where original doc is pure white)
    bg_mask = doc > 0.99
    std_before = float(np.std(shadowed[bg_mask]))

    norm_f32 = normalize_illumination(shadowed, method=method, target_bg=0.92)
    assert norm_f32.dtype == np.float32
    assert norm_f32.shape == shadowed.shape
    std_after = float(np.std(norm_f32[bg_mask]))
    assert std_after < std_before * 0.5

    # Standalone uint8 BGR preserves dtype & shape
    shadowed_bgr_u8 = cv2.merge([np.clip(np.rint(shadowed * 255.0), 0, 255).astype(np.uint8)] * 3)
    norm_bgr_u8 = normalize_illumination(shadowed_bgr_u8, method=method)
    assert norm_bgr_u8.dtype == np.uint8
    assert norm_bgr_u8.shape == shadowed_bgr_u8.shape


def test_normalize_illumination_edge_cases() -> None:
    const = np.full((32, 32), 180, dtype=np.uint8)
    assert np.array_equal(normalize_illumination(const), const)

    tiny = np.array([[10, 200], [50, 250]], dtype=np.uint8)
    assert np.array_equal(normalize_illumination(tiny), tiny)

    singleton = np.full((32, 32, 1), 128, dtype=np.uint8)
    out = normalize_illumination(singleton)
    assert out.shape == singleton.shape
    assert out.dtype == np.uint8

    with pytest.raises(ValueError):
        normalize_illumination(const, method="unknown_method")


def test_pipeline_return_intermediates_and_step_overrides() -> None:
    pipeline = AdaptiveNoiseFilterPipeline.from_yaml(CONFIG_PATH)
    # Realistic off-white scanned paper (215) so clipped Gaussian noise remains measurable
    doc = np.minimum(_make_clean_document(128, 160), 215)
    rng = np.random.default_rng(55)
    noisy = np.clip(doc.astype(np.float32) + rng.normal(0.0, 14.0, doc.shape), 0, 255).astype(
        np.uint8
    )
    noisy = _add_sp(noisy, ratio=0.04, seed=56)

    # Default run keeps v0.1.0 lightweight behavior
    default_res = pipeline.run(noisy)
    assert default_res.intermediates is None
    assert default_res.sp_mask is None
    assert default_res.telemetry is None

    # Full X-Ray trace with illumination + clahe forced on via step_overrides
    res = pipeline.run(
        noisy,
        return_intermediates=True,
        step_overrides={"illumination": True, "clahe": True},
    )
    assert res.intermediates is not None
    assert res.sp_mask is not None
    assert res.sp_mask.dtype == np.bool_
    assert res.sp_mask.shape == noisy.shape
    assert res.telemetry is not None
    assert res.telemetry["illumination_applied"] is True
    assert res.telemetry["clahe_triggered"] is True
    assert res.telemetry["clahe_reason"] == "override"

    expected_order = [
        "input",
        "adaptive_median",
        "gaussian_denoised",
        "illumination_normalized",
        "clahe",
        "sharpened",
        "final",
    ]
    assert list(res.intermediates.keys()) == expected_order
    for arr in res.intermediates.values():
        assert arr.dtype == np.uint8
        assert arr.shape == noisy.shape

    # Verify turning steps off via step_overrides
    res_skip = pipeline.run(
        noisy,
        step_overrides={"adaptive_median": False, "gaussian": False, "sharpening": False},
    )
    assert "adaptive_median" not in res_skip.applied_filters
    assert res_skip.applied_filters == []

    # Invalid step_overrides key raises ValueError
    with pytest.raises(ValueError, match="Unknown step_overrides"):
        pipeline.run(noisy, step_overrides={"invalid_step": True})


def test_pipeline_clahe_auto_triggers_on_low_contrast_and_dark() -> None:
    cfg = {
        "preprocessing": {"illumination": {"enabled": False}},
        "postprocessing": {
            "clahe": {
                "enabled": False,
                "mode": "auto",
                "auto_brightness_threshold": 110.0,
                "auto_contrast_threshold": 35.0,
                "auto_p99_p1_threshold": 120.0,
                "auto_low_light_ratio": 0.35,
            },
            "sharpening": {"enabled": False},
        },
    }
    pipeline = AdaptiveNoiseFilterPipeline(cfg)

    # Low-contrast hazy image (values in [120, 150], std < 35, p99-p1 < 120)
    hazy = np.linspace(120, 150, 64 * 64, dtype=np.float32).reshape(64, 64) / 255.0
    res_hazy = pipeline.run(hazy, return_intermediates=True)
    assert "clahe" in res_hazy.applied_filters
    assert res_hazy.telemetry is not None
    assert res_hazy.telemetry["clahe_reason"] == "auto_low_contrast"
    assert res_hazy.image.dtype == np.float32

    # Dark image (mean_brightness < 110)
    dark = np.linspace(20, 90, 64 * 64, dtype=np.float32).reshape(64, 64).astype(np.uint8)
    res_dark = pipeline.run(dark, return_intermediates=True)
    assert "clahe" in res_dark.applied_filters
    assert res_dark.telemetry is not None
    assert res_dark.telemetry["clahe_reason"] == "auto_low_brightness"


# --- 5 Integration & Sync Test Gaps ---


def test_burst_mode_return_intermediates_and_burst_override() -> None:
    pipeline = AdaptiveNoiseFilterPipeline.from_yaml(CONFIG_PATH)
    base = np.minimum(_make_clean_document(96, 128), 220)
    rng = np.random.default_rng(301)
    frames = [
        np.clip(base.astype(np.float32) + rng.normal(0.0, 12.0, base.shape), 0, 255).astype(
            np.uint8
        )
        for _ in range(3)
    ]

    res = pipeline.run(frames, return_intermediates=True)
    assert NoiseType.BURST in res.detected_noises
    assert res.intermediates is not None
    assert "input" in res.intermediates
    assert "burst_merged" in res.intermediates
    assert "final" in res.intermediates
    assert res.telemetry is not None
    assert res.telemetry["burst_method"] is not None
    assert str(res.telemetry["burst_method"]).startswith("burst_")
    for arr in res.intermediates.values():
        assert arr.dtype == np.uint8
        assert arr.shape == base.shape

    # step_overrides={"burst": False} skips burst merging even when len(frames) >= min_frames
    res_no_burst = pipeline.run(
        frames,
        return_intermediates=True,
        step_overrides={"burst": False},
    )
    assert NoiseType.BURST not in res_no_burst.detected_noises
    assert "burst_fallback_single_frame" in res_no_burst.applied_filters
    assert res_no_burst.intermediates is not None
    assert "burst_merged" not in res_no_burst.intermediates
    assert res_no_burst.telemetry is not None
    assert res_no_burst.telemetry["burst_method"] is None


@pytest.mark.parametrize("ratio", [0.15, 0.30])
def test_doc_white_heavy_sp_recall_bypass(ratio: float) -> None:
    doc = _make_clean_document()
    clf = NoiseClassifier()
    clean_report = clf.detect(doc, return_mask=True)
    assert clean_report.is_clean is True
    assert clean_report.sp_mask is not None
    assert int(np.sum(clean_report.sp_mask)) == 0

    noisy = _add_sp(doc, ratio=ratio, seed=77)
    g = noisy.astype(np.float32)
    med = cv2.medianBlur(noisy, 3).astype(np.float32)
    raw_c = ((g <= clf.extreme_low) | (g >= clf.extreme_high)) & (
        np.abs(g - med) >= clf.median_diff_threshold
    )

    has_sp, sp_ratio, sp_mask = clf.detect_salt_pepper_mask(g)
    recall_vs_raw_c = float(np.sum(sp_mask & raw_c)) / max(1, int(np.sum(raw_c)))
    assert has_sp is True
    assert sp_ratio >= clf.min_noise_ratio
    assert recall_vs_raw_c >= 0.90


def test_cli_v020_illumination_and_clahe_mode_single_and_burst(tmp_path: Path) -> None:
    doc = _make_clean_document(96, 128)
    rng = np.random.default_rng(401)
    noisy = np.clip(doc.astype(np.float32) + rng.normal(0.0, 10.0, doc.shape), 0, 255).astype(
        np.uint8
    )

    in_file = tmp_path / "doc.png"
    out_file = tmp_path / "out" / "doc_restored.png"
    cv2.imwrite(str(in_file), noisy)
    rc_single = cli_main(
        [
            "--input",
            str(in_file),
            "--output",
            str(out_file),
            "--config",
            str(CONFIG_PATH),
            "--illumination",
            "--clahe-mode",
            "auto",
        ]
    )
    assert rc_single == 0
    assert out_file.exists()

    burst_dir = tmp_path / "burst_docs"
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
            "--illumination",
            "--clahe-mode",
            "auto",
        ]
    )
    assert rc_burst == 0
    assert burst_out.exists()


def test_clahe_three_tier_priority_matrix_and_validation() -> None:
    img = np.full((64, 64), 180, dtype=np.uint8)
    img[20:44, 20:44] = 40  # high contrast, bright -> auto would NOT trigger

    # Tier 3: mode="on" triggers when enable_clahe & step_overrides are unset
    p_on = AdaptiveNoiseFilterPipeline(
        {"postprocessing": {"clahe": {"enabled": False, "mode": "on"}, "sharpening": {"enabled": False}}}
    )
    r_mode_on = p_on.run(img, return_intermediates=True)
    assert "clahe" in r_mode_on.applied_filters
    assert r_mode_on.telemetry is not None and r_mode_on.telemetry["clahe_reason"] == "manual_on"

    # Tier 2: enable_clahe=False overrides mode="on"
    r_arg_off = p_on.run(img, enable_clahe=False, return_intermediates=True)
    assert "clahe" not in r_arg_off.applied_filters

    # Tier 1: step_overrides={"clahe": True} overrides enable_clahe=False
    r_ovr_on = p_on.run(
        img,
        enable_clahe=False,
        step_overrides={"clahe": True},
        return_intermediates=True,
    )
    assert "clahe" in r_ovr_on.applied_filters
    assert r_ovr_on.telemetry is not None and r_ovr_on.telemetry["clahe_reason"] == "override"

    # Invalid clahe.mode raises ValueError
    p_bad_mode = AdaptiveNoiseFilterPipeline(
        {"postprocessing": {"clahe": {"mode": "invalid_mode"}}}
    )
    with pytest.raises(ValueError, match="Unsupported clahe.mode"):
        p_bad_mode.run(img)

    # Unknown step_overrides key raises ValueError
    with pytest.raises(ValueError, match="Unknown step_overrides"):
        p_on.run(img, step_overrides={"nonexistent_step": True})


def test_singleton_intermediates_and_illumination_bgr_color_preservation() -> None:
    pipeline = AdaptiveNoiseFilterPipeline.from_yaml(CONFIG_PATH)
    base = np.minimum(_make_clean_document(96, 128), 220)
    singleton = base[:, :, np.newaxis]

    res = pipeline.run(
        singleton,
        return_intermediates=True,
        step_overrides={"illumination": True, "clahe": True, "sharpening": True},
    )
    assert res.image.shape == singleton.shape
    assert res.image.dtype == np.uint8
    assert res.intermediates is not None
    assert res.sp_mask is not None
    assert res.sp_mask.shape == base.shape
    for arr in res.intermediates.values():
        assert arr.shape == singleton.shape
        assert arr.dtype == np.uint8

    # Standalone normalize_illumination preserves dominant BGR color channel (red stamp on paper)
    _yy, xx = np.mgrid[0:128, 0:128].astype(np.float32)
    shadow = 0.45 + 0.55 * (xx / 127.0)
    paper_bgr = np.full((128, 128, 3), 240.0, dtype=np.float32)
    paper_bgr[58:68, 58:68] = [40.0, 40.0, 220.0]  # red stamp mark thinner than auto kernel (k=15)
    shadowed_bgr = np.clip(paper_bgr * shadow[:, :, None], 0.0, 255.0).astype(np.uint8)

    norm_bgr = normalize_illumination(shadowed_bgr, method="morphology_divide")
    assert norm_bgr.dtype == np.uint8
    assert norm_bgr.shape == shadowed_bgr.shape
    stamp_patch = norm_bgr[60:66, 60:66]
    # Red channel (index 2) must remain strongly dominant over B (0) and G (1)
    assert float(np.mean(stamp_patch[:, :, 2])) > float(np.mean(stamp_patch[:, :, 0])) + 80.0
    assert float(np.mean(stamp_patch[:, :, 2])) > float(np.mean(stamp_patch[:, :, 1])) + 80.0

    # Float32 standalone preservation
    shadowed_f32 = shadowed_bgr.astype(np.float32) / 255.0
    norm_f32 = normalize_illumination(shadowed_f32, method="gaussian_divide")
    assert norm_f32.dtype == np.float32
    assert norm_f32.shape == shadowed_f32.shape

