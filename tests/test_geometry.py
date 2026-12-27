from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from noise_filter_cv import AdaptiveNoiseFilterPipeline
from noise_filter_cv.pipeline import main as cli_main
from noise_filter_cv.preprocessing import (
    correct_perspective,
    deskew_document,
    detect_document_quad,
    estimate_skew_angle,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
DOC_TABLE_04_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "documents" / "doc_en_table_04.png"


def _make_text_page(h: int = 360, w: int = 480) -> np.ndarray:
    page = np.full((h, w), 248, dtype=np.uint8)
    for y in range(60, h - 50, 36):
        cv2.putText(
            page,
            "DOCUMENT TEXT LINE 1234567890",
            (48, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            18,
            2,
        )
    return page


def _skew_image(image: np.ndarray, skew_deg: float, bg_val: int = 248) -> np.ndarray:
    """Apply synthetic clockwise-downward tilt of ``+skew_deg`` degrees."""
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, -float(skew_deg), 1.0)
    border = (bg_val, bg_val, bg_val) if image.ndim == 3 and image.shape[2] == 3 else bg_val
    return cv2.warpAffine(
        image,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border,
    )


def _make_perspective_scene(
    *,
    sp_ratio: float = 0.0,
    seed: int = 42,
    bgr: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a 4-corner white paper document photographed at perspective tilt on a dark desk."""
    desk = np.full((480, 640, 3), (42, 48, 56), dtype=np.uint8)
    paper = np.full((340, 440, 3), 246, dtype=np.uint8)
    for y in range(44, 310, 36):
        cv2.putText(
            paper,
            "INVOICE ITEM #2026 TOTAL $99",
            (28, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (18, 18, 18),
            2,
        )

    src = np.array([[0, 0], [439, 0], [439, 339], [0, 339]], dtype=np.float32)
    dst = np.array([[108, 48], [556, 76], [528, 422], [68, 392]], dtype=np.float32)
    homography = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(paper, homography, (640, 480))

    mask = np.zeros((480, 640), dtype=np.uint8)
    cv2.fillPoly(mask, [dst.astype(np.int32)], 255)
    scene = desk.copy()
    scene[mask == 255] = warped[mask == 255]

    if sp_ratio > 0.0:
        rng = np.random.default_rng(seed)
        p = rng.random((480, 640))
        scene[p < sp_ratio / 2.0] = 0
        scene[(p >= sp_ratio / 2.0) & (p < sp_ratio)] = 255

    if not bgr:
        return cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY), dst
    return scene, dst


@pytest.mark.parametrize("method", ["hough", "projection", "min_area_rect", "auto"])
@pytest.mark.parametrize("true_skew", [-15.0, -12.0, -5.0, 5.0, 12.0, 15.0])
def test_deskew_document_reduces_skew_across_methods_and_angles(
    method: str, true_skew: float
) -> None:
    clean = _make_text_page()
    skewed = _skew_image(clean, true_skew)

    est = estimate_skew_angle(skewed, max_angle_deg=15.0, method=method)
    assert abs(est - true_skew) < 1.0

    deskewed, applied_angle = deskew_document(
        skewed, max_angle_deg=15.0, min_angle_deg=0.3, method=method, return_angle=True
    )
    assert abs(applied_angle - true_skew) < 1.0
    assert deskewed.dtype == np.uint8
    assert deskewed.shape == skewed.shape

    # Residual skew must be < 1.0 degree
    residual = estimate_skew_angle(deskewed, max_angle_deg=15.0, method="auto")
    assert abs(residual) < 1.0

    # Exposed corners must match paper background (~248), never dark black wedges (0)
    corner_pixels = [
        int(deskewed[2, 2]),
        int(deskewed[2, -3]),
        int(deskewed[-3, 2]),
        int(deskewed[-3, -3]),
    ]
    assert all(px >= 220 for px in corner_pixels)


def test_deskew_and_perspective_dtype_shape_invariants() -> None:
    clean_gray = _make_text_page(280, 360)
    skewed_gray = _skew_image(clean_gray, 8.0)
    skewed_bgr = cv2.merge([skewed_gray, skewed_gray, skewed_gray])
    skewed_singleton = skewed_gray[:, :, np.newaxis]
    skewed_f32 = skewed_bgr.astype(np.float32) / 255.0

    for arr in (skewed_gray, skewed_bgr, skewed_singleton, skewed_f32):
        out = deskew_document(arr)
        assert out.dtype == arr.dtype
        assert out.shape == arr.shape
        if arr.dtype == np.float32:
            assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0

    # Already horizontal document is untouched when abs(angle) < min_angle_deg
    flat_out, angle = deskew_document(clean_gray, min_angle_deg=0.5, return_angle=True)
    assert angle == 0.0
    assert np.array_equal(flat_out, clean_gray)

    # Perspective invariants across uint8 BGR, grayscale 2D, (H, W, 1), float32 [0, 1]
    scene_bgr, _ = _make_perspective_scene(bgr=True)
    scene_gray = cv2.cvtColor(scene_bgr, cv2.COLOR_BGR2GRAY)
    scene_single = scene_gray[:, :, np.newaxis]
    scene_f32 = scene_bgr.astype(np.float32) / 255.0

    for arr in (scene_bgr, scene_gray, scene_single, scene_f32):
        rectified, applied = correct_perspective(arr, return_applied=True)
        assert applied is True
        assert rectified.dtype == arr.dtype
        assert rectified.ndim == arr.ndim
        if arr.ndim == 3:
            assert rectified.shape[2] == arr.shape[2]
        # Cropped desk border reduces area relative to original 480x640 scene
        assert rectified.shape[0] < 480 and rectified.shape[1] < 640
        # Output paper interior is bright (desk borders removed)
        assert float(np.median(rectified)) > (0.8 if arr.dtype == np.float32 else 200.0)


def test_perspective_handles_sp_noise_and_safe_fallbacks() -> None:
    # S&P noisy 4-corner scene still detected cleanly thanks to medianBlur(5) guard
    noisy_scene, _ = _make_perspective_scene(sp_ratio=0.04, seed=99, bgr=True)
    quad = detect_document_quad(noisy_scene)
    assert quad is not None
    assert quad.shape == (4, 2)
    rectified, applied = correct_perspective(noisy_scene, return_applied=True)
    assert applied is True
    assert rectified.shape[0] < noisy_scene.shape[0]

    # 1. Blank page -> None / unchanged copy
    blank = np.full((200, 240, 3), 245, dtype=np.uint8)
    assert detect_document_quad(blank) is None
    out_blank, app_blank = correct_perspective(blank, return_applied=True)
    assert app_blank is False
    assert np.array_equal(out_blank, blank)

    # 2. Already-flat document -> None / unchanged copy
    flat_doc = _make_text_page(300, 400)
    assert detect_document_quad(flat_doc) is None
    out_flat, app_flat = correct_perspective(flat_doc, return_applied=True)
    assert app_flat is False
    assert np.array_equal(out_flat, flat_doc)

    # 3. Synthetic flat page with large inner bordered table on white paper -> rejected by margin guard
    page_with_table = np.full((360, 480), 250, dtype=np.uint8)
    cv2.rectangle(page_with_table, (70, 60), (410, 300), 15, 2)
    cv2.line(page_with_table, (70, 140), (410, 140), 15, 2)
    cv2.line(page_with_table, (240, 60), (240, 300), 15, 2)
    assert detect_document_quad(page_with_table) is None
    out_table, app_table = correct_perspective(page_with_table, return_applied=True)
    assert app_table is False
    assert np.array_equal(out_table, page_with_table)

    # 4. Real repo sample doc_en_table_04.png (if present) must NOT false-crop inner table
    if DOC_TABLE_04_PATH.is_file():
        real_table = cv2.imread(str(DOC_TABLE_04_PATH), cv2.IMREAD_UNCHANGED)
        assert real_table is not None
        assert detect_document_quad(real_table) is None

    # 5. Natural smooth texture without 4-corner silhouette -> unchanged
    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    natural = np.clip(120.0 + 40.0 * np.sin(xx / 18.0) * np.cos(yy / 22.0), 0, 255).astype(np.uint8)
    assert detect_document_quad(natural) is None

    # 6. Tiny <32px image -> safe fallback
    tiny = np.full((24, 28, 3), 180, dtype=np.uint8)
    assert detect_document_quad(tiny) is None
    out_tiny, app_tiny = correct_perspective(tiny, return_applied=True)
    assert app_tiny is False
    assert np.array_equal(out_tiny, tiny)


def test_geometry_input_validation() -> None:
    sample = np.full((64, 64), 200, dtype=np.uint8)
    with pytest.raises(ValueError, match="Unsupported deskew method"):
        estimate_skew_angle(sample, method="invalid")
    with pytest.raises(ValueError, match="max_angle_deg"):
        estimate_skew_angle(sample, max_angle_deg=0.0)
    with pytest.raises(ValueError, match="2D or 3D"):
        deskew_document(np.zeros((16,), dtype=np.uint8))
    with pytest.raises(ValueError, match="1 or 3 channels"):
        correct_perspective(np.zeros((64, 64, 4), dtype=np.uint8))


def test_pipeline_geometry_defaults_execution_order_and_cli(tmp_path: Path) -> None:
    pipeline = AdaptiveNoiseFilterPipeline.from_yaml(CONFIG_PATH)

    # Default config keeps perspective & deskew disabled for v0.1/v0.2 backward compatibility
    assert pipeline.pre_cfg["perspective"]["enabled"] is False
    assert pipeline.pre_cfg["deskew"]["enabled"] is False

    skewed = _skew_image(_make_text_page(), 10.0)
    res_default = pipeline.run(skewed, return_intermediates=True)
    assert "perspective_correct" not in res_default.applied_filters
    assert "deskew" not in res_default.applied_filters
    assert res_default.telemetry is not None
    assert res_default.telemetry["perspective_applied"] is False
    assert res_default.telemetry["deskew_applied"] is False
    assert res_default.telemetry["deskew_angle_deg"] == 0.0

    # Perspective rectification + deskew via step_overrides on a tilted 4-corner photo
    scene_clean, _ = _make_perspective_scene(sp_ratio=0.0, seed=77, bgr=True)
    res_geo = pipeline.run(
        scene_clean,
        return_intermediates=True,
        step_overrides={"perspective": True, "deskew": True},
    )
    assert res_geo.intermediates is not None
    assert "perspective_correct" in res_geo.applied_filters
    assert "perspective_corrected" in res_geo.intermediates
    assert res_geo.telemetry is not None
    assert res_geo.telemetry["perspective_applied"] is True
    assert res_geo.sp_mask is not None
    assert res_geo.sp_mask.shape == res_geo.intermediates["perspective_corrected"].shape[:2]

    # S&P + skew sequence ensures adaptive_median runs BEFORE deskew (no smeared impulses)
    rng = np.random.default_rng(123)
    skewed_sp = _skew_image(_make_text_page(), -9.0)
    p = rng.random(skewed_sp.shape[:2])
    skewed_sp[p < 0.03] = 0
    skewed_sp[(p >= 0.03) & (p < 0.06)] = 255
    res_amf_deskew = pipeline.run(
        skewed_sp[:, :, np.newaxis],
        return_intermediates=True,
        step_overrides={"perspective": True, "deskew": True},
    )
    assert res_amf_deskew.image.shape == (skewed_sp.shape[0], skewed_sp.shape[1], 1)
    assert res_amf_deskew.image.dtype == np.uint8
    # Flat page with white margins safely falls back from perspective crop
    assert "perspective_correct" not in res_amf_deskew.applied_filters
    assert "adaptive_median" in res_amf_deskew.applied_filters
    assert "deskew" in res_amf_deskew.applied_filters
    assert res_amf_deskew.applied_filters.index("adaptive_median") < res_amf_deskew.applied_filters.index(
        "deskew"
    )
    assert res_amf_deskew.intermediates is not None
    assert "deskewed" in res_amf_deskew.intermediates
    assert res_amf_deskew.telemetry is not None
    assert res_amf_deskew.telemetry["perspective_applied"] is False
    assert res_amf_deskew.telemetry["deskew_applied"] is True
    assert abs(res_amf_deskew.telemetry["deskew_angle_deg"] - (-9.0)) < 1.2

    # CLI --perspective and --deskew flags
    in_path = tmp_path / "skewed_scene.png"
    out_path = tmp_path / "restored.png"
    cv2.imwrite(str(in_path), scene_clean)
    rc = cli_main(
        [
            "--input",
            str(in_path),
            "--output",
            str(out_path),
            "--config",
            str(CONFIG_PATH),
            "--perspective",
            "--deskew",
        ]
    )
    assert rc == 0
    assert out_path.exists()
    out_disk = cv2.imread(str(out_path), cv2.IMREAD_UNCHANGED)
    assert out_disk is not None
    assert out_disk.shape[0] < scene_clean.shape[0]
