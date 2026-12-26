from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.utils import (
    apply_synthetic_degradation,
    crop_loupe_pair,
    decode_uploaded_image,
    discover_config_files,
    draw_roi_box,
    filter_benchmark_results,
    load_sample_catalog,
    overlay_sp_mask,
    parse_benchmark_report_json,
    render_ocr_diff_html,
    to_display_rgb,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def test_to_display_rgb_formats_and_validation() -> None:
    gray_u8 = np.array([[10, 200], [50, 120]], dtype=np.uint8)
    rgb_from_gray = to_display_rgb(gray_u8)
    assert rgb_from_gray.dtype == np.uint8
    assert rgb_from_gray.shape == (2, 2, 3)
    assert rgb_from_gray.flags["C_CONTIGUOUS"]
    assert np.array_equal(rgb_from_gray[:, :, 0], gray_u8)
    assert np.array_equal(rgb_from_gray[:, :, 2], gray_u8)

    singleton_u8 = gray_u8[:, :, np.newaxis]
    assert np.array_equal(to_display_rgb(singleton_u8), rgb_from_gray)

    # BGR -> RGB channel swap check
    bgr_u8 = np.zeros((4, 5, 3), dtype=np.uint8)
    bgr_u8[:, :, 0] = 30   # B
    bgr_u8[:, :, 1] = 120  # G
    bgr_u8[:, :, 2] = 240  # R
    rgb_from_bgr = to_display_rgb(bgr_u8)
    assert rgb_from_bgr.shape == (4, 5, 3)
    assert tuple(rgb_from_bgr[0, 0]) == (240, 120, 30)

    # float32 [0, 1] in 2D and 3D BGR
    gray_f32 = np.array([[0.0, 1.0], [0.5, 0.25]], dtype=np.float32)
    rgb_f32_2d = to_display_rgb(gray_f32)
    assert rgb_f32_2d.dtype == np.uint8
    assert rgb_f32_2d[0, 0, 0] == 0
    assert rgb_f32_2d[0, 1, 0] == 255

    bgr_f32 = bgr_u8.astype(np.float32) / 255.0
    assert np.array_equal(to_display_rgb(bgr_f32), rgb_from_bgr)

    with pytest.raises(ValueError, match="2D or 3D"):
        to_display_rgb(np.zeros((8,), dtype=np.uint8))
    with pytest.raises(ValueError, match="1 or 3 channels"):
        to_display_rgb(np.zeros((4, 4, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="non-zero"):
        to_display_rgb(np.zeros((0, 4, 3), dtype=np.uint8))


def test_overlay_sp_mask_blending_and_validation() -> None:
    bgr = np.full((10, 12, 3), 100, dtype=np.uint8)

    # None mask and empty mask return clean RGB copy without mutation
    out_none = overlay_sp_mask(bgr, None)
    assert out_none.shape == (10, 12, 3)
    assert np.all(out_none == 100)

    empty_mask = np.zeros((10, 12), dtype=bool)
    out_empty = overlay_sp_mask(bgr, empty_mask)
    assert np.all(out_empty == 100)

    mask = np.zeros((10, 12), dtype=bool)
    mask[2:4, 3:6] = True
    color = (255, 0, 128)
    alpha = 0.5
    blended = overlay_sp_mask(bgr, mask, alpha=alpha, color=color)

    expected_pixel = np.rint((1.0 - alpha) * np.array([100, 100, 100]) + alpha * np.array(color))
    assert np.array_equal(blended[2, 3], expected_pixel.astype(np.uint8))
    assert tuple(blended[0, 0]) == (100, 100, 100)

    with pytest.raises(ValueError, match="alpha"):
        overlay_sp_mask(bgr, mask, alpha=1.2)
    with pytest.raises(ValueError, match="2D with shape"):
        overlay_sp_mask(bgr, np.zeros((5, 5), dtype=bool))
    with pytest.raises(ValueError, match="2D with shape"):
        overlay_sp_mask(bgr, np.zeros((10, 12, 1), dtype=bool))


@pytest.mark.parametrize("patch_px", [32, 64, 96])
def test_crop_loupe_pair_patch_sizes_and_nearest_zoom(patch_px: int) -> None:
    before = np.zeros((160, 200, 3), dtype=np.uint8)
    after = np.zeros((160, 200, 3), dtype=np.uint8)
    before[70:90, 90:110] = (10, 20, 30)
    after[70:90, 90:110] = (200, 210, 220)

    zb, za, (x0, y0, x1, y1) = crop_loupe_pair(
        before, after, x_pct=50.0, y_pct=50.0, patch_px=patch_px, scale=4
    )
    assert (x1 - x0, y1 - y0) == (patch_px, patch_px)
    assert zb.shape == (patch_px * 4, patch_px * 4, 3)
    assert za.shape == (patch_px * 4, patch_px * 4, 3)
    assert zb.dtype == np.uint8 and za.dtype == np.uint8

    # Exact pixel values preserved by INTER_NEAREST (no interpolation bleed)
    unique_after_vals = set(np.unique(za))
    assert unique_after_vals <= {0, 200, 210, 220}


def test_crop_loupe_pair_clamping_tiny_image_and_validation() -> None:
    img = np.arange(120 * 140, dtype=np.uint8).reshape(120, 140)
    # Out-of-bounds percentages clamp cleanly to edges
    _, _, box_min = crop_loupe_pair(img, img, x_pct=-25.0, y_pct=-10.0, patch_px=64, scale=4)
    assert box_min == (0, 0, 64, 64)

    _, _, box_max = crop_loupe_pair(img, img, x_pct=150.0, y_pct=200.0, patch_px=64, scale=4)
    assert box_max == (140 - 64, 120 - 64, 140, 120)

    # Tiny image smaller than patch_px clamps safely without crash
    tiny = np.full((20, 24, 3), 180, dtype=np.uint8)
    zb, za, box_tiny = crop_loupe_pair(tiny, tiny, x_pct=50.0, y_pct=50.0, patch_px=64, scale=4)
    assert box_tiny == (0, 0, 24, 20)
    assert zb.shape == (20 * 4, 24 * 4, 3)
    assert za.shape == (20 * 4, 24 * 4, 3)

    with pytest.raises(ValueError, match="patch_px"):
        crop_loupe_pair(tiny, tiny, 50.0, 50.0, patch_px=0)
    with pytest.raises(ValueError, match="scale"):
        crop_loupe_pair(tiny, tiny, 50.0, 50.0, patch_px=16, scale=0)


def test_draw_roi_box_draws_without_mutating_input() -> None:
    img = np.full((80, 100, 3), 50, dtype=np.uint8)
    snapshot = img.copy()
    boxed = draw_roi_box(img, (10, 12, 42, 44), color=(0, 220, 255))

    assert np.array_equal(img, snapshot)
    assert boxed.dtype == np.uint8
    assert boxed.shape == (80, 100, 3)
    assert tuple(boxed[12, 10]) == (0, 220, 255)
    assert tuple(boxed[0, 0]) == (50, 50, 50)


def test_render_ocr_diff_html_escaping_and_ops() -> None:
    empty_html = render_ocr_diff_html([])
    assert "No OCR tokens detected." in empty_html

    tokens = [
        {"op": "equal", "before": "INVOICE", "after": "INVOICE"},
        {"op": "delete", "before": "<script>bad</script>", "after": ""},
        {"op": "insert", "before": "", "after": "A&B"},
        {"op": "replace", "before": "H0A", "after": "HÓA"},
    ]
    rendered = render_ocr_diff_html(tokens)
    assert "<script>" not in rendered
    assert "&lt;script&gt;bad&lt;/script&gt;" in rendered
    assert "A&amp;B" in rendered
    assert "ocr-diff-equal" in rendered
    assert "ocr-diff-delete" in rendered
    assert "ocr-diff-insert" in rendered
    assert "ocr-diff-replace" in rendered
    assert "H0A" in rendered and "HÓA" in rendered


@pytest.mark.parametrize(
    ("group", "expected_scenarios"),
    [
        (
            "all",
            {
                "salt_pepper_p=0.15",
                "gaussian_sigma=20",
                "mixed_p=0.05_sigma=10",
                "document_shadow_sigma=10",
                "document_combo_p=0.05_sigma=15",
                "document_ocr_stress_p=0.15_sigma=25",
                "burst_n=3_sigma=20",
                "document_burst_n=3_sigma=20",
            },
        ),
        ("salt_pepper", {"salt_pepper_p=0.15"}),
        ("gaussian", {"gaussian_sigma=20"}),
        ("mixed", {"mixed_p=0.05_sigma=10"}),
        (
            "shadow",
            {
                "document_shadow_sigma=10",
                "document_combo_p=0.05_sigma=15",
                "document_ocr_stress_p=0.15_sigma=25",
            },
        ),
        ("burst", {"burst_n=3_sigma=20", "document_burst_n=3_sigma=20"}),
    ],
)
def test_filter_benchmark_results_all_groups(group: str, expected_scenarios: set[str]) -> None:
    rows = [
        {"scenario": "salt_pepper_p=0.15", "method": "adaptive_auto"},
        {"scenario": "gaussian_sigma=20", "method": "adaptive_auto"},
        {"scenario": "mixed_p=0.05_sigma=10", "method": "adaptive_auto"},
        {"scenario": "document_shadow_sigma=10", "method": "adaptive_auto_v020"},
        {"scenario": "document_combo_p=0.05_sigma=15", "method": "adaptive_auto_v020"},
        {"scenario": "document_ocr_stress_p=0.15_sigma=25", "method": "adaptive_auto_v020"},
        {"scenario": "burst_n=3_sigma=20", "method": "adaptive_auto"},
        {"scenario": "document_burst_n=3_sigma=20", "method": "adaptive_auto_v020"},
    ]
    filtered = filter_benchmark_results(rows, group)
    assert {r["scenario"] for r in filtered} == expected_scenarios


def test_filter_benchmark_results_invalid_group() -> None:
    with pytest.raises(ValueError, match="Unsupported benchmark group"):
        filter_benchmark_results([], "unknown_group")


def test_decode_uploaded_image_valid_and_corrupt() -> None:
    bgr = np.full((16, 20, 3), 180, dtype=np.uint8)
    ok, png_bytes = cv2.imencode(".png", bgr)
    assert ok
    decoded = decode_uploaded_image(png_bytes.tobytes())
    assert decoded is not None and decoded.shape == (16, 20, 3)

    bgra = np.full((16, 20, 4), 200, dtype=np.uint8)
    ok_a, png_bgra = cv2.imencode(".png", bgra)
    assert ok_a
    decoded_bgra = decode_uploaded_image(png_bgra.tobytes())
    assert decoded_bgra is not None and decoded_bgra.shape == (16, 20, 3)

    assert decode_uploaded_image(b"") is None
    assert decode_uploaded_image(b"not-a-valid-png-payload") is None


def test_parse_benchmark_report_json_valid_and_invalid() -> None:
    valid_payload = {"schema_version": "0.2.0", "results": [{"scenario": "s", "method": "m"}]}
    parsed, err = parse_benchmark_report_json(json.dumps(valid_payload))
    assert err is None and parsed == valid_payload

    parsed_b, err_b = parse_benchmark_report_json(json.dumps(valid_payload).encode("utf-8"))
    assert err_b is None and parsed_b == valid_payload

    assert parse_benchmark_report_json(b"\xff\xfe\x00")[0] is None
    assert parse_benchmark_report_json("{bad json")[0] is None
    assert parse_benchmark_report_json("[1, 2, 3]")[0] is None
    assert parse_benchmark_report_json(json.dumps({"schema_version": "0.2.0"}))[0] is None
    assert parse_benchmark_report_json(json.dumps({"results": "not-a-list"}))[0] is None


def test_load_sample_catalog_degradation_and_config_discovery(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    doc_dir = tmp_path / "docs"
    catalog = load_sample_catalog(raw_dir=raw_dir, doc_dir=doc_dir)
    doc_items = [item for item in catalog if item["category"] == "document"]
    nat_items = [item for item in catalog if item["category"] == "natural"]
    assert len(doc_items) == 8
    assert len(nat_items) == 4
    assert all(item["ground_truth"] for item in doc_items)

    clean = np.full((64, 64, 3), 230, dtype=np.uint8)
    d1 = apply_synthetic_degradation(
        clean, sp_ratio=0.05, gaussian_sigma=15.0, shadow_mode="diagonal", seed=42
    )
    d2 = apply_synthetic_degradation(
        clean, sp_ratio=0.05, gaussian_sigma=15.0, shadow_mode="diagonal", seed=42
    )
    assert np.array_equal(d1, d2)
    assert d1.shape == clean.shape and d1.dtype == clean.dtype
    assert not np.array_equal(d1, clean)

    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    (cfg_dir / "custom.yaml").write_text("{}\n", encoding="utf-8")
    (cfg_dir / "default.yaml").write_text("{}\n", encoding="utf-8")
    discovered = discover_config_files(cfg_dir)
    assert discovered[0].endswith("default.yaml")
    assert len(discovered) == 2
    assert discover_config_files(tmp_path / "missing_dir") == ["configs/default.yaml"]


def _collect_imported_roots(tree: ast.AST, *, top_level_only: bool = False) -> set[str]:
    roots: set[str] = set()
    nodes = tree.body if (top_level_only and isinstance(tree, ast.Module)) else ast.walk(tree)
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_dependency_and_import_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    # 1. Pure-Python app/__init__.py and app/utils.py must NOT import streamlit or plotly
    for rel_path in ("app/__init__.py", "app/utils.py"):
        tree = ast.parse((_REPO_ROOT / rel_path).read_text(encoding="utf-8"))
        imported = _collect_imported_roots(tree, top_level_only=False)
        assert "streamlit" not in imported
        assert "plotly" not in imported

    # 2. Core library src/noise_filter_cv/ must have zero imports of app/streamlit/plotly,
    #    and zero top-level imports of rapidocr_onnxruntime.
    for py_file in (_REPO_ROOT / "src" / "noise_filter_cv").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        all_imported = _collect_imported_roots(tree, top_level_only=False)
        top_imported = _collect_imported_roots(tree, top_level_only=True)
        assert "app" not in all_imported, f"Forbidden app import in {py_file}"
        assert "streamlit" not in all_imported, f"Forbidden streamlit import in {py_file}"
        assert "plotly" not in all_imported, f"Forbidden plotly import in {py_file}"
        assert "rapidocr_onnxruntime" not in top_imported, (
            f"Top-level rapidocr_onnxruntime import in {py_file}"
        )

    # 3. Runtime import check with streamlit & plotly explicitly blocked
    monkeypatch.setitem(sys.modules, "streamlit", None)
    monkeypatch.setitem(sys.modules, "plotly", None)
    import app
    import app.utils

    importlib.reload(app)
    importlib.reload(app.utils)
