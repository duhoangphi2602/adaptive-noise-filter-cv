from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.utils import (
    apply_synthetic_degradation,
    build_split_comparison_html,
    compose_split_comparison,
    compute_roi_stroke_energy,
    crop_loupe_pair,
    decode_uploaded_image,
    default_loupe_zoom,
    discover_config_files,
    draw_roi_box,
    estimate_uneven_illumination,
    explain_pipeline_stages,
    filter_benchmark_results,
    find_bottom_text_roi,
    find_paper_background_roi,
    find_text_focus_roi,
    find_top_text_roi,
    format_benchmark_value,
    get_burst_presets,
    get_loupe_patch_options,
    get_studio_presets,
    is_blank_roi,
    load_sample_catalog,
    overlay_sp_mask,
    parse_benchmark_report_json,
    render_ocr_diff_html,
    resolve_studio_step_overrides,
    summarize_benchmark_takeaways,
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
    # WCAG 2.2 non-color-only cues
    assert 'data-op="equal"' in rendered
    assert 'data-op="delete"' in rendered
    assert 'data-op="insert"' in rendered
    assert 'data-op="replace"' in rendered
    assert "\u2212" in rendered
    assert 'aria-label="removed"' in rendered
    assert "+" in rendered
    assert 'aria-label="added"' in rendered
    assert 'title="Replaced token"' in rendered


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


def _make_text_corner_document(h: int = 240, w: int = 320) -> np.ndarray:
    """Create a synthetic white document with dense text strokes in top-left only."""
    doc = np.full((h, w, 3), 248, dtype=np.uint8)
    cv2.putText(doc, "INVOICE #42", (18, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (15, 15, 15), 2)
    cv2.putText(doc, "TOTAL $99.00", (18, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
    return doc


def test_find_text_focus_roi_text_noisy_blank_tiny_and_validation() -> None:
    doc = _make_text_corner_document()
    x_pct, y_pct = find_text_focus_roi(doc, patch_px=64)
    assert 0 <= x_pct <= 45
    assert 0 <= y_pct <= 45
    assert (x_pct, y_pct) != (50, 50)

    # S&P impulses should be suppressed by median guard so ROI still locks onto text
    noisy_doc = apply_synthetic_degradation(doc, sp_ratio=0.08, seed=42)
    nx_pct, ny_pct = find_text_focus_roi(noisy_doc, patch_px=64)
    assert 0 <= nx_pct <= 45
    assert 0 <= ny_pct <= 45

    # Uniform / blank image falls back to center (50, 50)
    blank = np.full((160, 200, 3), 250, dtype=np.uint8)
    assert find_text_focus_roi(blank, patch_px=64) == (50, 50)

    # Tiny image smaller than patch_px does not crash and stays in [0, 100]
    tiny = np.full((20, 24, 3), 240, dtype=np.uint8)
    tiny[5:12, 4:14] = 20
    tx, ty = find_text_focus_roi(tiny, patch_px=64)
    assert 0 <= tx <= 100 and 0 <= ty <= 100

    with pytest.raises(ValueError, match="patch_px"):
        find_text_focus_roi(doc, patch_px=0)


def _make_top_bottom_text_document(h: int = 360, w: int = 320) -> np.ndarray:
    """Create a synthetic document with top text, bottom text, and bright flat paper middle."""
    doc = np.full((h, w, 3), 248, dtype=np.uint8)
    # Dark outer border strip on left edge to ensure paper finder avoids dark edges
    doc[:, :8] = 40
    # Top band text
    cv2.putText(doc, "TOP HEADER", (36, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 15, 15), 2)
    cv2.putText(doc, "DATE 2026", (36, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
    # Bottom band text
    cv2.putText(doc, "BOTTOM TOTAL", (40, h - 55), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (15, 15, 15), 2)
    cv2.putText(doc, "PAID $199", (40, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
    return doc


def test_r1_loupe_patch_options_and_default_zoom() -> None:
    assert get_loupe_patch_options((400, 500, 3)) == [32, 64, 96, 128, 192, 256]
    assert get_loupe_patch_options((150, 220)) == [32, 64, 96, 128]
    assert get_loupe_patch_options((70, 90, 3)) == [32, 64]
    assert get_loupe_patch_options((20, 24, 3)) == [20]

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        get_loupe_patch_options((100,))

    assert default_loupe_zoom(32) == 4
    assert default_loupe_zoom(64) == 4
    assert default_loupe_zoom(96) == 4
    assert default_loupe_zoom(128) == 2
    assert default_loupe_zoom(192) == 2
    assert default_loupe_zoom(256) == 2


def test_r1_content_aware_rois_and_blank_roi_detection() -> None:
    doc = _make_top_bottom_text_document()

    top_x, top_y = find_top_text_roi(doc, patch_px=64)
    assert 0 <= top_x <= 100 and 0 <= top_y <= 45
    _, _, top_box = crop_loupe_pair(doc, doc, top_x, top_y, patch_px=64, scale=2)
    assert not is_blank_roi(doc, top_box)

    bot_x, bot_y = find_bottom_text_roi(doc, patch_px=64)
    assert 0 <= bot_x <= 100 and 55 <= bot_y <= 100
    _, _, bot_box = crop_loupe_pair(doc, doc, bot_x, bot_y, patch_px=64, scale=2)
    assert not is_blank_roi(doc, bot_box)

    paper_x, paper_y = find_paper_background_roi(doc, patch_px=64)
    _, _, paper_box = crop_loupe_pair(doc, doc, paper_x, paper_y, patch_px=64, scale=2)
    assert is_blank_roi(doc, paper_box)
    assert compute_roi_stroke_energy(doc, paper_box) < 12.0
    assert compute_roi_stroke_energy(doc, top_box) > compute_roi_stroke_energy(doc, paper_box)

    # Top-only document: bottom search safely falls back to top text
    top_only = _make_text_corner_document()
    fb_x, fb_y = find_bottom_text_roi(top_only, patch_px=64)
    assert (fb_x, fb_y) == find_text_focus_roi(top_only, patch_px=64)

    # Multi-line top-heavy invoice (like doc_en_invoice_01.png): text in y=40..260 on 560x840
    invoice = np.full((560, 840, 3), 250, dtype=np.uint8)
    for idx, y in enumerate(range(56, 260, 34)):
        cv2.putText(
            invoice,
            f"LINE {idx + 1}: TOTAL $125.00",
            (48, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (18, 18, 18),
            2,
        )
    inv_x, inv_y = find_bottom_text_roi(invoice, patch_px=128)
    assert 0 <= inv_x <= 100 and inv_y < 52
    _, _, inv_box = crop_loupe_pair(invoice, invoice, inv_x, inv_y, patch_px=128, scale=2)
    assert not is_blank_roi(invoice, inv_box)

    # Constant image paper fallback
    constant = np.full((120, 140, 3), 245, dtype=np.uint8)
    assert find_paper_background_roi(constant, patch_px=64) == (50, 50)
    assert compute_roi_stroke_energy(constant, (0, 0, 0, 0)) == 0.0

    with pytest.raises(ValueError, match="patch_px"):
        find_top_text_roi(doc, patch_px=0)
    with pytest.raises(ValueError, match="patch_px"):
        find_bottom_text_roi(doc, patch_px=0)
    with pytest.raises(ValueError, match="patch_px"):
        find_paper_background_roi(doc, patch_px=0)


def test_r1_split_comparison_compose_and_html() -> None:
    before = np.full((80, 100, 3), 40, dtype=np.uint8)
    after = np.full((80, 100, 3), 220, dtype=np.uint8)

    comp = compose_split_comparison(before, after, split_pct=50.0, divider_color=(0, 220, 255))
    assert comp.shape == (80, 100, 3)
    assert comp.dtype == np.uint8
    assert tuple(comp[10, 10]) == (40, 40, 40)
    assert tuple(comp[10, 80]) == (220, 220, 220)
    assert tuple(comp[10, 50]) == (0, 220, 255)

    # Different input dimensions resize cleanly to match after
    larger_before = np.full((120, 150, 3), 60, dtype=np.uint8)
    comp_diff = compose_split_comparison(larger_before, after, split_pct=25.0)
    assert comp_diff.shape == after.shape
    assert tuple(comp_diff[10, 5]) == (60, 60, 60)
    assert tuple(comp_diff[10, 75]) == (220, 220, 220)

    # HTML escaping & self-contained markup (no external CDNs/scripts)
    html_str = build_split_comparison_html(
        before,
        after,
        before_label='<script>alert("x")</script>',
        after_label="Restored & Clean",
        initial_split_pct=40.0,
    )
    assert "<script>alert" not in html_str
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt;" in html_str
    assert "Restored &amp; Clean" in html_str
    assert "data:image/png;base64," in html_str
    assert 'type="range"' not in html_str
    assert "split-controls" not in html_str
    assert "split-range" not in html_str
    assert 'role="slider"' in html_str
    assert "clip-path:" in html_str
    assert "https://" not in html_str and "http://" not in html_str


@pytest.mark.parametrize("shadow_mode", ["diagonal", "radial"])
def test_estimate_uneven_illumination_shadows_sp_guard_and_edges(shadow_mode: str) -> None:
    clean_doc = _make_text_corner_document(160, 200)
    assert estimate_uneven_illumination(clean_doc, is_document=True) is False

    shadowed = apply_synthetic_degradation(clean_doc, shadow_mode=shadow_mode, seed=42)
    assert estimate_uneven_illumination(shadowed, is_document=True) is True
    assert estimate_uneven_illumination(shadowed, is_document=False) is False

    # Heavy S&P (p=0.25) + shadow still triggers True thanks to median guard
    heavy_sp_shadow = apply_synthetic_degradation(
        clean_doc, sp_ratio=0.25, shadow_mode=shadow_mode, seed=42
    )
    assert estimate_uneven_illumination(heavy_sp_shadow, is_document=True) is True

    # Uniform dark document (median p90 < 0.72) triggers True; tiny (3, 3) image is safe
    dark_doc = np.full((64, 64, 3), 120, dtype=np.uint8)
    assert estimate_uneven_illumination(dark_doc, is_document=True) is True

    tiny_3x3 = np.full((3, 3, 3), 240, dtype=np.uint8)
    assert estimate_uneven_illumination(tiny_3x3, is_document=True) is False


def test_get_studio_and_burst_presets_exact_keys_and_fields() -> None:
    studio = get_studio_presets()
    assert set(studio.keys()) == {
        "Demo: Mixed Noise + Shadow",
        "Demo: Heavy S&P + Gaussian",
        "Demo: Low-Light Receipt",
        "Clean Document (Auto-Skip)",
        "Custom",
    }
    required_studio = {
        "sample_prefix",
        "sp_ratio",
        "gauss_sigma",
        "shadow_mode",
        "seed",
        "auto_restore",
        "gaussian_mode",
        "clahe_mode",
        "steps",
    }
    for name, cfg in studio.items():
        if name == "Custom":
            assert cfg == {"custom": True}
        else:
            assert required_studio <= set(cfg.keys())
    clean_cfg = studio["Clean Document (Auto-Skip)"]
    assert clean_cfg["sp_ratio"] == 0.0
    assert clean_cfg["gauss_sigma"] == 0.0
    assert clean_cfg["shadow_mode"] == "off"

    burst = get_burst_presets()
    assert set(burst.keys()) == {
        "Hand-Held Dark Receipt (5 Frames)",
        "Heavy Shake + Low Light (7 Frames)",
        "Fallback Demo (<3 Frames)",
        "Custom",
    }
    required_burst = {
        "num_frames",
        "sigma",
        "max_shift_px",
        "brightness_scale",
        "seed",
        "illumination",
        "clahe_mode",
    }
    for name, cfg in burst.items():
        if name == "Custom":
            assert cfg == {"custom": True}
        else:
            assert required_burst <= set(cfg.keys())
    assert burst["Fallback Demo (<3 Frames)"]["num_frames"] == 2


def test_resolve_studio_step_overrides_modes_and_validation() -> None:
    auto_modes = {
        "adaptive_median": "Auto",
        "gaussian": "Auto",
        "illumination": "Auto",
        "clahe": "Auto",
        "sharpening": "Auto",
    }
    assert resolve_studio_step_overrides(auto_modes, uneven_illum=True) == {"illumination": True}
    assert resolve_studio_step_overrides(auto_modes, uneven_illum=False) == {"illumination": False}

    force_modes = {step: "Force On" for step in auto_modes}
    assert resolve_studio_step_overrides(force_modes, uneven_illum=False) == {
        step: True for step in auto_modes
    }

    off_modes = {step: "Off" for step in auto_modes}
    assert resolve_studio_step_overrides(off_modes, uneven_illum=True) == {
        step: False for step in auto_modes
    }

    with pytest.raises(ValueError, match="Unknown studio step"):
        resolve_studio_step_overrides({"bogus_step": "Auto"}, uneven_illum=False)

    with pytest.raises(ValueError, match="Unsupported mode"):
        resolve_studio_step_overrides({"gaussian": "Always"}, uneven_illum=False)


def test_explain_pipeline_stages_clean_mixed_and_burst() -> None:
    clean_res = SimpleNamespace(
        detected_noises=[],
        sigma_estimate=0.4,
        applied_filters=[],
        telemetry={"clahe_mode": "auto"},
        sp_mask=None,
    )
    clean_stages = explain_pipeline_stages(clean_res)
    assert len(clean_stages) == 5
    assert all(stage["status"] == "Skipped" for stage in clean_stages)

    sp_mask = np.zeros((10, 10), dtype=bool)
    sp_mask[0, :3] = True
    mixed_res = SimpleNamespace(
        detected_noises=["salt_pepper", "gaussian"],
        sigma_estimate=16.5,
        applied_filters=[
            "adaptive_median",
            "nlm",
            "illumination_normalize",
            "clahe",
            "sharpen_unsharp",
        ],
        telemetry={
            "illumination_applied": True,
            "clahe_mode": "auto",
            "clahe_triggered": True,
            "clahe_reason": "low contrast",
        },
        sp_mask=sp_mask,
    )
    mixed_stages = explain_pipeline_stages(mixed_res)
    assert [s["stage"] for s in mixed_stages] == [
        "Adaptive Median (M1)",
        "Gaussian Denoiser",
        "Illumination Norm (M2)",
        "CLAHE Contrast (M3)",
        "Unsharp Sharpening",
    ]
    assert all(s["status"] == "Ran" for s in mixed_stages)
    assert "3 px flagged" in mixed_stages[0]["detail"]
    assert "nlm" in mixed_stages[1]["detail"]
    assert "low contrast" in mixed_stages[3]["detail"]

    burst_res = SimpleNamespace(
        detected_noises=["burst"],
        sigma_estimate=4.2,
        applied_filters=["burst_orb_homography", "wiener"],
        telemetry={"burst_method": "orb_homography", "clahe_mode": "off"},
        sp_mask=None,
    )
    burst_stages = explain_pipeline_stages(burst_res)
    assert burst_stages[0]["stage"] == "Burst Alignment"
    assert burst_stages[0]["status"] == "Ran"
    assert "orb_homography" in burst_stages[0]["detail"]

    fallback_res = SimpleNamespace(
        detected_noises=["burst"],
        sigma_estimate=10.0,
        applied_filters=["burst_fallback_single_frame", "wiener"],
        telemetry={"clahe_mode": "auto"},
        sp_mask=None,
    )
    fb_stages = explain_pipeline_stages(fallback_res)
    assert fb_stages[0]["stage"] == "Burst Alignment"
    assert fb_stages[0]["status"] == "Skipped"
    assert "< 3 frames" in fb_stages[0]["detail"]


def test_summarize_benchmark_takeaways_bundled_and_partial() -> None:
    bundled_path = _REPO_ROOT / "app" / "assets" / "sample_benchmark_report.json"
    payload = json.loads(bundled_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "0.2.0"

    takeaways = summarize_benchmark_takeaways(
        payload["results"], payload.get("ocr_by_language")
    )
    assert takeaways["total_rows"] == len(payload["results"])
    assert takeaways["total_scenarios"] > 0
    assert takeaways["best_psnr_method"] is not None
    assert takeaways["best_psnr_gain_db"] is not None and takeaways["best_psnr_gain_db"] > 0.0
    assert takeaways["best_en_cer_method"] is not None
    assert takeaways["best_en_cer_drop"] is not None and takeaways["best_en_cer_drop"] > 0.0
    assert (
        takeaways["burst_vs_single_psnr_gain_db"] is not None
        and takeaways["burst_vs_single_psnr_gain_db"] > 0.0
    )

    # Partial payloads missing no_filter, burst, or OCR must return None cleanly
    partial = summarize_benchmark_takeaways(
        [{"scenario": "gaussian_sigma=10", "method": "adaptive_auto", "mean_psnr_db": 31.2}],
        ocr_by_language={"en": {"summary_by_method": {"adaptive_auto": {"mean_cer": 0.02}}}},
    )
    assert partial["best_psnr_method"] is None
    assert partial["best_psnr_gain_db"] is None
    assert partial["best_en_cer_method"] is None
    assert partial["best_en_cer_drop"] is None
    assert partial["burst_vs_single_psnr_gain_db"] is None
    assert partial["total_scenarios"] == 1
    assert partial["total_rows"] == 1

    empty = summarize_benchmark_takeaways([], ocr_by_language=None)
    assert empty["total_rows"] == 0 and empty["total_scenarios"] == 0
    assert empty["best_psnr_method"] is None


@pytest.mark.parametrize(
    ("value", "decimals", "expected"),
    [
        (None, 2, "\u2014"),
        (float("nan"), 2, "\u2014"),
        (float("inf"), 2, "\u2014"),
        (float("-inf"), 2, "\u2014"),
        (True, 2, "\u2014"),
        (False, 2, "\u2014"),
        ("not-a-number", 2, "\u2014"),
        (12, 0, "12"),
        (3.14159, 2, "3.14"),
        (0.0567, 3, "0.057"),
    ],
)
def test_format_benchmark_value(value: object, decimals: int, expected: str) -> None:
    assert format_benchmark_value(value, decimals=decimals) == expected


def test_format_benchmark_value_invalid_decimals() -> None:
    with pytest.raises(ValueError, match="decimals"):
        format_benchmark_value(1.5, decimals=-1)


def test_export_utils_import_isolation() -> None:
    """app/export_utils.py must not import streamlit, plotly, docx, or openpyxl at top level."""
    export_path = Path(__file__).resolve().parents[1] / "app" / "export_utils.py"
    tree = ast.parse(export_path.read_text(encoding="utf-8"), filename=str(export_path))
    forbidden = {"streamlit", "plotly", "docx", "openpyxl"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            assert node.module.split(".")[0] not in forbidden


def test_export_utils_image_markdown_csv_json() -> None:
    import json

    from app.export_utils import (
        build_benchmark_csv_bytes,
        build_benchmark_json_bytes,
        build_ocr_markdown_report,
        encode_image_jpg,
        encode_image_pdf,
        encode_image_png,
    )

    img = np.full((64, 80, 3), 230, dtype=np.uint8)
    img[16:40, 20:60] = (20, 40, 200)

    png_bytes = encode_image_png(img)
    jpg_bytes = encode_image_jpg(img, quality=90)
    pdf_bytes = encode_image_pdf(img, resolution=150.0)
    assert png_bytes.startswith(b"\x89PNG")
    assert jpg_bytes.startswith(b"\xff\xd8\xff")
    assert pdf_bytes.startswith(b"%PDF")

    md = build_ocr_markdown_report(
        title="Studio OCR Test",
        after_text="INVOICE TOTAL $125.00",
        before_text="INV0ICE T0TAL $125.00",
        before_conf=0.72,
        after_conf=0.96,
        cer_before=0.10,
        cer_after=0.01,
        wer_before=0.20,
        wer_after=0.02,
        detected_noises=["salt_pepper", "gaussian"],
        applied_filters=["adaptive_median", "nlm"],
        latency_ms=42.5,
    )
    assert "# Studio OCR Test" in md
    assert "INVOICE TOTAL $125.00" in md
    assert "0.720 -> 0.960" in md
    assert "0.100 -> 0.010" in md
    assert "adaptive_median -> nlm" in md

    sample_report = {
        "schema_version": "0.2.0",
        "seed": 42,
        "quick": True,
        "ocr_engine": "rapidocr-onnxruntime==1.4.4",
        "eval_images": ["chelsea_bgr.png"],
        "eval_document_images": ["doc_en_invoice_01.png"],
        "results": [
            {"scenario": "document_shadow_sigma=10", "method": "no_filter", "mean_psnr_db": 9.3},
            {
                "scenario": "document_shadow_sigma=10",
                "method": "adaptive_auto_v020",
                "mean_psnr_db": 21.5,
            },
        ],
    }
    csv_bytes = build_benchmark_csv_bytes(sample_report["results"])
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    csv_text = csv_bytes.decode("utf-8-sig")
    assert "scenario,method,mean_psnr_db" in csv_text
    assert "adaptive_auto_v020" in csv_text
    assert build_benchmark_csv_bytes([]) == b"\xef\xbb\xbf"

    json_bytes = build_benchmark_json_bytes(sample_report)
    assert json.loads(json_bytes.decode("utf-8")) == sample_report


def test_export_utils_docx_and_excel() -> None:
    import io

    docx = pytest.importorskip("docx")
    openpyxl = pytest.importorskip("openpyxl")

    from app.export_utils import build_benchmark_excel_bytes, build_ocr_docx_bytes

    img = np.full((64, 80, 3), 240, dtype=np.uint8)
    docx_bytes = build_ocr_docx_bytes(
        title="DOCX Export Test",
        after_text="TOTAL $125.00",
        before_text="T0TAL $125.00",
        before_conf=0.70,
        after_conf=0.95,
        cer_before=0.12,
        cer_after=0.00,
        detected_noises=["gaussian"],
        applied_filters=["bilateral"],
        latency_ms=18.2,
        restored_image=img,
    )
    doc = docx.Document(io.BytesIO(docx_bytes))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "DOCX Export Test" in full_text
    assert "TOTAL $125.00" in full_text
    assert len(doc.tables) == 1
    assert len(doc.inline_shapes) == 1

    report = {
        "schema_version": "0.2.0",
        "seed": 42,
        "quick": False,
        "ocr_engine": "rapidocr-onnxruntime==1.4.4",
        "eval_images": ["chelsea_bgr.png"],
        "eval_document_images": ["doc_en_invoice_01.png"],
        "results": [
            {"scenario": "document_shadow_sigma=10", "method": "no_filter", "mean_psnr_db": 9.3},
            {
                "scenario": "document_shadow_sigma=10",
                "method": "adaptive_auto_v020",
                "mean_psnr_db": 21.5,
            },
        ],
        "ocr_by_language": {
            "en": {
                "documents": ["doc_en_invoice_01.png"],
                "summary_by_method": {
                    "adaptive_auto_v020": {
                        "count": 1,
                        "mean_cer": 0.0183,
                        "mean_wer": 0.1443,
                        "mean_ocr_confidence": 0.9835,
                    }
                },
            }
        },
    }
    xlsx_bytes = build_benchmark_excel_bytes(report)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["Summary", "Full_Results", "OCR_By_Language"]
    assert wb["Summary"]["B2"].value == "0.2.0"
    assert wb["Full_Results"]["A2"].value == "document_shadow_sigma=10"
    assert wb["OCR_By_Language"]["A2"].value == "en"


def test_r3_studio_steps_and_conditional_explain_pipeline_stages() -> None:
    auto_modes = {
        "perspective": "Auto",
        "deskew": "Auto",
        "adaptive_median": "Auto",
        "gaussian": "Auto",
        "illumination": "Auto",
        "clahe": "Auto",
        "sharpening": "Auto",
    }
    assert resolve_studio_step_overrides(auto_modes, uneven_illum=False) == {
        "illumination": False
    }
    force_modes = {**auto_modes, "perspective": "Force On", "deskew": "Force On"}
    assert resolve_studio_step_overrides(force_modes, uneven_illum=False) == {
        "perspective": True,
        "deskew": True,
        "illumination": False,
    }
    off_modes = {**auto_modes, "perspective": "Off", "deskew": "Off"}
    assert resolve_studio_step_overrides(off_modes, uneven_illum=False) == {
        "perspective": False,
        "deskew": False,
        "illumination": False,
    }

    # Conditional geometry stages ran
    geo_ran = SimpleNamespace(
        detected_noises=["salt_pepper"],
        sigma_estimate=2.5,
        applied_filters=["perspective_correct", "adaptive_median", "deskew"],
        telemetry={
            "perspective_applied": True,
            "deskew_applied": True,
            "deskew_angle_deg": -7.5,
            "clahe_mode": "auto",
            "step_overrides": {"perspective": True, "deskew": True},
        },
        sp_mask=None,
    )
    stages = explain_pipeline_stages(geo_ran)
    names = [s["stage"] for s in stages]
    assert names == [
        "Perspective Correction",
        "Adaptive Median (M1)",
        "Document Deskew",
        "Gaussian Denoiser",
        "Illumination Norm (M2)",
        "CLAHE Contrast (M3)",
        "Unsharp Sharpening",
    ]
    assert stages[0]["status"] == "Ran"
    assert stages[2]["status"] == "Ran"
    assert "-7.50°" in stages[2]["detail"]

    # Conditional geometry stages forced on but skipped (no quad / flat angle)
    geo_skipped = SimpleNamespace(
        detected_noises=[],
        sigma_estimate=0.5,
        applied_filters=[],
        telemetry={
            "perspective_applied": False,
            "deskew_applied": False,
            "deskew_angle_deg": 0.0,
            "clahe_mode": "auto",
            "step_overrides": {"perspective": True, "deskew": True},
        },
        sp_mask=None,
    )
    skipped_stages = explain_pipeline_stages(geo_skipped)
    assert skipped_stages[0]["stage"] == "Perspective Correction"
    assert skipped_stages[0]["status"] == "Skipped"
    assert "4-corner" in skipped_stages[0]["detail"]
    assert skipped_stages[2]["stage"] == "Document Deskew"
    assert skipped_stages[2]["status"] == "Skipped"
    assert "threshold" in skipped_stages[2]["detail"]

