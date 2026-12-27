from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

st = pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

import app.components.ocr_diff as ocr_diff_mod
import app.state as state_mod
import app.tabs.benchmark_viewer as bench_tab_mod
import app.tabs.burst_lab as burst_lab_mod
import app.tabs.studio_xray as studio_xray_mod
from app.state import get_pipeline, run_quick_inapp_benchmark
from app.utils import find_text_focus_roi
from noise_filter_cv import AdaptiveNoiseFilterPipeline

_APP_MAIN = Path(__file__).resolve().parents[1] / "app" / "main.py"


class _FakeOcrEvaluator:
    """Fast deterministic OCR evaluator for multi-step Streamlit AppTest interactions."""

    def run_ocr(self, image: np.ndarray) -> tuple[str, float, list[dict[str, Any]]]:
        mean_val = float(np.mean(image))
        if mean_val < 180.0:
            text = "INVOICE 2026 BAD"
            conf = 0.72
        else:
            text = "INVOICE 2026 TOTAL"
            conf = 0.96
        boxes = [
            {"text": text, "confidence": conf, "polygon": [[0, 0], [50, 0], [50, 20], [0, 20]]}
        ]
        return text, conf, boxes


def _png_bytes(shape: tuple[int, int, int] = (80, 100, 3), fill: int = 235) -> bytes:
    img = np.full(shape, fill, dtype=np.uint8)
    cv2.putText(
        img, "DOC 42", (8, min(shape[0] - 8, 48)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2
    )
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def _find_caption(block: Any, needle: str) -> str:
    for cap in block.caption:
        if needle in cap.value:
            return str(cap.value)
    raise AssertionError(f"Expected caption containing {needle!r}, got {[c.value for c in block.caption]}")


def test_app_initial_load_smoke_and_cached_config_immutability() -> None:
    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()

    assert len(at.exception) == 0
    assert len(at.tabs) == 3

    # Tab 1: Default Demo preset + Hero images + X-Ray metrics & telemetry
    assert at.selectbox(key="studio_preset").value == "Demo: Mixed Noise + Shadow"
    t0_metrics = {m.label: m.value for m in at.tabs[0].metric}
    assert "Detected Noises" in t0_metrics
    assert "salt_pepper" in t0_metrics["Detected Noises"]
    assert "gaussian" in t0_metrics["Detected Noises"]
    assert "Estimated Sigma" in t0_metrics
    assert "Latency" in t0_metrics
    assert int(t0_metrics["Filters Run"]) > 0
    assert len(at.tabs[0].json) >= 1
    t0_captions = [cap for img in at.tabs[0].image for cap in img.captions]
    assert any("Before (Input)" in c for c in t0_captions)
    assert any("After (Restored)" in c for c in t0_captions)

    # Tab 2: Default Burst preset + metrics
    assert at.selectbox(key="burst_preset").value == "Hand-Held Dark Receipt (5 Frames)"
    t1_metrics = {m.label: m.value for m in at.tabs[1].metric}
    assert t1_metrics["Frames"] == "5"
    assert t1_metrics["Burst Alignment Method"].startswith("burst_")

    # Tab 3: Benchmark Viewer (uses local or bundled v0.2.0 report)
    t2_metrics = {m.label: m.value for m in at.tabs[2].metric}
    assert t2_metrics["Schema Version"] == "0.2.0"

    # Cached pipeline config must never be mutated in-place by UI clahe.mode="auto"
    cached_pipeline = get_pipeline("configs/default.yaml")
    assert cached_pipeline.config["postprocessing"]["clahe"]["mode"] == "off"


def test_tab1_presets_clean_auto_skip_and_auto_restore_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    # Clean Document (Auto-Skip) preset must not degrade clean pages
    at.selectbox(key="studio_preset").select("Clean Document (Auto-Skip)")
    at.run()
    assert len(at.exception) == 0
    t0_clean = {m.label: m.value for m in at.tabs[0].metric}
    assert t0_clean["Detected Noises"] == "clean"
    assert t0_clean["Filters Run"] == "0"
    assert "`none`" in _find_caption(at.tabs[0], "Applied Filter Order:")
    assert any("input preserved untouched" in info.value for info in at.tabs[0].info)

    # Switch back to Mixed Noise + Shadow, then edit slider -> switches to "Custom"
    at.selectbox(key="studio_preset").select("Demo: Mixed Noise + Shadow")
    at.run()
    assert int({m.label: m.value for m in at.tabs[0].metric}["Filters Run"]) > 0

    at.slider(key="studio_sp_ratio").set_value(0.11)
    at.run()
    assert len(at.exception) == 0
    assert at.selectbox(key="studio_preset").value == "Custom"

    # Reset to Preset restores built-in preset values
    at.button(key="studio_reset_preset").click()
    at.run()
    assert len(at.exception) == 0
    assert at.selectbox(key="studio_preset").value == "Demo: Mixed Noise + Shadow"
    assert at.slider(key="studio_sp_ratio").value == pytest.approx(0.05)

    # Toggle Auto-Restore OFF -> all 5 studio_step_* become "Off", Filters Run == "0"
    at.toggle(key="studio_auto_restore").set_value(False)
    at.run()
    assert len(at.exception) == 0
    for step in ("adaptive_median", "gaussian", "illumination", "clahe", "sharpening"):
        assert at.selectbox(key=f"studio_step_{step}").value == "Off"
    t0_off = {m.label: m.value for m in at.tabs[0].metric}
    assert t0_off["Filters Run"] == "0"
    assert "`none`" in _find_caption(at.tabs[0], "Applied Filter Order:")
    assert any("Manual / Bypass mode active" in info.value for info in at.tabs[0].info)

    # Toggle Auto-Restore back ON -> restores "Auto" steps & "auto" modes
    at.toggle(key="studio_auto_restore").set_value(True)
    at.run()
    assert len(at.exception) == 0
    assert at.selectbox(key="studio_gaussian_mode").value == "auto"
    assert at.selectbox(key="studio_clahe_mode").value == "auto"
    for step in ("adaptive_median", "gaussian", "illumination", "clahe", "sharpening"):
        assert at.selectbox(key=f"studio_step_{step}").value == "Auto"
    assert int({m.label: m.value for m in at.tabs[0].metric}["Filters Run"]) > 0


def test_tab1_studio_xray_degradation_overrides_modes_loupe_and_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    # Synthetic degradation: S&P + Gaussian + diagonal shadow + Hero/X-Ray S&P overlay
    at.slider(key="studio_sp_ratio").set_value(0.08)
    at.slider(key="studio_gauss_sigma").set_value(18.0)
    at.selectbox(key="studio_shadow_mode").select("diagonal")
    at.toggle(key="studio_sp_overlay").set_value(True)
    at.run()
    assert len(at.exception) == 0

    t0_metrics = {m.label: m.value for m in at.tabs[0].metric}
    assert "salt_pepper" in t0_metrics["Detected Noises"]
    assert "gaussian" in t0_metrics["Detected Noises"]
    filter_caption = _find_caption(at.tabs[0], "Applied Filter Order:")
    assert "adaptive_median" in filter_caption
    assert any(m in filter_caption for m in ("wiener", "bilateral", "nlm"))
    assert "illumination_normalize" in filter_caption
    assert "sharpen_unsharp_mask" in filter_caption
    image_captions = [cap for img in at.tabs[0].image for cap in img.captions]
    assert any("Before (Input — S&P mask:" in cap for cap in image_captions)
    assert any("1. Input (S&P mask:" in cap for cap in image_captions)

    # Radial shadow + gaussian_mode selection ("wiener", "bilateral", "nlm")
    at.selectbox(key="studio_shadow_mode").select("radial")
    for mode in ("wiener", "bilateral", "nlm"):
        at.selectbox(key="studio_gaussian_mode").select(mode)
        at.run()
        assert len(at.exception) == 0
        assert mode in _find_caption(at.tabs[0], "Applied Filter Order:")

    # clahe.mode ("off", "on", "auto") with Auto step mode
    at.selectbox(key="studio_clahe_mode").select("off")
    at.run()
    assert len(at.exception) == 0
    assert "clahe" not in _find_caption(at.tabs[0], "Applied Filter Order:")

    at.selectbox(key="studio_clahe_mode").select("on")
    at.run()
    assert len(at.exception) == 0
    assert "clahe" in _find_caption(at.tabs[0], "Applied Filter Order:")

    at.selectbox(key="studio_clahe_mode").select("auto")
    at.run()
    assert len(at.exception) == 0
    telemetry = json.loads(at.tabs[0].json[0].value)
    assert telemetry["clahe_mode"] == "auto"
    assert "clahe" not in telemetry["step_overrides"]

    # Set all 5 studio_step_* to "Off" -> Filters Run == "0" and Applied Filter Order == "none"
    for step in ("adaptive_median", "gaussian", "illumination", "clahe", "sharpening"):
        at.selectbox(key=f"studio_step_{step}").select("Off")
    at.run()
    assert len(at.exception) == 0
    assert {m.label: m.value for m in at.tabs[0].metric}["Filters Run"] == "0"
    assert "`none`" in _find_caption(at.tabs[0], "Applied Filter Order:")

    # Force On CLAHE alone -> Applied Filter Order == "clahe"
    at.selectbox(key="studio_step_clahe").select("Force On")
    at.run()
    assert len(at.exception) == 0
    assert "`clahe`" in _find_caption(at.tabs[0], "Applied Filter Order:")

    # Restore steps to Auto
    for step in ("adaptive_median", "gaussian", "illumination", "clahe", "sharpening"):
        at.selectbox(key=f"studio_step_{step}").select("Auto")
    at.run()

    # Quick ROI Jump buttons + stable Loupe ROI across noise slider edits + patch sizes
    at.button(key="studio_loupe_btn_header").click()
    at.run()
    assert at.slider(key="studio_loupe_x").value == 35
    assert at.slider(key="studio_loupe_y").value == 15

    at.button(key="studio_loupe_btn_mid").click()
    at.run()
    assert (at.slider(key="studio_loupe_x").value, at.slider(key="studio_loupe_y").value) == (25, 50)

    at.button(key="studio_loupe_btn_lower").click()
    at.run()
    assert (at.slider(key="studio_loupe_x").value, at.slider(key="studio_loupe_y").value) == (75, 80)

    at.button(key="studio_loupe_btn_auto").click()
    at.run()
    assert len(at.exception) == 0

    at.slider(key="studio_loupe_x").set_value(42)
    at.slider(key="studio_loupe_y").set_value(68)
    at.run()
    at.slider(key="studio_sp_ratio").set_value(0.14)
    at.slider(key="studio_gauss_sigma").set_value(25.0)
    at.run()
    assert len(at.exception) == 0
    assert at.slider(key="studio_loupe_x").value == 42
    assert at.slider(key="studio_loupe_y").value == 68

    for patch_px in (32, 64, 96):
        at.selectbox(key="studio_loupe_patch").select(patch_px)
        at.run()
        assert len(at.exception) == 0
        assert any(
            f"{patch_px}px patch" in cap for img in at.tabs[0].image for cap in img.captions
        )

    # Ground-Truth Text OCR comparison & inline diff
    at.text_area(key="studio_gt_text").set_value("INVOICE 2026 TOTAL")
    at.run()
    assert len(at.exception) == 0
    t0_metrics_gt = {m.label: m.value for m in at.tabs[0].metric}
    assert "Input Conf" in t0_metrics_gt
    assert "Final Conf" in t0_metrics_gt
    assert "CER (lower better)" in t0_metrics_gt
    assert "WER (lower better)" in t0_metrics_gt
    assert any("ocr-diff-container" in md.value for md in at.tabs[0].markdown)


def test_tab1_missing_ocr_warning_and_upload_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ocr_diff_mod,
        "get_ocr_evaluator",
        lambda: (None, "Optional `[ocr]` dependency (`rapidocr-onnxruntime`) is not installed."),
    )

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0
    assert any("not installed" in w.value for w in at.tabs[0].warning)

    # Switch to Upload Image -> empty state renders cleanly and preserves controls
    at.radio(key="studio_input_source").set_value("Upload Image")
    at.run()
    assert len(at.exception) == 0
    assert any("Upload an image file on the left" in i.value for i in at.tabs[0].info)
    assert at.selectbox(key="studio_preset") is not None
    assert at.slider(key="studio_sp_ratio") is not None
    assert at.toggle(key="studio_auto_restore") is not None

    # Corrupted bytes -> friendly st.error without crash
    at.file_uploader(key="studio_uploader").upload("corrupt.png", b"not-an-image", "image/png")
    at.run()
    assert len(at.exception) == 0
    assert any("Could not decode uploaded image" in e.value for e in at.tabs[0].error)

    # Valid PNG -> processes cleanly
    at.file_uploader(key="studio_uploader").upload("valid.png", _png_bytes(), "image/png")
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs[0].error) == 0
    assert any(m.label == "Detected Noises" for m in at.tabs[0].metric)


def test_tab2_burst_lab_presets_loupe_and_upload_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    # Default preset check
    assert at.selectbox(key="burst_preset").value == "Hand-Held Dark Receipt (5 Frames)"

    # Fallback Demo (<3 Frames) preset + Custom transition + Reset to Preset
    at.selectbox(key="burst_preset").select("Fallback Demo (<3 Frames)")
    at.run()
    assert len(at.exception) == 0
    assert at.slider(key="burst_num_frames").value == 2
    assert any("(< 3)" in w.value for w in at.tabs[1].warning)
    assert {m.label: m.value for m in at.tabs[1].metric}[
        "Burst Alignment Method"
    ] == "burst_fallback_single_frame"

    at.slider(key="burst_sigma").set_value(30.0)
    at.run()
    assert at.selectbox(key="burst_preset").value == "Custom"

    at.button(key="burst_reset_preset").click()
    at.run()
    assert at.selectbox(key="burst_preset").value == "Fallback Demo (<3 Frames)"
    assert at.slider(key="burst_sigma").value == pytest.approx(20.0)

    # Synthetic burst N=3 and N=5 with sigma=20
    at.selectbox(key="burst_preset").select("Hand-Held Dark Receipt (5 Frames)")
    at.run()
    for n_frames in (3, 5):
        at.slider(key="burst_num_frames").set_value(n_frames)
        at.slider(key="burst_sigma").set_value(20.0)
        at.run()
        assert len(at.exception) == 0
        t1_metrics = {m.label: m.value for m in at.tabs[1].metric}
        assert t1_metrics["Frames"] == str(n_frames)
        assert t1_metrics["Burst Alignment Method"].startswith("burst_")
        captions = [cap for img in at.tabs[1].image for cap in img.captions]
        assert any("Frame #1 (Input)" in c for c in captions)
        assert any("Merged Burst" in c for c in captions)
        assert any("Final Pipeline Output" in c for c in captions)
        assert "Frame #1 Conf" in t1_metrics
        assert "Final Conf" in t1_metrics

    # Synchronized 4x Loupe in Tab 2
    at.button(key="burst_loupe_btn_header").click()
    at.run()
    assert (at.slider(key="burst_loupe_x").value, at.slider(key="burst_loupe_y").value) == (35, 15)
    for patch_px in (32, 64, 96):
        at.selectbox(key="burst_loupe_patch").select(patch_px)
        at.run()
        assert len(at.exception) == 0
        assert any(
            f"{patch_px}px patch" in cap for img in at.tabs[1].image for cap in img.captions
        )

    # Switch to Upload Frames -> empty state preserves controls without crash
    at.radio(key="burst_source").set_value("Upload Frames (3–7)")
    at.run()
    assert len(at.exception) == 0
    assert any("Upload 3 to 7 frames" in i.value for i in at.tabs[1].info)
    assert at.selectbox(key="burst_preset") is not None
    assert at.toggle(key="burst_illumination") is not None

    # Upload < 3 frames -> single-frame fallback warning without crash
    frame_ok = _png_bytes((64, 80, 3), fill=220)
    at.file_uploader(key="burst_uploader").set_value(
        [
            ("f1.png", frame_ok, "image/png"),
            ("f2.png", frame_ok, "image/png"),
        ]
    )
    at.run()
    assert len(at.exception) == 0
    assert any("(< 3)" in w.value for w in at.tabs[1].warning)
    t1_fallback = {m.label: m.value for m in at.tabs[1].metric}
    assert t1_fallback["Burst Alignment Method"] == "burst_fallback_single_frame"

    # Mismatched frame dimensions -> friendly st.error without traceback
    frame_diff = _png_bytes((48, 60, 3), fill=220)
    at.file_uploader(key="burst_uploader").set_value(
        [
            ("f1.png", frame_ok, "image/png"),
            ("f2.png", frame_diff, "image/png"),
            ("f3.png", frame_ok, "image/png"),
        ]
    )
    at.run()
    assert len(at.exception) == 0
    assert any("Frame dimension mismatch" in e.value for e in at.tabs[1].error)

    # Corrupted frame upload -> friendly st.error without traceback
    at.file_uploader(key="burst_uploader").set_value(
        [
            ("f1.png", frame_ok, "image/png"),
            ("bad.png", b"corrupted-bytes", "image/png"),
            ("f3.png", frame_ok, "image/png"),
        ]
    )
    at.run()
    assert len(at.exception) == 0
    assert any("Could not decode uploaded frame" in e.value for e in at.tabs[1].error)


def test_tab3_benchmark_viewer_bundled_inapp_upload_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))
    monkeypatch.setattr(bench_tab_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))

    # 1. Missing _DEFAULT_REPORT_PATH ONLY -> falls back to _BUNDLED_REPORT_PATH
    monkeypatch.setattr(bench_tab_mod, "_DEFAULT_REPORT_PATH", tmp_path / "missing_report.json")
    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0
    assert any("Bundled Sample Report" in info.value for info in at.tabs[2].info)
    t2_metrics = {m.label: m.value for m in at.tabs[2].metric}
    assert t2_metrics["Schema Version"] == "0.2.0"
    assert "Top PSNR Gain vs No Filter" in t2_metrics
    assert "Best EN CER Reduction" in t2_metrics
    assert "Burst PSNR Gain vs No Filter" in t2_metrics
    assert "Benchmark Coverage" in t2_metrics
    assert any("OCR Language Breakdown (EN vs VI)" in s.value for s in at.tabs[2].subheader)
    assert len(at.tabs[2].get("plotly_chart")) >= 1
    assert len(at.tabs[2].dataframe) >= 1

    for group in ("all", "salt_pepper", "gaussian", "mixed", "shadow", "burst"):
        at.selectbox(key="bench_group").select(group)
        at.run()
        assert len(at.exception) == 0
    at.selectbox(key="bench_group").select("all")
    at.run()

    for metric in (
        "mean_psnr_db",
        "mean_ssim",
        "mean_latency_ms",
        "mean_cer",
        "mean_wer",
        "mean_ocr_confidence",
    ):
        at.selectbox(key="bench_metric").select(metric)
        at.run()
        assert len(at.exception) == 0

    # 2. Upload valid JSON -> active source becomes Uploaded JSON;
    #    then clicking bench_run_quick supersedes it with In-App Quick Benchmark
    custom_report = {
        "schema_version": "0.2.0",
        "seed": 7,
        "quick": True,
        "ocr_engine": None,
        "eval_images": ["a.png"],
        "eval_document_images": [],
        "results": [
            {
                "scenario": "gaussian_sigma=10",
                "method": "no_filter",
                "count": 1,
                "mean_psnr_db": 24.0,
                "mean_ssim": 0.80,
                "mean_latency_ms": 1.0,
            },
            {
                "scenario": "gaussian_sigma=10",
                "method": "adaptive_auto_v020",
                "count": 1,
                "mean_psnr_db": 29.5,
                "mean_ssim": 0.92,
                "mean_latency_ms": 12.0,
            },
        ],
    }
    at.file_uploader(key="bench_uploader").upload(
        "uploaded.json", json.dumps(custom_report).encode("utf-8"), "application/json"
    )
    at.run()
    assert len(at.exception) == 0
    assert any("Uploaded JSON (`uploaded.json`)" in info.value for info in at.tabs[2].info)

    inapp_report = {
        "schema_version": "0.2.0",
        "seed": 42,
        "quick": True,
        "ocr_engine": None,
        "eval_images": ["chelsea_bgr.png"],
        "eval_document_images": [],
        "results": custom_report["results"],
    }
    monkeypatch.setattr(
        bench_tab_mod,
        "run_quick_inapp_benchmark",
        lambda config_path="configs/default.yaml", with_ocr=False, seed=42: (inapp_report, None),
    )
    at.button(key="bench_run_quick").click()
    at.run()
    assert len(at.exception) == 0
    assert any("In-App Quick Benchmark (Live Run)" in info.value for info in at.tabs[2].info)

    # 3. Missing [ocr] disables bench_run_with_ocr toggle & run_quick_inapp_benchmark(with_ocr=True)
    monkeypatch.setattr(
        bench_tab_mod, "get_ocr_evaluator", lambda: (None, "OCR evaluator unavailable.")
    )
    monkeypatch.setattr(
        state_mod, "get_ocr_evaluator", lambda: (None, "OCR evaluator unavailable.")
    )
    res_none, res_err = run_quick_inapp_benchmark(with_ocr=True)
    assert res_none is None and res_err == "OCR evaluator unavailable."

    at_no_ocr = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at_no_ocr.run()
    assert len(at_no_ocr.exception) == 0
    ocr_toggle = at_no_ocr.toggle(key="bench_run_with_ocr")
    assert ocr_toggle.proto.disabled is True
    assert ocr_toggle.value is False

    # 4. Both _DEFAULT_REPORT_PATH and _BUNDLED_REPORT_PATH missing -> empty state + uploader + quick btn
    monkeypatch.setattr(bench_tab_mod, "_BUNDLED_REPORT_PATH", tmp_path / "missing_bundled.json")
    at_missing = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at_missing.run()
    assert len(at_missing.exception) == 0
    assert any("benchmark_report.json" in i.value for i in at_missing.tabs[2].info)
    assert at_missing.file_uploader(key="bench_uploader") is not None
    assert at_missing.button(key="bench_run_quick") is not None

    # Upload malformed JSON -> friendly st.error without crash
    at_missing.file_uploader(key="bench_uploader").upload(
        "bad.json", b"{not valid json", "application/json"
    )
    at_missing.run()
    assert len(at_missing.exception) == 0
    assert any("Malformed JSON file" in e.value for e in at_missing.tabs[2].error)

    # Upload valid JSON with all-null OCR columns -> graceful st.info notice
    null_ocr_report = {
        "schema_version": "0.2.0",
        "seed": 42,
        "quick": True,
        "ocr_engine": None,
        "eval_images": ["a.png"],
        "eval_document_images": ["doc_en_01.png"],
        "ocr_by_language": {
            "en": {
                "documents": ["doc_en_01.png"],
                "summary_by_method": {
                    "adaptive_auto_v020": {
                        "count": 1,
                        "mean_cer": None,
                        "mean_wer": None,
                        "mean_ocr_confidence": None,
                    }
                },
                "results": [],
            },
            "vi": {"documents": [], "summary_by_method": {}, "results": []},
        },
        "results": [
            {
                "scenario": "document_shadow_sigma=10",
                "method": "adaptive_auto_v020",
                "count": 1,
                "mean_psnr_db": 26.5,
                "mean_ssim": 0.91,
                "mean_latency_ms": 42.0,
                "mean_cer": None,
                "mean_wer": None,
                "mean_ocr_confidence": None,
            }
        ],
    }
    at_missing.file_uploader(key="bench_uploader").upload(
        "null_ocr.json", json.dumps(null_ocr_report).encode("utf-8"), "application/json"
    )
    at_missing.run()
    assert len(at_missing.exception) == 0

    at_missing.selectbox(key="bench_metric").select("mean_cer")
    at_missing.run()
    assert len(at_missing.exception) == 0
    assert any("null/unavailable" in i.value for i in at_missing.tabs[2].info)


def test_tab2_burst_lab_tiny_1x1_frames_handled_without_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uploading >=3 1x1 frames in Tab 2 must show a friendly error or succeed, never crash."""
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))
    monkeypatch.setattr(bench_tab_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))

    tiny_1x1 = _png_bytes((1, 1, 3), fill=128)
    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    at.radio(key="burst_source").set_value("Upload Frames (3–7)")
    at.run()
    at.file_uploader(key="burst_uploader").set_value(
        [
            ("tiny1.png", tiny_1x1, "image/png"),
            ("tiny2.png", tiny_1x1, "image/png"),
            ("tiny3.png", tiny_1x1, "image/png"),
        ]
    )
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs[1].error) >= 1 or len(at.tabs[1].metric) >= 1


class _CountingFakeOcrEvaluator(_FakeOcrEvaluator):
    """Counting fake OCR evaluator to verify cache hits and evaluator isolation."""

    def __init__(self) -> None:
        self.calls = 0

    def run_ocr(self, image: np.ndarray) -> tuple[str, float, list[dict[str, Any]]]:
        self.calls += 1
        return super().run_ocr(image)


def test_ocr_cache_hit_and_evaluator_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OCR cache hits on overlay/GT edits and isolates distinct evaluator instances."""
    ocr_diff_mod._run_cached_ocr.clear()
    state_mod._run_cached_pipeline.clear()

    counting_fake = _CountingFakeOcrEvaluator()
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (counting_fake, None))
    monkeypatch.setattr(bench_tab_mod, "get_ocr_evaluator", lambda: (counting_fake, None))

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    initial_calls = counting_fake.calls
    assert initial_calls >= 2

    # Toggling S&P mask overlay must hit OCR cache with 0 new run_ocr calls
    at.toggle(key="studio_sp_overlay").set_value(True).run()
    assert len(at.exception) == 0
    image_captions = [cap for img in at.tabs[0].image for cap in img.captions]
    assert any("Before (Input — S&P mask:" in cap for cap in image_captions)
    assert counting_fake.calls == initial_calls

    # Editing ground-truth text must hit OCR cache with 0 new run_ocr calls
    at.text_area(key="studio_gt_text").set_value("INVOICE 2026 TOTAL").run()
    assert len(at.exception) == 0
    t0_metrics = {m.label: m.value for m in at.tabs[0].metric}
    assert "CER (lower better)" in t0_metrics
    assert "WER (lower better)" in t0_metrics
    assert counting_fake.calls == initial_calls

    # Switching to another evaluator instance must not collide with cached entries
    other_fake = _CountingFakeOcrEvaluator()
    assert id(other_fake) != id(counting_fake)
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (other_fake, None))

    at.toggle(key="studio_sp_overlay").set_value(False).run()
    assert len(at.exception) == 0
    assert other_fake.calls > 0
    assert counting_fake.calls == initial_calls

    # Sequential ephemeral evaluators of the same class must not collide even if id() is reused
    class _EphemeralEvaluator:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.calls = 0

        def run_ocr(self, image: np.ndarray) -> tuple[str, float, list[dict[str, Any]]]:
            self.calls += 1
            return f"TEXT {self.tag}", 0.91, []

    probe_img = np.full((24, 32, 3), 210, dtype=np.uint8)
    e1 = _EphemeralEvaluator("E1")
    res_e1 = ocr_diff_mod._run_ocr_for_image(e1, probe_img)
    assert res_e1[0] == "TEXT E1"
    assert e1.calls == 1
    del e1
    gc.collect()

    e2 = _EphemeralEvaluator("E2")
    res_e2 = ocr_diff_mod._run_ocr_for_image(e2, probe_img)
    assert res_e2[0] == "TEXT E2"
    assert e2.calls == 1


def test_pipeline_cache_hit_and_immutability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pipeline cache hits on identical settings, preserves config, and isolates arrays."""
    state_mod._run_cached_pipeline.clear()
    pipeline = get_pipeline("configs/default.yaml")
    assert pipeline.config["postprocessing"]["clahe"]["mode"] == "off"

    run_calls = 0
    orig_run = AdaptiveNoiseFilterPipeline.run

    def _spy_run(self: AdaptiveNoiseFilterPipeline, *args: Any, **kwargs: Any) -> Any:
        nonlocal run_calls
        run_calls += 1
        return orig_run(self, *args, **kwargs)

    monkeypatch.setattr(AdaptiveNoiseFilterPipeline, "run", _spy_run)

    img = np.full((64, 80, 3), 230, dtype=np.uint8)
    cv2.putText(img, "TEST", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (25, 25, 25), 2)

    res1 = state_mod.run_pipeline_with_ui_settings(
        pipeline,
        img,
        gaussian_mode="auto",
        clahe_mode="auto",
        step_overrides={"illumination": False},
        return_intermediates=True,
    )
    assert run_calls == 1
    assert pipeline.config["postprocessing"]["clahe"]["mode"] == "off"

    res2 = state_mod.run_pipeline_with_ui_settings(
        pipeline,
        img.copy(),
        gaussian_mode="auto",
        clahe_mode="auto",
        step_overrides={"illumination": False},
        return_intermediates=True,
    )
    assert run_calls == 1
    assert np.array_equal(res1.image, res2.image)

    # Mutating returned image must not corrupt cached entry or other callers
    expected_image = res2.image.copy()
    res1.image[:] = 0
    res3 = state_mod.run_pipeline_with_ui_settings(
        pipeline,
        img.copy(),
        gaussian_mode="auto",
        clahe_mode="auto",
        step_overrides={"illumination": False},
        return_intermediates=True,
    )
    assert run_calls == 1
    assert np.array_equal(res2.image, expected_image)
    assert np.array_equal(res3.image, expected_image)
    assert not np.array_equal(res1.image, res3.image)

    # Empty burst list must raise ValueError without polluting cache
    with pytest.raises(ValueError, match="cannot be empty"):
        state_mod.run_pipeline_with_ui_settings(pipeline, [])
    with pytest.raises(ValueError, match="cannot be empty"):
        state_mod.run_pipeline_with_ui_settings(pipeline, [])


def test_loupe_fragment_isolation_and_source_token_roi_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loupe fragment interactions avoid pipeline/OCR reruns and reset ROI on new image."""
    ocr_diff_mod._run_cached_ocr.clear()
    state_mod._run_cached_pipeline.clear()

    counting_fake = _CountingFakeOcrEvaluator()
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (counting_fake, None))
    monkeypatch.setattr(bench_tab_mod, "get_ocr_evaluator", lambda: (counting_fake, None))

    studio_calls = 0
    burst_calls = 0
    last_studio_result: Any = None
    orig_run_ui = state_mod.run_pipeline_with_ui_settings

    def _spy_studio(*args: Any, **kwargs: Any) -> Any:
        nonlocal studio_calls, last_studio_result
        studio_calls += 1
        last_studio_result = orig_run_ui(*args, **kwargs)
        return last_studio_result

    def _spy_burst(*args: Any, **kwargs: Any) -> Any:
        nonlocal burst_calls
        burst_calls += 1
        return orig_run_ui(*args, **kwargs)

    monkeypatch.setattr(studio_xray_mod, "run_pipeline_with_ui_settings", _spy_studio)
    monkeypatch.setattr(burst_lab_mod, "run_pipeline_with_ui_settings", _spy_burst)

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    ocr_after_init = counting_fake.calls
    studio_after_init = studio_calls
    burst_after_init = burst_calls

    # Loupe quick-jump buttons, patch selector, and ROI sliders run inside @st.fragment
    at.button(key="studio_loupe_btn_header").click().run()
    assert len(at.exception) == 0
    assert (at.slider(key="studio_loupe_x").value, at.slider(key="studio_loupe_y").value) == (35, 15)

    at.button(key="studio_loupe_btn_mid").click().run()
    assert len(at.exception) == 0
    assert (at.slider(key="studio_loupe_x").value, at.slider(key="studio_loupe_y").value) == (25, 50)

    at.button(key="studio_loupe_btn_lower").click().run()
    assert len(at.exception) == 0
    assert (at.slider(key="studio_loupe_x").value, at.slider(key="studio_loupe_y").value) == (75, 80)

    at.button(key="studio_loupe_btn_auto").click().run()
    assert len(at.exception) == 0

    for patch_px in (32, 96, 64):
        at.selectbox(key="studio_loupe_patch").select(patch_px).run()
        assert len(at.exception) == 0
        assert any(
            f"{patch_px}px patch" in cap for img in at.tabs[0].image for cap in img.captions
        )

    at.slider(key="studio_loupe_x").set_value(42).run()
    at.slider(key="studio_loupe_y").set_value(68).run()
    assert len(at.exception) == 0
    assert (at.slider(key="studio_loupe_x").value, at.slider(key="studio_loupe_y").value) == (42, 68)

    # Fragment interactions must not re-invoke pipeline or OCR
    assert studio_calls == studio_after_init
    assert burst_calls == burst_after_init
    assert counting_fake.calls == ocr_after_init

    # Changing noise slider on same image keeps same source_token -> ROI preserved
    at.slider(key="studio_sp_ratio").set_value(0.11).run()
    assert len(at.exception) == 0
    assert (at.slider(key="studio_loupe_x").value, at.slider(key="studio_loupe_y").value) == (42, 68)

    # Switching sample document changes source_token -> ROI resets to find_text_focus_roi(...)
    sample_box = at.selectbox(key="studio_sample_label")
    other_label = next(
        opt
        for opt in sample_box.options
        if opt != sample_box.value and str(opt).startswith("[Doc]")
    )
    sample_box.select(other_label).run()
    assert len(at.exception) == 0
    assert last_studio_result is not None
    expected_x, expected_y = find_text_focus_roi(last_studio_result.image, patch_px=64)
    assert (at.slider(key="studio_loupe_x").value, at.slider(key="studio_loupe_y").value) == (
        expected_x,
        expected_y,
    )


def test_tab3_fragment_filter_and_metric_updates_without_tab1_tab2_rerun(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tab 3 scenario filter and metric updates stay inside fragment without Tab 1/2 reruns."""
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))
    monkeypatch.setattr(bench_tab_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))
    monkeypatch.setattr(bench_tab_mod, "_DEFAULT_REPORT_PATH", tmp_path / "missing_report.json")

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    all_rows = len(at.tabs[2].dataframe[-1].value)
    assert all_rows > 0

    studio_calls = 0
    burst_calls = 0
    orig_run_ui = state_mod.run_pipeline_with_ui_settings

    def _spy_studio(*args: Any, **kwargs: Any) -> Any:
        nonlocal studio_calls
        studio_calls += 1
        return orig_run_ui(*args, **kwargs)

    def _spy_burst(*args: Any, **kwargs: Any) -> Any:
        nonlocal burst_calls
        burst_calls += 1
        return orig_run_ui(*args, **kwargs)

    monkeypatch.setattr(studio_xray_mod, "run_pipeline_with_ui_settings", _spy_studio)
    monkeypatch.setattr(burst_lab_mod, "run_pipeline_with_ui_settings", _spy_burst)

    at.selectbox(key="bench_group").select("burst").run()
    assert len(at.exception) == 0
    at.selectbox(key="bench_metric").select("mean_ssim").run()
    assert len(at.exception) == 0

    assert len(at.tabs[2].get("plotly_chart")) >= 1
    filtered_df = at.tabs[2].dataframe[-1].value
    assert 0 < len(filtered_df) < all_rows
    assert all(str(s).startswith(("burst", "document_burst")) for s in filtered_df["scenario"])
    assert any(f"Results Table ({len(filtered_df)} rows)" in s.value for s in at.tabs[2].subheader)
    assert studio_calls == 0
    assert burst_calls == 0


def test_export_and_quick_copy_controls_across_all_three_tabs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 3 tabs render download_button export controls and Quick Copy OCR blocks cleanly."""
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))
    monkeypatch.setattr(bench_tab_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    # Tab 1: Image (PNG/JPG/PDF) + OCR (TXT/MD/DOCX) + Quick Copy code block
    tab1_dl = {b.label for b in at.tabs[0].get("download_button")}
    assert {
        "Download PNG",
        "Download JPG",
        "Download PDF",
        "Download TXT",
        "Download Markdown",
        "Download Word (.docx)",
    }.issubset(tab1_dl)
    assert any("INVOICE 2026" in c.value for c in at.tabs[0].code)

    # Tab 2: Image (PNG/JPG/PDF) + OCR (TXT/MD/DOCX) + Quick Copy code block
    tab2_dl = {b.label for b in at.tabs[1].get("download_button")}
    assert {
        "Download PNG",
        "Download JPG",
        "Download PDF",
        "Download TXT",
        "Download Markdown",
        "Download Word (.docx)",
    }.issubset(tab2_dl)
    assert any("INVOICE 2026" in c.value for c in at.tabs[1].code)

    # Tab 3: Benchmark (Excel/CSV/JSON)
    tab3_dl = {b.label for b in at.tabs[2].get("download_button")}
    assert {"Download Excel (.xlsx)", "Download CSV", "Download JSON"}.issubset(tab3_dl)
