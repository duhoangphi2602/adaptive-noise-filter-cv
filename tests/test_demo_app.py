from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

st = pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

import app.components.ocr_diff as ocr_diff_mod
import app.tabs.benchmark_viewer as bench_tab_mod
from app.state import get_pipeline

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
        boxes = [{"text": text, "confidence": conf, "polygon": [[0, 0], [50, 0], [50, 20], [0, 20]]}]
        return text, conf, boxes


def _png_bytes(shape: tuple[int, int, int] = (80, 100, 3), fill: int = 235) -> bytes:
    img = np.full(shape, fill, dtype=np.uint8)
    cv2.putText(img, "DOC 42", (8, min(shape[0] - 8, 48)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_app_initial_load_smoke_and_cached_config_immutability() -> None:
    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()

    assert len(at.exception) == 0
    assert len(at.tabs) == 3

    # Tab 1: X-Ray metrics & telemetry
    t0_metrics = {m.label: m.value for m in at.tabs[0].metric}
    assert "Detected Noises" in t0_metrics
    assert "Estimated Sigma" in t0_metrics
    assert "Latency" in t0_metrics
    assert "Filters Run" in t0_metrics
    assert len(at.tabs[0].json) >= 1

    # Tab 2: Burst Lab metrics
    t1_metrics = {m.label: m.value for m in at.tabs[1].metric}
    assert t1_metrics["Frames"] == "5"
    assert t1_metrics["Burst Alignment Method"].startswith("burst_")

    # Tab 3: Benchmark Viewer (when data/outputs/benchmark_report.json exists)
    if Path("data/outputs/benchmark_report.json").is_file():
        t2_metrics = {m.label: m.value for m in at.tabs[2].metric}
        assert t2_metrics["Schema Version"] == "0.2.0"

    # Cached pipeline config must never be mutated in-place by UI clahe.mode="auto"
    cached_pipeline = get_pipeline("configs/default.yaml")
    assert cached_pipeline.config["postprocessing"]["clahe"]["mode"] == "off"


def test_tab1_studio_xray_degradation_overrides_modes_loupe_and_ocr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    # Synthetic degradation: S&P + Gaussian + diagonal shadow
    at.slider(key="studio_sp_ratio").set_value(0.08)
    at.slider(key="studio_gauss_sigma").set_value(18.0)
    at.selectbox(key="studio_shadow_mode").select("diagonal")
    at.toggle(key="studio_sp_overlay").set_value(True)
    at.run()
    assert len(at.exception) == 0

    t0_metrics = {m.label: m.value for m in at.tabs[0].metric}
    assert "salt_pepper" in t0_metrics["Detected Noises"]
    assert "gaussian" in t0_metrics["Detected Noises"]
    filter_caption = at.tabs[0].caption[0].value
    assert "adaptive_median" in filter_caption
    assert any(m in filter_caption for m in ("wiener", "bilateral", "nlm"))
    assert "illumination_normalize" in filter_caption
    assert "sharpen_unsharp_mask" in filter_caption
    assert any("S&P mask:" in cap for img in at.tabs[0].image for cap in img.captions)

    # Radial shadow + gaussian_mode selection ("wiener", "bilateral", "nlm")
    at.selectbox(key="studio_shadow_mode").select("radial")
    for mode in ("wiener", "bilateral", "nlm"):
        at.selectbox(key="studio_gaussian_mode").select(mode)
        at.run()
        assert len(at.exception) == 0
        assert mode in at.tabs[0].caption[0].value

    # clahe.mode ("off", "on", "auto") with override disabled so auto evaluates dynamically
    at.selectbox(key="studio_clahe_mode").select("off")
    at.run()
    assert len(at.exception) == 0
    assert "clahe" not in at.tabs[0].caption[0].value

    at.selectbox(key="studio_clahe_mode").select("on")
    at.run()
    assert len(at.exception) == 0
    assert "clahe" in at.tabs[0].caption[0].value

    at.selectbox(key="studio_clahe_mode").select("auto")
    at.run()
    assert len(at.exception) == 0
    telemetry = json.loads(at.tabs[0].json[0].value)
    assert telemetry["clahe_mode"] == "auto"
    assert "clahe" not in telemetry["step_overrides"]

    # Toggle ALL 5 step_overrides switches off -> Applied Filter Order == "none"
    at.toggle(key="studio_override_adaptive_median").set_value(False)
    at.toggle(key="studio_override_gaussian").set_value(False)
    at.toggle(key="studio_override_illumination").set_value(False)
    at.toggle(key="studio_override_sharpening").set_value(False)
    at.toggle(key="studio_override_clahe_enabled").set_value(True)
    at.run()
    assert len(at.exception) == 0
    assert "`none`" in at.tabs[0].caption[0].value

    # Toggle studio_override_clahe_value on -> Applied Filter Order == "clahe"
    at.toggle(key="studio_override_clahe_value").set_value(True)
    at.run()
    assert len(at.exception) == 0
    assert "`clahe`" in at.tabs[0].caption[0].value

    # Toggle Auto-Restore v0.2.0 off then back on -> preset restores defaults
    at.toggle(key="studio_auto_restore").set_value(False)
    at.run()
    at.toggle(key="studio_auto_restore").set_value(True)
    at.run()
    assert len(at.exception) == 0
    assert at.selectbox(key="studio_gaussian_mode").value == "auto"
    assert at.selectbox(key="studio_clahe_mode").value == "auto"
    assert at.toggle(key="studio_override_adaptive_median").value is True
    assert at.toggle(key="studio_override_gaussian").value is True
    assert at.toggle(key="studio_override_illumination").value is True
    assert at.toggle(key="studio_override_clahe_enabled").value is False
    assert at.toggle(key="studio_override_sharpening").value is True

    # 4x Loupe coordinates & patch sizes (32, 64, 96)
    at.slider(key="studio_loupe_x").set_value(25)
    at.slider(key="studio_loupe_y").set_value(75)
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

    # Switch to Upload Image -> upload corrupted bytes -> friendly st.error without crash
    at.radio(key="studio_input_source").set_value("Upload Image")
    at.run()
    assert len(at.exception) == 0

    at.file_uploader(key="studio_uploader").upload("corrupt.png", b"not-an-image", "image/png")
    at.run()
    assert len(at.exception) == 0
    assert any("Could not decode uploaded image" in e.value for e in at.tabs[0].error)

    # Upload valid PNG -> processes cleanly
    at.file_uploader(key="studio_uploader").upload("valid.png", _png_bytes(), "image/png")
    at.run()
    assert len(at.exception) == 0
    assert len(at.tabs[0].error) == 0
    assert any(m.label == "Detected Noises" for m in at.tabs[0].metric)


def test_tab2_burst_lab_synthetic_and_upload_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    # Synthetic burst N=3 and N=5 with sigma=20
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

    # Upload < 3 frames -> single-frame fallback warning without crash
    at.radio(key="burst_source").set_value("Upload Frames (3–7)")
    at.run()
    assert len(at.exception) == 0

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


def test_tab3_benchmark_viewer_controls_missing_and_malformed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ocr_diff_mod, "get_ocr_evaluator", lambda: (_FakeOcrEvaluator(), None))

    at = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at.run()
    assert len(at.exception) == 0

    if Path("data/outputs/benchmark_report.json").is_file():
        t2_metrics = {m.label: m.value for m in at.tabs[2].metric}
        assert t2_metrics["Schema Version"] == "0.2.0"
        assert any("OCR Language Breakdown (EN vs VI)" in s.value for s in at.tabs[2].subheader)

        for group in ("all", "shadow", "mixed", "burst"):
            at.selectbox(key="bench_group").select(group)
            at.run()
            assert len(at.exception) == 0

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

    # Missing benchmark_report.json -> shows CLI instructions + uploader without crash
    monkeypatch.setattr(bench_tab_mod, "_DEFAULT_REPORT_PATH", tmp_path / "missing_report.json")
    at_missing = AppTest.from_file(_APP_MAIN, default_timeout=60)
    at_missing.run()
    assert len(at_missing.exception) == 0
    assert any("benchmark_report.json" in i.value for i in at_missing.tabs[2].info)
    assert at_missing.file_uploader(key="bench_uploader") is not None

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
