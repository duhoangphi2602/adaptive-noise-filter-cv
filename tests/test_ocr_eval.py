from __future__ import annotations

import importlib.util
import sys
import types
import unicodedata
from typing import Any

import numpy as np
import pytest

from noise_filter_cv.metrics.benchmark import ensure_sample_document_images
from noise_filter_cv.metrics.ocr_eval import (
    OcrEvaluationResult,
    OcrEvaluator,
    compute_cer,
    compute_wer,
    diff_ocr_texts,
    normalize_ocr_text,
)

_HAS_RAPIDOCR = importlib.util.find_spec("rapidocr_onnxruntime") is not None


def test_normalize_ocr_text_unicode_whitespace_and_case() -> None:
    decomposed = unicodedata.normalize("NFD", "HÓA   ĐƠN\n\tBÁN LẺ")
    normalized = normalize_ocr_text(decomposed)
    assert normalized == unicodedata.normalize("NFC", "HÓA ĐƠN BÁN LẺ")
    assert normalize_ocr_text("  Hello   WORLD \n", lowercase=True) == "hello world"
    assert normalize_ocr_text("   ") == ""


def test_compute_cer_and_wer_edge_cases() -> None:
    # Exact matches & empty strings
    assert compute_cer("", "") == 0.0
    assert compute_wer("", "") == 0.0
    assert compute_cer("   ", "") == 0.0
    assert compute_cer("abc", "abc") == 0.0
    assert compute_wer("hello world", "hello  world") == 0.0

    # Non-empty reference vs empty hypothesis
    assert compute_cer("abcd", "") == pytest.approx(1.0)
    assert compute_wer("one two", "") == pytest.approx(1.0)

    # Empty reference vs non-empty hypothesis
    assert compute_cer("", "ab") == pytest.approx(2.0)
    assert compute_wer("", "one two") == pytest.approx(2.0)

    # Single edit
    assert compute_cer("kitten", "sitten") == pytest.approx(1.0 / 6.0)
    assert compute_wer("the quick brown fox", "the slow brown fox") == pytest.approx(0.25)

    # normalize=False keeps raw whitespace differences
    assert compute_cer("a b", "a  b", normalize=False) > 0.0


def test_diff_ocr_texts_schema() -> None:
    diff = diff_ocr_texts("CỘNG HÒA H0A .", "CỘNG HÒA HÓA ĐƠN")
    assert all(set(item.keys()) == {"op", "before", "after"} for item in diff)
    assert all(item["op"] in {"equal", "replace", "delete", "insert"} for item in diff)

    assert diff[0] == {"op": "equal", "before": "CỘNG HÒA", "after": "CỘNG HÒA"}
    assert diff[1] == {"op": "replace", "before": "H0A .", "after": "HÓA ĐƠN"}

    pure_insert = diff_ocr_texts("", "TOTAL 100")
    assert pure_insert == [{"op": "insert", "before": "", "after": "TOTAL 100"}]

    pure_delete = diff_ocr_texts("OLD TEXT", "")
    assert pure_delete == [{"op": "delete", "before": "OLD TEXT", "after": ""}]


def test_ocr_evaluator_raises_helpful_importerror_when_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", None)
    with pytest.raises(ImportError, match="uv sync --extra ocr"):
        OcrEvaluator()


def _install_fake_rapidocr(monkeypatch: pytest.MonkeyPatch, fake_result: Any) -> list[np.ndarray]:
    seen_images: list[np.ndarray] = []

    class FakeRapidOCR:
        def __call__(self, img: np.ndarray) -> tuple[Any, float]:
            seen_images.append(img)
            return fake_result, 0.01

    fake_module = types.ModuleType("rapidocr_onnxruntime")
    fake_module.RapidOCR = FakeRapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_module)
    return seen_images


def test_ocr_evaluator_reading_order_and_evaluate(monkeypatch: pytest.MonkeyPatch) -> None:
    # Unsorted boxes: bottom row before top row, right box before left box
    fake_raw = [
        ([[200, 60], [320, 60], [320, 88], [200, 88]], "WORLD", 0.90),
        ([[20, 12], [120, 12], [120, 40], [20, 40]], "INVOICE", 0.98),
        ([[150, 14], [240, 14], [240, 42], [150, 42]], "2026", 0.96),
        ([[20, 62], [110, 62], [110, 90], [20, 90]], "HELLO", 0.92),
        ([[300, 100], [360, 100], [360, 120], [300, 120]], "   ", 0.50),  # skipped empty
    ]
    seen = _install_fake_rapidocr(monkeypatch, fake_raw)
    evaluator = OcrEvaluator()

    # Test with float32 grayscale (H, W, 1)
    img_f32 = np.full((120, 400, 1), 0.9, dtype=np.float32)
    res = evaluator.evaluate(img_f32, "INVOICE 2026 HELLO WORLD")

    assert isinstance(res, OcrEvaluationResult)
    assert seen[0].dtype == np.uint8
    assert seen[0].shape == (120, 400, 3)
    assert res.predicted_text == "INVOICE 2026 HELLO WORLD"
    assert res.cer == 0.0
    assert res.wer == 0.0
    assert res.num_boxes == 4
    assert res.mean_confidence == pytest.approx(np.mean([0.98, 0.96, 0.92, 0.90]))


def test_ocr_evaluator_empty_and_invalid_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_rapidocr(monkeypatch, None)
    evaluator = OcrEvaluator()

    text, conf, boxes = evaluator.run_ocr(np.zeros((32, 32), dtype=np.uint8))
    assert text == ""
    assert conf == 0.0
    assert boxes == []

    with pytest.raises(ValueError, match="Unsupported image shape"):
        evaluator.run_ocr(np.zeros((10, 10, 4), dtype=np.uint8))


@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="optional [ocr] extra not installed")
def test_ocr_evaluator_real_rapidocr_smoke(tmp_path: Any) -> None:
    import cv2

    docs = ensure_sample_document_images(tmp_path / "docs")
    en_doc = next(p for p in docs if "doc_en_invoice_01" in p.stem)
    img = cv2.imread(str(en_doc), cv2.IMREAD_COLOR)
    gt = en_doc.with_suffix(".txt").read_text(encoding="utf-8")

    evaluator = OcrEvaluator()
    res = evaluator.evaluate(img, gt)

    assert res.num_boxes >= 1
    assert res.predicted_text != ""
    assert res.mean_confidence > 0.7
    assert res.cer < 0.25
