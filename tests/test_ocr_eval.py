from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
import types
import unicodedata
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import noise_filter_cv.metrics.ocr_eval as ocr_eval_mod
from noise_filter_cv.metrics.benchmark import ensure_sample_document_images
from noise_filter_cv.metrics.ocr_eval import (
    OcrEvaluationResult,
    OcrEvaluator,
    compute_cer,
    compute_wer,
    diff_ocr_texts,
    get_available_ocr_profiles,
    normalize_ocr_profile,
    normalize_ocr_text,
    resolve_ocr_model_paths,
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


def test_ocr_model_profiles_registry_and_aliases() -> None:
    profiles = get_available_ocr_profiles()
    assert {"ch_v4", "vi_v6"}.issubset(profiles.keys())
    profiles["vi_v6"]["label"] = "mutated"
    assert get_available_ocr_profiles()["vi_v6"]["label"] != "mutated"

    assert normalize_ocr_profile("ch_v4") == "ch_v4"
    assert normalize_ocr_profile("default") == "ch_v4"
    assert normalize_ocr_profile("ch") == "ch_v4"
    assert normalize_ocr_profile("vi") == "vi_v6"
    assert normalize_ocr_profile(" VI_V6 ") == "vi_v6"

    with pytest.raises(ValueError, match="Unknown OCR model profile"):
        normalize_ocr_profile("fr_v9")
    with pytest.raises(ValueError, match="Unknown OCR model profile"):
        OcrEvaluator(model_profile="unknown")


def test_resolve_ocr_model_paths_ch_v4_and_explicit_paths(tmp_path: Path) -> None:
    assert resolve_ocr_model_paths("ch_v4") == (None, None)

    missing_model = tmp_path / "missing.onnx"
    with pytest.raises(FileNotFoundError, match="rec_model_path"):
        resolve_ocr_model_paths("vi_v6", rec_model_path=missing_model)

    model_file = tmp_path / "custom_rec.onnx"
    model_file.write_bytes(b"onnx")
    missing_keys = tmp_path / "missing_keys.txt"
    with pytest.raises(FileNotFoundError, match="rec_keys_path"):
        resolve_ocr_model_paths("vi_v6", rec_model_path=model_file, rec_keys_path=missing_keys)

    keys_file = tmp_path / "keys.txt"
    keys_file.write_text("a\nb\n", encoding="utf-8")
    assert resolve_ocr_model_paths("vi_v6", rec_model_path=model_file, rec_keys_path=keys_file) == (
        model_file,
        keys_file,
    )


def test_resolve_ocr_model_paths_download_verify_and_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"vi-onnx-payload-" + b"\x01" * 2048
    expected_hash = hashlib.sha256(payload).hexdigest()

    monkeypatch.setitem(
        ocr_eval_mod.OCR_MODEL_PROFILES["vi_v6"],
        "sha256",
        expected_hash,
    )
    monkeypatch.setitem(
        ocr_eval_mod.OCR_MODEL_PROFILES["vi_v6"],
        "min_bytes",
        1024,
    )

    cache_dir = tmp_path / "env_cache"
    monkeypatch.setenv("NOISE_FILTER_CV_OCR_CACHE_DIR", str(cache_dir))

    download_calls = 0

    def _fake_urlopen(req: Any, timeout: float = 60.0) -> io.BytesIO:
        nonlocal download_calls
        _ = (req, timeout)
        download_calls += 1
        return io.BytesIO(payload)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    resolved_1, keys_1 = resolve_ocr_model_paths("vi_v6")
    assert resolved_1 == cache_dir / "rec_vi.onnx"
    assert keys_1 is None
    assert resolved_1.is_file()
    assert download_calls == 1
    assert [p.name for p in cache_dir.iterdir()] == ["rec_vi.onnx"]

    # Second call uses verified cache with zero network traffic
    resolved_2, _ = resolve_ocr_model_paths("vi_v6")
    assert resolved_2 == resolved_1
    assert download_calls == 1


def test_resolve_ocr_model_paths_rejects_corrupted_hash_and_offline_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    valid_payload = b"valid-vi-model-" + b"\x02" * 2048
    expected_hash = hashlib.sha256(valid_payload).hexdigest()
    monkeypatch.setitem(ocr_eval_mod.OCR_MODEL_PROFILES["vi_v6"], "sha256", expected_hash)
    monkeypatch.setitem(ocr_eval_mod.OCR_MODEL_PROFILES["vi_v6"], "min_bytes", 1024)

    cache_dir = tmp_path / "cache"
    # Missing cache with auto_download=False -> FileNotFoundError
    with pytest.raises(FileNotFoundError, match="auto_download=False"):
        resolve_ocr_model_paths("vi_v6", model_cache_dir=cache_dir, auto_download=False)

    # Corrupted download -> RuntimeError and no file committed
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=60.0: io.BytesIO(b"corrupted-" + b"\x00" * 2048),
    )
    with pytest.raises(RuntimeError, match="SHA-256 verification failed"):
        resolve_ocr_model_paths("vi_v6", model_cache_dir=cache_dir, auto_download=True)
    assert not (cache_dir / "rec_vi.onnx").exists()

    # Network failure -> RuntimeError with fallback hint
    def _fail_urlopen(req: Any, timeout: float = 60.0) -> Any:
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(urllib.request, "urlopen", _fail_urlopen)
    with pytest.raises(RuntimeError, match="model_profile='ch_v4'"):
        resolve_ocr_model_paths("vi_v6", model_cache_dir=cache_dir, auto_download=True)

    # Corrupted cache file with auto_download=False -> RuntimeError
    cache_dir.mkdir(parents=True, exist_ok=True)
    bad_file = cache_dir / "rec_vi.onnx"
    bad_file.write_bytes(b"tampered-" + b"\xff" * 2048)
    with pytest.raises(RuntimeError, match="SHA-256 verification"):
        resolve_ocr_model_paths("vi_v6", model_cache_dir=cache_dir, auto_download=False)

    # Corrupted cache file with auto_download=True -> atomically replaced with verified download
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=60.0: io.BytesIO(valid_payload),
    )
    repaired, _ = resolve_ocr_model_paths("vi_v6", model_cache_dir=cache_dir, auto_download=True)
    assert repaired == bad_file
    assert repaired.read_bytes() == valid_payload


def test_ocr_evaluator_passes_resolved_rec_model_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_kwargs: list[dict[str, Any]] = []

    class FakeRapidOCR:
        def __init__(self, **kwargs: Any) -> None:
            captured_kwargs.append(kwargs)

        def __call__(self, img: np.ndarray) -> tuple[Any, float]:
            return None, 0.0

    fake_module = types.ModuleType("rapidocr_onnxruntime")
    fake_module.RapidOCR = FakeRapidOCR  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "rapidocr_onnxruntime", fake_module)

    ev_default = OcrEvaluator()
    assert ev_default.model_profile == "ch_v4"
    assert captured_kwargs[-1] == {}

    model_file = tmp_path / "rec_vi.onnx"
    model_file.write_bytes(b"onnx")
    ev_vi = OcrEvaluator("vi", rec_model_path=model_file)
    assert ev_vi.model_profile == "vi_v6"
    assert captured_kwargs[-1] == {"rec_model_path": str(model_file)}


@pytest.mark.skipif(not _HAS_RAPIDOCR, reason="optional [ocr] extra not installed")
def test_ocr_evaluator_real_vietnamese_diacritics_improvement(tmp_path: Path) -> None:
    import cv2

    docs = ensure_sample_document_images(tmp_path / "docs")
    vi_docs = [p for p in docs if "_vi_" in p.stem]
    assert len(vi_docs) == 2

    ev_ch = OcrEvaluator("ch_v4")
    try:
        ev_vi = OcrEvaluator("vi_v6")
    except RuntimeError as exc:
        pytest.skip(f"PP-OCRv6 vi model unavailable offline: {exc}")

    for vi_doc in vi_docs:
        img = cv2.imread(str(vi_doc), cv2.IMREAD_COLOR)
        gt = vi_doc.with_suffix(".txt").read_text(encoding="utf-8")
        res_ch = ev_ch.evaluate(img, gt)
        res_vi = ev_vi.evaluate(img, gt)

        assert res_vi.cer < res_ch.cer
        assert res_vi.wer < res_ch.wer
        assert res_vi.cer < 0.15
        assert any(ord(ch) > 127 for ch in res_vi.predicted_text)
