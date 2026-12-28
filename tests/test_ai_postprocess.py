from __future__ import annotations

import json
import urllib.request

import pytest

from app.ai_postprocess import (
    _extract_json_payload,
    enhance_ocr_with_gemini,
    resolve_gemini_api_key,
)


class _DummyHttpResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_resolve_gemini_api_key(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "env-key-123")
    assert resolve_gemini_api_key("  ui-key-456 ") == "ui-key-456"
    assert resolve_gemini_api_key(None) == "env-key-123"


def test_extract_json_payload_handles_fenced_json() -> None:
    raw = '```json\n{"corrected_text": "Xin chào", "document_type": "note", "summary": "Ghi chú", "fields": {"a": "1"}, "items": []}\n```'
    parsed = _extract_json_payload(raw)
    assert parsed["corrected_text"] == "Xin chào"
    assert parsed["document_type"] == "note"
    assert parsed["fields"] == {"a": "1"}
    assert parsed["items"] == []


def test_enhance_ocr_with_gemini_validates_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        enhance_ocr_with_gemini("   ", "fake-key")
    with pytest.raises(ValueError, match="API key"):
        enhance_ocr_with_gemini("Hello", "")


def test_enhance_ocr_with_gemini_mocked(monkeypatch) -> None:
    mock_reply = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "corrected_text": "Cà phê sữa đá 35.000 đ",
                                    "document_type": "invoice",
                                    "summary": "Hóa đơn đồ uống",
                                    "fields": {"Tổng tiền": "35.000 đ"},
                                    "items": [{"name": "Cà phê sữa đá", "qty": "1", "price": "35.000 đ"}],
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=25.0: _DummyHttpResponse(mock_reply))

    res = enhance_ocr_with_gemini("Ca phe sua da 35.000 d", "test-key")
    assert res["document_type"] == "invoice"
    assert res["corrected_text"] == "Cà phê sữa đá 35.000 đ"
    assert res["fields"]["Tổng tiền"] == "35.000 đ"
    assert len(res["items"]) == 1
