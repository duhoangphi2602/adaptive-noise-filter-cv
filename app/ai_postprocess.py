from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any

_DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


def resolve_gemini_api_key(ui_key: str | None = None) -> str:
    """Resolve Gemini API key from explicit UI input or GEMINI_API_KEY env var."""
    if ui_key and ui_key.strip():
        return ui_key.strip()
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _extract_json_payload(raw_response: str) -> dict[str, Any]:
    text = raw_response.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise TypeError("Expected JSON object from Gemini response.")
    return {
        "corrected_text": str(data.get("corrected_text", "")),
        "document_type": str(data.get("document_type", "other")),
        "summary": str(data.get("summary", "")),
        "fields": data.get("fields") if isinstance(data.get("fields"), dict) else {},
        "items": data.get("items") if isinstance(data.get("items"), list) else [],
    }


def enhance_ocr_with_gemini(
    raw_text: str,
    api_key: str,
    *,
    model: str = _DEFAULT_GEMINI_MODEL,
    timeout_sec: float = 25.0,
) -> dict[str, Any]:
    """Use Gemini REST API for Post-OCR Vietnamese/English spelling fix and extraction."""
    cleaned_input = raw_text.strip()
    if not cleaned_input:
        raise ValueError("OCR text is empty; nothing to enhance.")

    resolved_key = resolve_gemini_api_key(api_key)
    if not resolved_key:
        raise ValueError("Gemini API key is required.")

    prompt = (
        "Bạn là trợ lý xử lý tài liệu sau bước OCR (Post-OCR). "
        "Hãy đọc đoạn văn bản OCR thô dưới đây (có thể bị sai dấu tiếng Việt, "
        "nhầm ký tự do ảnh nhiễu) và trả về DUY NHẤT một JSON object hợp lệ với đúng 5 khóa:\n"
        "- corrected_text: chuỗi văn bản đã sửa lỗi chính tả, dấu tiếng Việt và khoảng trắng "
        "dựa theo ngữ cảnh (tuyệt đối không bịa thêm thông tin không có).\n"
        "- document_type: một trong 'invoice', 'note', 'table', 'other'.\n"
        "- summary: tóm tắt ngắn gọn 1 câu bằng tiếng Việt.\n"
        "- fields: object chứa các trường thông tin chính trích xuất được "
        "(ví dụ: Cửa hàng, Ngày, Số phiếu, Tổng tiền, Khách hàng...).\n"
        "- items: mảng các object {name, qty, price} nếu là hóa đơn/bảng, nếu không có trả về [].\n\n"
        f"Văn bản OCR thô:\n{cleaned_input}"
    )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={resolved_key}"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Gemini API HTTP {exc.code}: {err_detail[:300]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Network error calling Gemini API: {exc.reason}") from exc

    candidates = body.get("candidates") or []
    if not candidates:
        raise RuntimeError("Gemini API returned no candidates.")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    if not parts or "text" not in parts[0]:
        raise RuntimeError("Gemini API returned empty text content.")

    return _extract_json_payload(str(parts[0]["text"]))
