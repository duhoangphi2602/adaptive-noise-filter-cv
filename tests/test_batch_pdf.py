from __future__ import annotations

import ast
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from app.export_utils import build_batch_zip_bytes, encode_multipage_pdf
from app.utils import (
    is_pypdfium2_available,
    load_uploaded_document_pages,
    render_pdf_pages,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_pdf_bytes(num_pages: int = 3, size: tuple[int, int] = (240, 320)) -> bytes:
    """Create a real in-memory multi-page PDF using Pillow."""
    pages: list[Image.Image] = []
    for idx in range(1, num_pages + 1):
        img = Image.new("RGB", size, color=(248, 248, 248))
        draw = ImageDraw.Draw(img)
        draw.text((24, 36), f"PAGE {idx} INVOICE", fill=(20, 20, 20))
        draw.rectangle([20, 80, size[0] - 20, 120], outline=(40, 40, 40), width=2)
        pages.append(img)

    buf = io.BytesIO()
    pages[0].save(
        buf,
        format="PDF",
        resolution=150.0,
        save_all=True,
        append_images=pages[1:],
    )
    return buf.getvalue()


def _make_sample_png_bytes(label: str = "IMG", size: tuple[int, int] = (120, 160)) -> bytes:
    arr = np.full((size[1], size[0], 3), 240, dtype=np.uint8)
    cv2.putText(arr, label, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def test_render_pdf_pages_and_truncation() -> None:
    assert is_pypdfium2_available() is True

    pdf_bytes = _make_sample_pdf_bytes(num_pages=3)
    pages = render_pdf_pages(pdf_bytes, dpi=150, max_pages=10)
    assert len(pages) == 3
    for p in pages:
        assert p.dtype == np.uint8
        assert p.ndim == 3 and p.shape[2] == 3
        assert p.flags["C_CONTIGUOUS"]
        assert min(p.shape[:2]) >= 100

    limited = render_pdf_pages(pdf_bytes, dpi=150, max_pages=2)
    assert len(limited) == 2

    with pytest.raises(ValueError, match="dpi"):
        render_pdf_pages(pdf_bytes, dpi=10)
    with pytest.raises(ValueError, match="max_pages"):
        render_pdf_pages(pdf_bytes, max_pages=0)
    with pytest.raises(ValueError, match="empty"):
        render_pdf_pages(b"")
    with pytest.raises(ValueError, match="Could not render PDF"):
        render_pdf_pages(b"not-a-valid-pdf-stream")


def test_missing_pypdfium2_graceful_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    assert is_pypdfium2_available() is False

    pdf_bytes = _make_sample_pdf_bytes(num_pages=2)
    with pytest.raises(ImportError, match="pypdfium2"):
        render_pdf_pages(pdf_bytes)

    png_bytes = _make_sample_png_bytes("OK")
    pages, errors = load_uploaded_document_pages(
        [("doc.pdf", pdf_bytes), ("scan.png", png_bytes)],
        pdf_dpi=150,
    )
    assert len(pages) == 1
    assert pages[0]["source_name"] == "scan.png"
    assert pages[0]["stem"] == "scan"
    assert any("pypdfium2" in err for err in errors)


def test_load_uploaded_document_pages_mixed_corrupt_and_truncation() -> None:
    pdf_bytes = _make_sample_pdf_bytes(num_pages=4)
    png_bytes = _make_sample_png_bytes("PAGE_IMG")

    pages, errors = load_uploaded_document_pages(
        [
            ("report.pdf", pdf_bytes),
            ("photo.png", png_bytes),
            ("broken.jpg", b"not-an-image"),
            ("notes.txt", b"plain text"),
        ],
        pdf_dpi=150,
        max_pages_per_pdf=2,
    )
    assert len(pages) == 3  # 2 truncated PDF pages + 1 valid PNG
    assert [p["label"] for p in pages] == [
        "report.pdf — Page 1",
        "report.pdf — Page 2",
        "photo.png",
    ]
    assert [p["stem"] for p in pages] == ["report_p001", "report_p002", "photo"]
    assert any("truncated to first 2 pages" in e for e in errors)
    assert any("broken.jpg" in e for e in errors)
    assert any("Unsupported file format" in e for e in errors)


def test_encode_multipage_pdf_and_roundtrip_count() -> None:
    img_u8 = np.full((80, 100, 3), 235, dtype=np.uint8)
    img_f32 = np.full((80, 100), 0.75, dtype=np.float32)

    pdf_bytes = encode_multipage_pdf([img_u8, img_f32], resolution=150.0)
    assert pdf_bytes.startswith(b"%PDF")

    rendered = render_pdf_pages(pdf_bytes, dpi=150)
    assert len(rendered) == 2

    with pytest.raises(ValueError, match="non-empty"):
        encode_multipage_pdf([])
    with pytest.raises(ValueError, match="resolution"):
        encode_multipage_pdf([img_u8], resolution=0.0)


def test_build_batch_zip_bytes_sanitization_and_contents() -> None:
    img1 = np.full((48, 64, 3), 230, dtype=np.uint8)
    img2 = np.full((48, 64, 3), 210, dtype=np.uint8)

    items: list[dict[str, Any]] = [
        {
            "image": img1,
            "stem": "Hóa đơn 2026",
            "source_name": "Hóa đơn 2026.pdf",
            "page_index": 1,
            "label": "Hóa đơn 2026.pdf — Page 1",
            "ocr_text": "HÓA ĐƠN BÁN LẺ 100.000đ",
            "ocr_conf": 0.96,
            "detected_noises": ["salt_pepper"],
            "applied_filters": ["adaptive_median"],
            "latency_ms": 14.5,
            "deskew_angle_deg": -2.5,
            "perspective_applied": False,
        },
        {
            "image": img2,
            "stem": "../../..",
            "source_name": "weird.png",
            "page_index": 1,
            "label": "weird.png",
            "ocr_text": "TOTAL $42.00",
            "ocr_conf": 0.92,
            "detected_noises": [],
            "applied_filters": [],
            "latency_ms": 3.2,
            "deskew_angle_deg": 0.0,
            "perspective_applied": True,
        },
    ]

    zip_bytes = build_batch_zip_bytes(items, include_ocr_md=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert "ocr/combined_ocr.txt" in names
        assert "images/001_H_a_n_2026.png" in names
        assert "images/002_page.png" in names
        assert "ocr/001_H_a_n_2026.txt" in names
        assert "ocr/001_H_a_n_2026.md" in names
        assert "ocr/002_page.txt" in names
        assert "ocr/002_page.md" in names

        for entry in names:
            assert ".." not in entry and not entry.startswith("/")

        txt1 = zf.read("ocr/001_H_a_n_2026.txt").decode("utf-8")
        assert "HÓA ĐƠN BÁN LẺ 100.000đ" in txt1
        md1 = zf.read("ocr/001_H_a_n_2026.md").decode("utf-8")
        assert "adaptive_median" in md1
        combined = zf.read("ocr/combined_ocr.txt").decode("utf-8")
        assert "HÓA ĐƠN BÁN LẺ 100.000đ" in combined
        assert "TOTAL $42.00" in combined

        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["count"] == 2
        assert manifest["has_ocr"] is True
        assert len(manifest["pages"]) == 2
        assert manifest["pages"][0]["stem"] == "H_a_n_2026"
        assert manifest["pages"][1]["stem"] == "page"

    # Non-ASCII pure stem -> falls back to "page" and omits OCR when ocr_text is None
    no_ocr_zip = build_batch_zip_bytes(
        [{"image": img1, "stem": "HóaĐơn", "ocr_text": None}],
        include_ocr_md=False,
    )
    with zipfile.ZipFile(io.BytesIO(no_ocr_zip), "r") as zf:
        names = set(zf.namelist())
        assert "images/001_H_a_n.png" in names
        assert "ocr/combined_ocr.txt" not in names
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["has_ocr"] is False

    # Purely non-ASCII characters -> stripped stem becomes empty -> falls back to "page"
    pure_non_ascii_zip = build_batch_zip_bytes(
        [{"image": img1, "stem": "あああ", "ocr_text": "HI"}],
        include_ocr_md=False,
    )
    with zipfile.ZipFile(io.BytesIO(pure_non_ascii_zip), "r") as zf:
        names = set(zf.namelist())
        assert "images/001_page.png" in names
        assert "ocr/001_page.txt" in names
        assert "ocr/001_page.md" not in names

    with pytest.raises(ValueError, match="non-empty"):
        build_batch_zip_bytes([])


def test_top_level_import_isolation_for_batch_helpers() -> None:
    forbidden = {"pypdfium2", "streamlit", "plotly", "docx", "openpyxl"}
    for rel_path in ("app/utils.py", "app/export_utils.py"):
        src = (_REPO_ROOT / rel_path).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=rel_path)
        top_roots: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top_roots.add(node.module.split(".")[0])
        assert not (top_roots & forbidden), f"Forbidden top-level imports in {rel_path}: {top_roots & forbidden}"
