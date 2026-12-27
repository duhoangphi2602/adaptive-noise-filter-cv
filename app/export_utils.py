from __future__ import annotations

import csv
import io
import json
import re
import zipfile
from typing import Any

import numpy as np
from PIL import Image

from app.utils import to_display_rgb


def _to_pil_rgb(image: np.ndarray) -> Image.Image:
    """Convert a uint8 or float32 [0, 1] 2D/3D image to a Pillow RGB Image."""
    rgb = to_display_rgb(image)
    return Image.fromarray(rgb, mode="RGB")


def encode_image_png(image: np.ndarray) -> bytes:
    """Encode image to lossless PNG bytes."""
    buf = io.BytesIO()
    _to_pil_rgb(image).save(buf, format="PNG")
    return buf.getvalue()


def encode_image_jpg(image: np.ndarray, quality: int = 92) -> bytes:
    """Encode image to JPEG bytes."""
    buf = io.BytesIO()
    q = max(1, min(100, int(quality)))
    _to_pil_rgb(image).save(buf, format="JPEG", quality=q)
    return buf.getvalue()


def encode_image_pdf(image: np.ndarray, resolution: float = 150.0) -> bytes:
    """Encode image as a single-page PDF using Pillow."""
    buf = io.BytesIO()
    _to_pil_rgb(image).save(buf, format="PDF", resolution=float(resolution))
    return buf.getvalue()


def encode_multipage_pdf(images: list[np.ndarray], *, resolution: float = 150.0) -> bytes:
    """Encode a non-empty list of images into a multi-page PDF via Pillow."""
    if not images:
        raise ValueError("images must be non-empty to encode a multi-page PDF.")
    if float(resolution) <= 0.0:
        raise ValueError(f"resolution must be > 0, got {resolution}")

    pil_pages = [_to_pil_rgb(img) for img in images]
    buf = io.BytesIO()
    first, rest = pil_pages[0], pil_pages[1:]
    first.save(
        buf,
        format="PDF",
        resolution=float(resolution),
        save_all=True,
        append_images=rest,
    )
    return buf.getvalue()


def _sanitize_archive_stem(raw_stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw_stem)).strip("._-")
    return cleaned or "page"


def build_batch_zip_bytes(
    items: list[dict[str, Any]],
    *,
    include_ocr_md: bool = True,
) -> bytes:
    """Build a ZIP archive containing denoised PNGs, optional OCR TXT/MD files, and manifest.json."""
    if not items:
        raise ValueError("items must be non-empty to build a batch ZIP archive.")

    buf = io.BytesIO()
    combined_sections: list[str] = []
    manifest_pages: list[dict[str, Any]] = []

    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for idx, item in enumerate(items, start=1):
            image = item["image"]
            raw_stem = item.get("stem") or item.get("source_name") or f"page_{idx:03d}"
            safe_stem = _sanitize_archive_stem(str(raw_stem))

            img_rel = f"images/{idx:03d}_{safe_stem}.png"
            zf.writestr(img_rel, encode_image_png(image))

            ocr_text = item.get("ocr_text")
            ocr_txt_rel: str | None = None
            ocr_md_rel: str | None = None

            if ocr_text is not None:
                ocr_str = str(ocr_text)
                ocr_txt_rel = f"ocr/{idx:03d}_{safe_stem}.txt"
                zf.writestr(ocr_txt_rel, ocr_str.encode("utf-8"))

                label = str(item.get("label") or item.get("source_name") or safe_stem)
                combined_sections.append(f"=== [{idx:03d}] {label} ===\n{ocr_str}")

                if include_ocr_md:
                    ocr_md_rel = f"ocr/{idx:03d}_{safe_stem}.md"
                    md_report = build_ocr_markdown_report(
                        title=f"Batch Page {idx:03d}: {label}",
                        after_text=ocr_str,
                        after_conf=item.get("ocr_conf"),
                        detected_noises=item.get("detected_noises"),
                        applied_filters=item.get("applied_filters"),
                        latency_ms=item.get("latency_ms"),
                    )
                    zf.writestr(ocr_md_rel, md_report.encode("utf-8"))

            manifest_pages.append(
                {
                    "index": idx,
                    "source_name": item.get("source_name"),
                    "page_index": item.get("page_index", idx),
                    "label": item.get("label") or safe_stem,
                    "stem": safe_stem,
                    "image_path": img_rel,
                    "ocr_txt_path": ocr_txt_rel,
                    "ocr_md_path": ocr_md_rel,
                    "ocr_conf": item.get("ocr_conf"),
                    "detected_noises": item.get("detected_noises"),
                    "applied_filters": item.get("applied_filters"),
                    "latency_ms": item.get("latency_ms"),
                    "deskew_angle_deg": item.get("deskew_angle_deg"),
                    "perspective_applied": item.get("perspective_applied"),
                }
            )

        if combined_sections:
            zf.writestr(
                "ocr/combined_ocr.txt",
                ("\n\n".join(combined_sections) + "\n").encode("utf-8"),
            )

        manifest = {
            "count": len(items),
            "has_ocr": bool(combined_sections),
            "pages": manifest_pages,
        }
        zf.writestr("manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False).encode("utf-8"))

    return buf.getvalue()


def _format_metric(val: float | None, precision: int = 3) -> str:
    if val is None:
        return "N/A"
    return f"{float(val):.{precision}f}"


def build_ocr_markdown_report(
    *,
    title: str,
    after_text: str,
    before_text: str = "",
    before_conf: float | None = None,
    after_conf: float | None = None,
    cer_before: float | None = None,
    cer_after: float | None = None,
    wer_before: float | None = None,
    wer_after: float | None = None,
    detected_noises: list[str] | None = None,
    applied_filters: list[str] | None = None,
    latency_ms: float | None = None,
) -> str:
    """Build a structured Markdown report for OCR restoration output."""
    noises_str = ", ".join(detected_noises) if detected_noises else "N/A"
    filters_str = " -> ".join(applied_filters) if applied_filters else "none"
    latency_str = f"{float(latency_ms):.1f} ms" if latency_ms is not None else "N/A"

    lines = [
        f"# {title}",
        "",
        "## Processing Summary",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Detected Noises | `{noises_str}` |",
        f"| Applied Filters | `{filters_str}` |",
        f"| Latency | {latency_str} |",
        f"| OCR Confidence (Before -> After) | {_format_metric(before_conf)} -> {_format_metric(after_conf)} |",
    ]
    if cer_before is not None or cer_after is not None:
        lines.append(
            f"| CER (Before -> After) | {_format_metric(cer_before)} -> {_format_metric(cer_after)} |"
        )
    if wer_before is not None or wer_after is not None:
        lines.append(
            f"| WER (Before -> After) | {_format_metric(wer_before)} -> {_format_metric(wer_after)} |"
        )

    lines.extend(
        [
            "",
            "## Recognized Text (After Restoration)",
            "",
            "```text",
            after_text if after_text.strip() else "(empty)",
            "```",
        ]
    )
    if before_text:
        lines.extend(
            [
                "",
                "## Recognized Text (Before Restoration)",
                "",
                "```text",
                before_text,
                "```",
            ]
        )
    return "\n".join(lines) + "\n"


def build_ocr_docx_bytes(
    *,
    title: str,
    after_text: str,
    before_text: str = "",
    before_conf: float | None = None,
    after_conf: float | None = None,
    cer_before: float | None = None,
    cer_after: float | None = None,
    wer_before: float | None = None,
    wer_after: float | None = None,
    detected_noises: list[str] | None = None,
    applied_filters: list[str] | None = None,
    latency_ms: float | None = None,
    restored_image: np.ndarray | None = None,
) -> bytes:
    """Build a Word (.docx) report with metadata table, OCR text, and optional restored image.

    Uses lazy import of ``python-docx`` so core CI remains isolated from ``[demo]``.
    """
    try:
        from docx import Document
        from docx.shared import Inches
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'python-docx' is not installed. Run: uv sync --extra demo"
        ) from exc

    doc = Document()
    doc.add_heading(title, level=1)

    noises_str = ", ".join(detected_noises) if detected_noises else "N/A"
    filters_str = " -> ".join(applied_filters) if applied_filters else "none"
    latency_str = f"{float(latency_ms):.1f} ms" if latency_ms is not None else "N/A"

    summary_rows = [
        ("Detected Noises", noises_str),
        ("Applied Filters", filters_str),
        ("Latency", latency_str),
        ("OCR Confidence (Before -> After)", f"{_format_metric(before_conf)} -> {_format_metric(after_conf)}"),
    ]
    if cer_before is not None or cer_after is not None:
        summary_rows.append(
            ("CER (Before -> After)", f"{_format_metric(cer_before)} -> {_format_metric(cer_after)}")
        )
    if wer_before is not None or wer_after is not None:
        summary_rows.append(
            ("WER (Before -> After)", f"{_format_metric(wer_before)} -> {_format_metric(wer_after)}")
        )

    doc.add_heading("Processing Summary", level=2)
    table = doc.add_table(rows=1, cols=2)
    table.style = "Light Grid Accent 1"
    hdr = table.rows[0].cells
    hdr[0].text = "Field"
    hdr[1].text = "Value"
    for field, val in summary_rows:
        row_cells = table.add_row().cells
        row_cells[0].text = field
        row_cells[1].text = val

    if restored_image is not None:
        doc.add_heading("Restored Image", level=2)
        img_buf = io.BytesIO(encode_image_png(restored_image))
        doc.add_picture(img_buf, width=Inches(5.8))

    doc.add_heading("Recognized Text (After Restoration)", level=2)
    doc.add_paragraph(after_text if after_text.strip() else "(empty)")

    if before_text:
        doc.add_heading("Recognized Text (Before Restoration)", level=2)
        doc.add_paragraph(before_text)

    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()


def build_benchmark_csv_bytes(results: list[dict[str, Any]]) -> bytes:
    """Serialize benchmark results to UTF-8 CSV with BOM for direct Excel compatibility."""
    if not results:
        return b"\xef\xbb\xbf"

    fieldnames: list[str] = []
    for row in results:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)

    text_buf = io.StringIO()
    writer = csv.DictWriter(text_buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    for row in results:
        writer.writerow(row)
    return text_buf.getvalue().encode("utf-8-sig")


def build_benchmark_json_bytes(report: dict[str, Any]) -> bytes:
    """Serialize full benchmark report dictionary to formatted UTF-8 JSON bytes."""
    return json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")


def _autosize_sheet_columns(ws: Any, max_width: int = 44) -> None:
    for col_cells in ws.columns:
        max_len = 0
        col_letter = col_cells[0].column_letter
        for cell in col_cells:
            val_len = len(str(cell.value)) if cell.value is not None else 0
            max_len = max(max_len, val_len)
        ws.column_dimensions[col_letter].width = min(max_width, max(10, max_len + 2))


def build_benchmark_excel_bytes(report: dict[str, Any]) -> bytes:
    """Build a multi-sheet Excel (.xlsx) workbook from a benchmark report dict.

    Uses lazy import of ``openpyxl`` so core CI remains isolated from ``[demo]``.
    """
    try:
        import openpyxl
        from openpyxl.styles import Font
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'openpyxl' is not installed. Run: uv sync --extra demo"
        ) from exc

    wb = openpyxl.Workbook()
    bold_font = Font(bold=True)

    # Sheet 1: Summary metadata
    ws_summary = wb.active
    ws_summary.title = "Summary"
    ws_summary.append(["Key", "Value"])
    ws_summary["A1"].font = bold_font
    ws_summary["B1"].font = bold_font

    eval_imgs = report.get("eval_images", [])
    eval_docs = report.get("eval_document_images", [])
    summary_pairs = [
        ("schema_version", str(report.get("schema_version", "unknown"))),
        ("seed", report.get("seed", "")),
        ("quick", bool(report.get("quick", False))),
        ("ocr_engine", str(report.get("ocr_engine") or "off")),
        ("eval_images_count", len(eval_imgs)),
        ("eval_images", ", ".join(str(x) for x in eval_imgs)),
        ("eval_document_images_count", len(eval_docs)),
        ("eval_document_images", ", ".join(str(x) for x in eval_docs)),
        ("result_rows", len(report.get("results", []))),
    ]
    for k, v in summary_pairs:
        ws_summary.append([k, v])
    _autosize_sheet_columns(ws_summary)

    # Sheet 2: Full_Results
    ws_results = wb.create_sheet(title="Full_Results")
    results: list[dict[str, Any]] = report.get("results", [])
    if results:
        headers: list[str] = []
        for row in results:
            for key in row:
                if key not in headers:
                    headers.append(key)
        ws_results.append(headers)
        for cell in ws_results[1]:
            cell.font = bold_font
        for row in results:
            ws_results.append([row.get(h) for h in headers])
        _autosize_sheet_columns(ws_results)

    # Sheet 3: OCR_By_Language (optional)
    ocr_by_lang = report.get("ocr_by_language")
    if isinstance(ocr_by_lang, dict) and ocr_by_lang:
        ws_lang = wb.create_sheet(title="OCR_By_Language")
        lang_headers = [
            "language",
            "method",
            "count",
            "mean_cer",
            "mean_wer",
            "mean_ocr_confidence",
            "documents",
        ]
        ws_lang.append(lang_headers)
        for cell in ws_lang[1]:
            cell.font = bold_font
        for lang_key, section in ocr_by_lang.items():
            if not isinstance(section, dict):
                continue
            docs_str = ", ".join(str(d) for d in section.get("documents", []))
            summary_map = section.get("summary_by_method", {})
            if isinstance(summary_map, dict):
                for method, vals in summary_map.items():
                    if not isinstance(vals, dict):
                        continue
                    ws_lang.append(
                        [
                            str(lang_key),
                            str(method),
                            vals.get("count"),
                            vals.get("mean_cer"),
                            vals.get("mean_wer"),
                            vals.get("mean_ocr_confidence"),
                            docs_str,
                        ]
                    )
        _autosize_sheet_columns(ws_lang)

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()
