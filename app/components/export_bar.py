from __future__ import annotations

from typing import Any

import numpy as np
import streamlit as st

from app.export_utils import (
    build_benchmark_csv_bytes,
    build_benchmark_excel_bytes,
    build_benchmark_json_bytes,
    build_ocr_docx_bytes,
    build_ocr_markdown_report,
    encode_image_jpg,
    encode_image_pdf,
    encode_image_png,
)


def render_image_export_bar(
    image: np.ndarray,
    *,
    filename_stem: str = "restored_document",
    key_prefix: str = "img_export",
) -> None:
    """Render compact PNG / JPG / PDF download buttons for a restored image."""
    st.caption("**Export Restored Image:**")
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        label="Download PNG",
        data=encode_image_png(image),
        file_name=f"{filename_stem}.png",
        mime="image/png",
        key=f"{key_prefix}_dl_png",
        use_container_width=True,
    )
    c2.download_button(
        label="Download JPG",
        data=encode_image_jpg(image),
        file_name=f"{filename_stem}.jpg",
        mime="image/jpeg",
        key=f"{key_prefix}_dl_jpg",
        use_container_width=True,
    )
    c3.download_button(
        label="Download PDF",
        data=encode_image_pdf(image),
        file_name=f"{filename_stem}.pdf",
        mime="application/pdf",
        key=f"{key_prefix}_dl_pdf",
        use_container_width=True,
    )


def render_ocr_export_bar(
    *,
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
    title: str = "OCR Restoration Report",
    filename_stem: str = "ocr_result",
    key_prefix: str = "ocr_export",
) -> None:
    """Render 1-click Quick Copy OCR block and TXT / Markdown / Word (.docx) export buttons."""
    st.markdown("**Quick Copy OCR Result** (hover box → click copy icon)")
    st.code(after_text if after_text.strip() else "(empty)", language="text")

    md_content = build_ocr_markdown_report(
        title=title,
        after_text=after_text,
        before_text=before_text,
        before_conf=before_conf,
        after_conf=after_conf,
        cer_before=cer_before,
        cer_after=cer_after,
        wer_before=wer_before,
        wer_after=wer_after,
        detected_noises=detected_noises,
        applied_filters=applied_filters,
        latency_ms=latency_ms,
    )

    st.caption("**Export OCR Result:**")
    c1, c2, c3 = st.columns(3)
    c1.download_button(
        label="Download TXT",
        data=(after_text or "").encode("utf-8"),
        file_name=f"{filename_stem}.txt",
        mime="text/plain",
        key=f"{key_prefix}_dl_txt",
        use_container_width=True,
    )
    c2.download_button(
        label="Download Markdown",
        data=md_content.encode("utf-8"),
        file_name=f"{filename_stem}.md",
        mime="text/markdown",
        key=f"{key_prefix}_dl_md",
        use_container_width=True,
    )
    try:
        docx_bytes = build_ocr_docx_bytes(
            title=title,
            after_text=after_text,
            before_text=before_text,
            before_conf=before_conf,
            after_conf=after_conf,
            cer_before=cer_before,
            cer_after=cer_after,
            wer_before=wer_before,
            wer_after=wer_after,
            detected_noises=detected_noises,
            applied_filters=applied_filters,
            latency_ms=latency_ms,
            restored_image=restored_image,
        )
        c3.download_button(
            label="Download Word (.docx)",
            data=docx_bytes,
            file_name=f"{filename_stem}.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            key=f"{key_prefix}_dl_docx",
            use_container_width=True,
        )
    except ImportError:
        c3.caption("Word `.docx` requires `python-docx` (`uv sync --extra demo`).")


def render_benchmark_export_bar(
    report: dict[str, Any],
    *,
    key_prefix: str = "bench_export",
) -> None:
    """Render Excel (.xlsx) / CSV / JSON export buttons for a benchmark report."""
    st.caption("**Export Benchmark Report:**")
    c1, c2, c3 = st.columns(3)
    try:
        xlsx_bytes = build_benchmark_excel_bytes(report)
        c1.download_button(
            label="Download Excel (.xlsx)",
            data=xlsx_bytes,
            file_name="benchmark_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{key_prefix}_dl_xlsx",
            use_container_width=True,
        )
    except ImportError:
        c1.caption("Excel `.xlsx` requires `openpyxl` (`uv sync --extra demo`).")

    c2.download_button(
        label="Download CSV",
        data=build_benchmark_csv_bytes(report.get("results", [])),
        file_name="benchmark_report.csv",
        mime="text/csv",
        key=f"{key_prefix}_dl_csv",
        use_container_width=True,
    )
    c3.download_button(
        label="Download JSON",
        data=build_benchmark_json_bytes(report),
        file_name="benchmark_report.json",
        mime="application/json",
        key=f"{key_prefix}_dl_json",
        use_container_width=True,
    )
