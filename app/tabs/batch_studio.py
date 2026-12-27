from __future__ import annotations

import json
from typing import Any

import streamlit as st

from app.export_utils import build_batch_zip_bytes, encode_multipage_pdf
from app.state import get_ocr_evaluator, run_pipeline_with_ui_settings
from app.utils import (
    estimate_uneven_illumination,
    is_pypdfium2_available,
    load_uploaded_document_pages,
    to_display_rgb,
)
from noise_filter_cv import AdaptiveNoiseFilterPipeline
from noise_filter_cv.metrics.ocr_eval import get_available_ocr_profiles

_PDF_DPI_OPTIONS: list[int] = [150, 200, 300]
_MAX_PAGES_PER_PDF = 50
_OCR_PROFILE_OPTIONS: list[str] = ["ch_v4", "vi_v6"]
_CLAHE_MODE_LABELS: dict[str, str] = {
    "auto": "Auto (Trigger on Low Contrast)",
    "off": "Off (Keep Original Contrast)",
    "on": "Always On (Force Contrast Boost)",
}
_BATCH_SNAPSHOT_KEYS: tuple[str, ...] = (
    "batch_pdf_dpi",
    "batch_perspective",
    "batch_deskew",
    "batch_illumination",
    "batch_clahe_mode",
    "batch_run_ocr",
    "batch_ocr_profile",
)


def _hydrate_batch_snapshot() -> None:
    snapshot = st.session_state.get("_batch_widget_snapshot")
    if not isinstance(snapshot, dict):
        return
    for key in _BATCH_SNAPSHOT_KEYS:
        if key in st.session_state or key not in snapshot:
            continue
        val = snapshot[key]
        if key == "batch_pdf_dpi" and val not in _PDF_DPI_OPTIONS:
            continue
        if key == "batch_clahe_mode" and val not in ("auto", "off", "on"):
            continue
        if key == "batch_ocr_profile" and val not in _OCR_PROFILE_OPTIONS:
            continue
        st.session_state[key] = val


def _save_batch_snapshot() -> None:
    prev = st.session_state.get("_batch_widget_snapshot")
    snapshot: dict[str, Any] = dict(prev) if isinstance(prev, dict) else {}
    for key in _BATCH_SNAPSHOT_KEYS:
        if key in st.session_state:
            snapshot[key] = st.session_state[key]
    st.session_state["_batch_widget_snapshot"] = snapshot


def _build_batch_signature(
    uploaded_files: list[Any],
    *,
    config_dict: dict[str, Any],
    pdf_dpi: int,
    deskew_enabled: bool,
    perspective_enabled: bool,
    illum_enabled: bool,
    clahe_mode: str,
    run_ocr: bool,
    ocr_profile: str,
) -> str:
    files_sig = [(str(f.name), int(f.size)) for f in uploaded_files]
    payload = {
        "files": files_sig,
        "config": config_dict,
        "pdf_dpi": int(pdf_dpi),
        "deskew": bool(deskew_enabled),
        "perspective": bool(perspective_enabled),
        "illumination": bool(illum_enabled),
        "clahe_mode": str(clahe_mode),
        "run_ocr": bool(run_ocr),
        "ocr_profile": str(ocr_profile),
    }
    return json.dumps(payload, sort_keys=True, default=str)


def render(pipeline: AdaptiveNoiseFilterPipeline) -> None:
    """Render Tab 4: Batch & Multi-Page PDF Processing."""
    st.header("Batch & Multi-Page PDF", anchor=False)
    st.caption(
        "Upload multiple document images and/or multi-page PDFs, denoise every page with "
        "optional perspective crop, deskew, illumination normalization, and batch OCR, "
        "then export a combined multi-page PDF or ZIP archive."
    )

    pypdfium2_ok = is_pypdfium2_available()
    default_eval, default_ocr_err = get_ocr_evaluator()
    ocr_available = default_eval is not None
    _hydrate_batch_snapshot()
    if not ocr_available:
        st.session_state["batch_run_ocr"] = False

    controls_col, results_col = st.columns([1.0, 1.5])

    with controls_col:
        uploaded_files = st.file_uploader(
            "Upload Images & Multi-Page PDFs",
            type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff", "pdf"],
            accept_multiple_files=True,
            key="batch_uploader",
            help=(
                "Select one or more image scans (PNG, JPG, BMP, WEBP, TIFF) and/or PDF documents "
                f"(up to {_MAX_PAGES_PER_PDF} pages per PDF)."
            ),
        )

        has_pdf_upload = any(
            str(getattr(f, "name", "")).lower().endswith(".pdf") for f in (uploaded_files or [])
        )
        if not pypdfium2_ok:
            msg = (
                "Optional PDF renderer `pypdfium2` is not installed (`uv sync --extra demo`). "
                "PDF uploads will be skipped with a warning, while image uploads remain supported."
            )
            if has_pdf_upload:
                st.warning(msg)
            else:
                st.info(msg)

        st.markdown("**PDF & Geometry Options**")
        pdf_dpi = st.selectbox(
            "PDF Render DPI",
            options=_PDF_DPI_OPTIONS,
            index=1,
            key="batch_pdf_dpi",
            help="Rasterization resolution when rendering PDF pages before denoising.",
        )

        geo_c1, geo_c2 = st.columns(2)
        perspective_enabled = geo_c1.toggle(
            "Perspective",
            value=False,
            key="batch_perspective",
            help="Detect 4-corner document contour and rectify perspective when present.",
        )
        deskew_enabled = geo_c2.toggle(
            "Deskew",
            value=False,
            key="batch_deskew",
            help="Estimate and straighten ±15° document skew after impulse removal.",
        )

        st.markdown("**Restoration & Batch OCR**")
        rest_c1, rest_c2 = st.columns(2)
        illum_enabled = rest_c1.toggle(
            "Illumination Norm (M2)",
            value=True,
            key="batch_illumination",
            help="Automatically flatten uneven shadows or dark document backgrounds per page.",
        )
        clahe_mode = rest_c2.selectbox(
            "CLAHE Mode",
            options=["auto", "off", "on"],
            index=0,
            format_func=lambda opt: _CLAHE_MODE_LABELS.get(str(opt), str(opt)),
            key="batch_clahe_mode",
            help="`auto` boosts contrast only when page contrast or brightness falls below threshold.",
        )

        profiles = get_available_ocr_profiles()
        ocr_c1, ocr_c2 = st.columns(2)
        run_ocr = ocr_c1.toggle(
            "Run Batch OCR",
            value=False,
            key="batch_run_ocr",
            disabled=not ocr_available,
            help=(
                "Extract text per page and include TXT/MD + combined_ocr.txt in the Batch ZIP."
                if ocr_available
                else (default_ocr_err or "OCR evaluator is unavailable.")
            ),
        )
        ocr_profile = str(
            ocr_c2.selectbox(
                "OCR Model Profile",
                options=_OCR_PROFILE_OPTIONS,
                index=0,
                format_func=lambda opt: str(profiles.get(opt, {}).get("label", opt)),
                key="batch_ocr_profile",
                disabled=not ocr_available,
                help="Choose default PP-OCRv4 (EN/ZH) or PP-OCRv6 vi for Vietnamese diacritics.",
            )
        )

        run_clicked = st.button(
            "Process Batch",
            key="batch_run_btn",
            type="primary",
            width="stretch",
            disabled=not bool(uploaded_files),
            help="Load all uploaded images/PDF pages, run adaptive denoising, and build exports.",
        )

    _save_batch_snapshot()

    with results_col:
        st.subheader("Batch Results & Exports", anchor=False)
        if not uploaded_files:
            st.session_state.pop("batch_studio_results", None)
            st.info(
                "Upload one or more document images or multi-page PDFs on the left, "
                "adjust options, and click **Process Batch**."
            )
            return

        current_sig = _build_batch_signature(
            list(uploaded_files),
            config_dict=pipeline.config,
            pdf_dpi=int(pdf_dpi),
            deskew_enabled=bool(deskew_enabled),
            perspective_enabled=bool(perspective_enabled),
            illum_enabled=bool(illum_enabled),
            clahe_mode=str(clahe_mode),
            run_ocr=bool(run_ocr),
            ocr_profile=ocr_profile,
        )

        if run_clicked:
            raw_files = [(str(f.name), f.getvalue()) for f in uploaded_files]
            with st.spinner("Loading uploaded images and PDF pages..."):
                pages, load_errors = load_uploaded_document_pages(
                    raw_files,
                    pdf_dpi=int(pdf_dpi),
                    max_pages_per_pdf=_MAX_PAGES_PER_PDF,
                )

            if not pages:
                st.session_state.pop("batch_studio_results", None)
                for err in load_errors:
                    st.warning(err)
                st.error("No valid document pages could be loaded from the uploaded files.")
                return

            ocr_eval: Any | None = None
            ocr_banner: str | None = None
            if bool(run_ocr):
                if ocr_profile == "ch_v4":
                    ocr_eval, ocr_banner = get_ocr_evaluator()
                else:
                    ocr_eval, ocr_banner = get_ocr_evaluator(model_profile=ocr_profile)

            processed_pages: list[dict[str, Any]] = []
            summary_rows: list[dict[str, Any]] = []
            export_items: list[dict[str, Any]] = []

            progress = st.progress(0.0, text=f"Processing 0 / {len(pages)} pages...")
            total_pages = len(pages)

            for idx, page in enumerate(pages, start=1):
                page_img = page["image"]
                illum_override = (
                    estimate_uneven_illumination(page_img, is_document=True)
                    if bool(illum_enabled)
                    else False
                )
                step_overrides = {
                    "perspective": bool(perspective_enabled),
                    "deskew": bool(deskew_enabled),
                    "illumination": illum_override,
                }
                result = run_pipeline_with_ui_settings(
                    pipeline,
                    page_img,
                    gaussian_mode="auto",
                    clahe_mode=str(clahe_mode),
                    step_overrides=step_overrides,
                    enable_clahe=None,
                    return_intermediates=True,
                )

                telemetry = result.telemetry or {}
                noises_list = [n.value for n in result.detected_noises]
                filters_list = list(result.applied_filters)
                deskew_angle = float(telemetry.get("deskew_angle_deg", 0.0) or 0.0)
                persp_applied = bool(telemetry.get("perspective_applied", False))

                ocr_text: str | None = None
                ocr_conf: float | None = None
                if ocr_eval is not None:
                    try:
                        ocr_text, ocr_conf, _ = ocr_eval.run_ocr(result.image)
                    except (OSError, RuntimeError, ValueError) as exc:
                        if ocr_banner is None:
                            ocr_banner = f"OCR failed on `{page['label']}`: {exc}"

                processed_pages.append(
                    {
                        "label": page["label"],
                        "source_name": page["source_name"],
                        "page_index": page["page_index"],
                        "before_image": page_img,
                        "after_image": result.image,
                        "ocr_text": ocr_text,
                        "ocr_conf": ocr_conf,
                        "detected_noises": noises_list,
                        "applied_filters": filters_list,
                        "latency_ms": float(result.latency_ms),
                    }
                )
                summary_rows.append(
                    {
                        "Page": page["label"],
                        "Detected Noises": ", ".join(noises_list) if noises_list else "clean",
                        "Applied Filters": " -> ".join(filters_list) if filters_list else "none",
                        "Perspective": "Yes" if persp_applied else "No",
                        "Deskew (°)": round(deskew_angle, 2),
                        "Latency (ms)": round(float(result.latency_ms), 1),
                        "OCR Conf": round(float(ocr_conf), 3) if ocr_conf is not None else None,
                    }
                )
                export_items.append(
                    {
                        "image": result.image,
                        "stem": page["stem"],
                        "source_name": page["source_name"],
                        "page_index": page["page_index"],
                        "label": page["label"],
                        "ocr_text": ocr_text,
                        "ocr_conf": ocr_conf,
                        "detected_noises": noises_list,
                        "applied_filters": filters_list,
                        "latency_ms": float(result.latency_ms),
                        "deskew_angle_deg": deskew_angle,
                        "perspective_applied": persp_applied,
                    }
                )
                progress.progress(
                    idx / total_pages,
                    text=f"Processed {idx} / {total_pages} pages...",
                )
            progress.empty()

            pdf_bytes = encode_multipage_pdf([item["image"] for item in export_items])
            zip_bytes = build_batch_zip_bytes(export_items, include_ocr_md=True)

            st.session_state["batch_studio_results"] = {
                "signature": current_sig,
                "pages": processed_pages,
                "summary_rows": summary_rows,
                "load_errors": load_errors,
                "ocr_banner": ocr_banner,
                "pdf_bytes": pdf_bytes,
                "zip_bytes": zip_bytes,
            }
            st.session_state["batch_preview_idx"] = 0

        stored = st.session_state.get("batch_studio_results")
        if not isinstance(stored, dict) or stored.get("signature") != current_sig:
            if isinstance(stored, dict) and stored.get("signature") != current_sig:
                st.session_state.pop("batch_studio_results", None)
                st.info("Uploaded files or batch options changed. Click **Process Batch** to run.")
            else:
                st.info(
                    f"Ready to process {len(uploaded_files)} file(s). Click **Process Batch** on the left."
                )
            return

        for warn_msg in stored.get("load_errors", []):
            st.warning(warn_msg)
        if stored.get("ocr_banner"):
            st.warning(str(stored["ocr_banner"]))

        stored_pages = stored["pages"]
        summary_rows = stored["summary_rows"]
        total_latency = sum(float(p["latency_ms"]) for p in stored_pages)
        confs = [float(p["ocr_conf"]) for p in stored_pages if p["ocr_conf"] is not None]

        m1, m2, m3 = st.columns(3)
        m1.metric("Pages Processed", str(len(stored_pages)))
        m2.metric("Total Latency", f"{total_latency:.1f} ms")
        m3.metric("Mean OCR Conf", f"{sum(confs) / len(confs):.3f}" if confs else "Off / N/A")

        st.dataframe(summary_rows, width="stretch", hide_index=True)

        st.markdown("**Batch Export Bar**")
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            label="Download Multi-Page PDF",
            data=stored["pdf_bytes"],
            file_name="batch_restored.pdf",
            mime="application/pdf",
            key="batch_dl_pdf",
            width="stretch",
        )
        dl2.download_button(
            label="Download Batch ZIP (PNGs + OCR TXT/MD)",
            data=stored["zip_bytes"],
            file_name="batch_restored.zip",
            mime="application/zip",
            key="batch_dl_zip",
            width="stretch",
        )

        st.divider()
        st.subheader("Page Preview", anchor=False)
        max_idx = len(stored_pages) - 1
        current_idx = int(st.session_state.get("batch_preview_idx", 0))
        if current_idx < 0 or current_idx > max_idx:
            st.session_state["batch_preview_idx"] = 0

        preview_idx = int(
            st.selectbox(
                "Page Preview",
                options=list(range(len(stored_pages))),
                format_func=lambda i: f"{i + 1}. {stored_pages[i]['label']}",
                key="batch_preview_idx",
            )
        )
        selected_page = stored_pages[preview_idx]
        noises_txt = (
            ", ".join(selected_page["detected_noises"])
            if selected_page["detected_noises"]
            else "clean"
        )
        filters_txt = (
            " -> ".join(selected_page["applied_filters"])
            if selected_page["applied_filters"]
            else "none"
        )
        st.caption(
            f"**{selected_page['label']}** | Noises: `{noises_txt}` | "
            f"Filters: `{filters_txt}` | Latency: `{selected_page['latency_ms']:.1f} ms`"
        )

        p_before, p_after = st.columns(2)
        p_before.image(
            to_display_rgb(selected_page["before_image"]),
            caption="Before (Input Page)",
            width="stretch",
        )
        p_after.image(
            to_display_rgb(selected_page["after_image"]),
            caption="After (Restored Page)",
            width="stretch",
        )

        if selected_page["ocr_text"] is not None:
            st.markdown("**Recognized Page OCR Text**")
            st.code(selected_page["ocr_text"] or "(empty)", language="text")
