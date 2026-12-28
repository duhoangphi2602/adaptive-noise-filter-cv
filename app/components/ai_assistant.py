from __future__ import annotations

import hashlib
import json

import streamlit as st

from app.ai_postprocess import enhance_ocr_with_gemini, resolve_gemini_api_key


def render_ai_post_ocr_panel(
    after_text: str,
    *,
    key_prefix: str = "studio_ocr",
) -> None:
    """Render optional Gemini AI Post-OCR Correction & Structured Extraction panel."""
    st.markdown("**AI Post-OCR Assistant (Spelling Fix & Receipt Extraction)**")
    st.caption(
        "Optional LLM step: fixes residual OCR diacritic/spelling typos and extracts "
        "structured fields (store, date, items, total) from the restored OCR text."
    )

    api_col, btn_col = st.columns([2.4, 1.0])
    user_key = api_col.text_input(
        "Gemini API Key (or set GEMINI_API_KEY env var)",
        type="password",
        key=f"{key_prefix}_gemini_key",
        placeholder="Paste Gemini API key from aistudio.google.com...",
    )
    resolved_key = resolve_gemini_api_key(user_key)
    btn_col.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
    run_clicked = btn_col.button(
        "Run AI Fix & Extract",
        key=f"{key_prefix}_ai_run_btn",
        width="stretch",
        disabled=(not after_text.strip() or not resolved_key),
    )

    if not after_text.strip():
        st.info("No OCR text detected on the restored image to enhance.")
        return

    if not resolved_key:
        st.info("Enter a Gemini API key above (or set `GEMINI_API_KEY`) to enable AI Post-OCR.")
        return

    text_hash = hashlib.sha256(after_text.encode("utf-8")).hexdigest()[:12]
    state_key = f"{key_prefix}_ai_result"
    hash_key = f"{key_prefix}_ai_text_hash"

    if run_clicked:
        with st.spinner("Running Gemini Post-OCR correction & structured extraction..."):
            try:
                ai_res = enhance_ocr_with_gemini(after_text, resolved_key)
                st.session_state[state_key] = ai_res
                st.session_state[hash_key] = text_hash
            except (ValueError, TypeError, RuntimeError, json.JSONDecodeError) as exc:
                st.error(f"AI Post-OCR failed: {exc}")
                return

    if st.session_state.get(hash_key) != text_hash:
        return

    ai_res = st.session_state.get(state_key)
    if not isinstance(ai_res, dict):
        return

    doc_type = ai_res.get("document_type", "other")
    summary = ai_res.get("summary", "")
    if summary:
        st.success(f"**Document Type:** `{doc_type}` — {summary}")

    left_col, right_col = st.columns(2)
    with left_col:
        st.markdown("**AI-Corrected Text**")
        corrected = str(ai_res.get("corrected_text", ""))
        st.code(corrected or "(empty)", language="text")
        if corrected:
            st.download_button(
                "Download Corrected TXT",
                data=corrected.encode("utf-8"),
                file_name="ai_corrected_ocr.txt",
                mime="text/plain",
                key=f"{key_prefix}_ai_dl_txt",
            )

    with right_col:
        st.markdown("**Extracted Structured Fields**")
        fields = ai_res.get("fields") or {}
        if isinstance(fields, dict) and fields:
            field_rows = [{"Field": str(k), "Value": str(v)} for k, v in fields.items()]
            st.dataframe(field_rows, width="stretch", hide_index=True)
        else:
            st.caption("No key-value fields extracted.")

        items = ai_res.get("items") or []
        if isinstance(items, list) and items:
            st.markdown("**Line Items**")
            st.dataframe(items, width="stretch", hide_index=True)

    with st.expander("Raw AI JSON Output", expanded=False):
        st.code(json.dumps(ai_res, ensure_ascii=False, indent=2), language="json")
