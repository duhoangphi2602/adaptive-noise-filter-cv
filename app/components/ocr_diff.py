from __future__ import annotations

import numpy as np
import streamlit as st

from app.state import get_ocr_evaluator
from app.utils import render_ocr_diff_html
from noise_filter_cv.metrics.ocr_eval import compute_cer, compute_wer, diff_ocr_texts


def render_ocr_diff_panel(
    before_img: np.ndarray,
    after_img: np.ndarray,
    *,
    ground_truth: str = "",
    before_label: str = "Input",
    after_label: str = "Final",
) -> None:
    """Render Before vs After OCR confidence, optional CER/WER, and token diff."""
    st.subheader(f"OCR Comparison & Token Diff ({before_label} vs {after_label})")

    evaluator, err_msg = get_ocr_evaluator()
    if evaluator is None:
        st.warning(err_msg or "OCR evaluator is unavailable.")
        return

    try:
        before_text, before_conf, before_boxes = evaluator.run_ocr(before_img)
        after_text, after_conf, after_boxes = evaluator.run_ocr(after_img)
    except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover - defensive runtime guard
        st.error(f"OCR execution failed: {exc}")
        return

    conf_delta = after_conf - before_conf
    gt_clean = ground_truth.strip()

    if gt_clean:
        cer_before = compute_cer(gt_clean, before_text)
        cer_after = compute_cer(gt_clean, after_text)
        wer_before = compute_wer(gt_clean, before_text)
        wer_after = compute_wer(gt_clean, after_text)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(f"{before_label} Conf", f"{before_conf:.3f}")
        m2.metric(f"{after_label} Conf", f"{after_conf:.3f}", delta=f"{conf_delta:+.3f}")
        m3.metric(
            "CER (lower better)",
            f"{cer_after:.3f}",
            delta=f"{cer_after - cer_before:+.3f}",
            delta_color="inverse",
        )
        m4.metric(
            "WER (lower better)",
            f"{wer_after:.3f}",
            delta=f"{wer_after - wer_before:+.3f}",
            delta_color="inverse",
        )
        st.caption(f"Baseline vs Restored: CER `{cer_before:.3f} -> {cer_after:.3f}` | WER `{wer_before:.3f} -> {wer_after:.3f}`")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric(f"{before_label} Conf", f"{before_conf:.3f}", help=f"{len(before_boxes)} text boxes")
        m2.metric(
            f"{after_label} Conf",
            f"{after_conf:.3f}",
            delta=f"{conf_delta:+.3f}",
            help=f"{len(after_boxes)} text boxes",
        )
        m3.metric("Detected Boxes", f"{len(before_boxes)} -> {len(after_boxes)}")

    diff_tokens = diff_ocr_texts(before_text, after_text)
    st.markdown("**Token Diff (Before -> After)**")
    st.markdown(render_ocr_diff_html(diff_tokens), unsafe_allow_html=True)

    with st.expander("Recognized Text Details", expanded=False):
        tc1, tc2 = st.columns(2)
        tc1.markdown(f"**{before_label} OCR Text**")
        tc1.code(before_text or "(empty)", language="text")
        tc2.markdown(f"**{after_label} OCR Text**")
        tc2.code(after_text or "(empty)", language="text")
