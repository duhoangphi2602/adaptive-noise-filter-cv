from __future__ import annotations

import itertools
import weakref
from typing import Any

import numpy as np
import streamlit as st

from app.components.ai_assistant import render_ai_post_ocr_panel
from app.components.export_bar import render_ocr_export_bar
from app.state import get_ocr_evaluator
from app.utils import render_ocr_diff_html
from noise_filter_cv.metrics.ocr_eval import (
    compute_cer,
    compute_wer,
    diff_ocr_texts,
    get_available_ocr_profiles,
)

_OCR_PROFILE_OPTIONS = ["ch_v4", "vi_v6"]

_EVALUATOR_TOKENS: weakref.WeakKeyDictionary[Any, int] = weakref.WeakKeyDictionary()
_EVALUATOR_TOKEN_COUNTER = itertools.count(1)


def _get_evaluator_token(evaluator: Any) -> int:
    try:
        token = _EVALUATOR_TOKENS.get(evaluator)
        if token is None:
            token = next(_EVALUATOR_TOKEN_COUNTER)
            _EVALUATOR_TOKENS[evaluator] = token
        return token
    except TypeError:
        return 0


@st.cache_data(max_entries=12, ttl=300, show_spinner=False)
def _run_cached_ocr(
    image_bytes: bytes,
    shape: tuple[int, ...],
    dtype_str: str,
    model_profile: str,
    evaluator_id: int,
    evaluator_type: str,
    evaluator_token: int,
    _evaluator: Any,
) -> tuple[str, float, list[dict[str, Any]]]:
    """Run OCR on a reconstructed writable array, keyed by image, profile, and evaluator."""
    _ = (model_profile, evaluator_id, evaluator_type, evaluator_token)
    img = np.frombuffer(image_bytes, dtype=np.dtype(dtype_str)).reshape(shape).copy()
    return _evaluator.run_ocr(img)


def _run_ocr_for_image(
    evaluator: Any,
    image: np.ndarray,
    *,
    model_profile: str = "ch_v4",
) -> tuple[str, float, list[dict[str, Any]]]:
    arr = np.ascontiguousarray(image)
    return _run_cached_ocr(
        arr.tobytes(),
        arr.shape,
        str(arr.dtype),
        str(model_profile),
        id(evaluator),
        f"{type(evaluator).__module__}.{type(evaluator).__qualname__}",
        _get_evaluator_token(evaluator),
        _evaluator=evaluator,
    )


def render_ocr_diff_panel(
    before_img: np.ndarray,
    after_img: np.ndarray,
    *,
    ground_truth: str = "",
    before_label: str = "Input",
    after_label: str = "Final",
    detected_noises: list[str] | None = None,
    applied_filters: list[str] | None = None,
    latency_ms: float | None = None,
    filename_stem: str = "ocr_result",
    key_prefix: str = "ocr",
) -> None:
    """Render Before vs After OCR confidence, optional CER/WER, and token diff."""
    st.subheader(f"OCR Comparison & Token Diff ({before_label} vs {after_label})", anchor=False)

    profile_key = f"{key_prefix}_model_profile"
    profile_snapshot_key = f"_{key_prefix}_ocr_profile_snapshot"
    if profile_key not in st.session_state:
        snap_profile = st.session_state.get(profile_snapshot_key)
        if snap_profile in _OCR_PROFILE_OPTIONS:
            st.session_state[profile_key] = snap_profile

    profiles = get_available_ocr_profiles()
    selected_profile = str(
        st.selectbox(
            "OCR Model Profile",
            options=_OCR_PROFILE_OPTIONS,
            index=0,
            format_func=lambda opt: str(profiles.get(opt, {}).get("label", opt)),
            key=profile_key,
            help=(
                "Use default PP-OCRv4 (EN/ZH) or switch to PP-OCRv6 vi for "
                "diacritic-accurate Vietnamese document OCR (auto-downloads ~21 MB once)."
            ),
        )
    )
    st.session_state[profile_snapshot_key] = selected_profile

    if selected_profile == "ch_v4":
        evaluator, err_msg = get_ocr_evaluator()
    else:
        evaluator, err_msg = get_ocr_evaluator(model_profile=selected_profile)
    if evaluator is None:
        st.warning(err_msg or "OCR evaluator is unavailable.")
        return

    try:
        before_text, before_conf, before_boxes = _run_ocr_for_image(
            evaluator, before_img, model_profile=selected_profile
        )
        after_text, after_conf, after_boxes = _run_ocr_for_image(
            evaluator, after_img, model_profile=selected_profile
        )
    except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover - defensive runtime guard
        st.error(f"OCR execution failed: {exc}")
        return

    conf_delta = after_conf - before_conf
    gt_clean = ground_truth.strip()
    cer_before: float | None = None
    cer_after: float | None = None
    wer_before: float | None = None
    wer_after: float | None = None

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
    st.markdown(
        '<div style="font-size:0.82rem;margin-bottom:0.35rem;line-height:1.6;">'
        "<strong>Legend:</strong> "
        '<span style="padding:1px 4px;border:1px solid #cbd5e1;border-radius:3px;">Unchanged</span> '
        '<span style="background:#ffe4e6;color:#b91c1c;text-decoration:line-through;'
        'padding:1px 4px;border-radius:3px;">&minus; Removed</span> '
        '<span style="background:#dcfce7;color:#15803d;font-weight:600;'
        'padding:1px 4px;border-radius:3px;">+ Added</span> '
        '<span style="background:#fef3c7;color:#b45309;padding:1px 4px;border-radius:3px;">'
        '<del style="color:#b91c1c;">before</del> &rarr; <strong>after</strong> Replaced</span>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(render_ocr_diff_html(diff_tokens), unsafe_allow_html=True)

    render_ocr_export_bar(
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
        restored_image=after_img,
        title=f"OCR Restoration Report ({before_label} vs {after_label})",
        filename_stem=filename_stem,
        key_prefix=key_prefix,
    )

    with st.expander("Recognized Text Details", expanded=False):
        tc1, tc2 = st.columns(2)
        tc1.markdown(f"**{before_label} OCR Text**")
        tc1.code(before_text or "(empty)", language="text")
        tc2.markdown(f"**{after_label} OCR Text**")
        tc2.code(after_text or "(empty)", language="text")

    st.divider()
    render_ai_post_ocr_panel(after_text, key_prefix=key_prefix)
