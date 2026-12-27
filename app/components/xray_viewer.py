from __future__ import annotations

import html

import numpy as np
import streamlit as st

from app.utils import explain_pipeline_stages, overlay_sp_mask, to_display_rgb
from noise_filter_cv import PipelineResult

_INTERMEDIATE_LABELS: dict[str, str] = {
    "input": "1. Input",
    "burst_merged": "2. Burst Merged",
    "perspective_corrected": "2a. Perspective Corrected",
    "adaptive_median": "3. Adaptive Median (M1)",
    "deskewed": "2b. Deskewed",
    "gaussian_denoised": "4. Gaussian Denoised",
    "illumination_normalized": "5. Illumination Norm (M2)",
    "clahe": "6. CLAHE (M3)",
    "sharpened": "7. Sharpened",
    "final": "Final Output",
}


def render_xray_panel(
    result: PipelineResult,
    *,
    show_sp_overlay: bool = False,
) -> None:
    """Render X-Ray pipeline stages, stage reasoning, telemetry, and optional S&P overlay."""
    st.subheader("Pipeline X-Ray & Telemetry", anchor=False)

    noises_str = (
        ", ".join(n.value for n in result.detected_noises) if result.detected_noises else "clean"
    )
    filters_str = " -> ".join(result.applied_filters) if result.applied_filters else "none"

    c1, c2, c3, c4 = st.columns([1.6, 0.9, 0.9, 0.8])
    c1.metric("Detected Noises", noises_str)
    c2.metric("Estimated Sigma", f"{result.sigma_estimate:.2f}")
    c3.metric("Latency", f"{result.latency_ms:.1f} ms")
    c4.metric("Filters Run", str(len(result.applied_filters)))
    st.caption(f"**Applied Filter Order:** `{filters_str}`")

    stages = explain_pipeline_stages(result)
    if stages:
        st.markdown("**Stage-by-Stage Reasoning**")
        for start_idx in range(0, len(stages), 3):
            row_stages = stages[start_idx : start_idx + 3]
            stage_cols = st.columns(3)
            for col, stage_info in zip(stage_cols, row_stages):
                stage_name = html.escape(str(stage_info.get("stage", "")))
                status = str(stage_info.get("status", "Skipped"))
                detail = html.escape(str(stage_info.get("detail", "")))
                is_ran = status == "Ran"
                badge_bg = "#dcfce7" if is_ran else "rgba(148, 163, 184, 0.2)"
                badge_fg = "#166534" if is_ran else "inherit"
                border_col = "rgba(34, 197, 94, 0.45)" if is_ran else "rgba(148, 163, 184, 0.35)"
                col.markdown(
                    f"""
                    <div style="padding:0.55rem 0.7rem;border:1px solid {border_col};
                                border-radius:0.5rem;margin-bottom:0.5rem;font-size:0.85rem;
                                line-height:1.35;">
                      <div style="display:flex;justify-content:space-between;align-items:center;
                                  gap:0.4rem;margin-bottom:0.25rem;">
                        <strong>{stage_name}</strong>
                        <span style="padding:0.1rem 0.45rem;border-radius:999px;font-size:0.75rem;
                                     font-weight:600;background:{badge_bg};color:{badge_fg};">
                          {html.escape(status)}
                        </span>
                      </div>
                      <div style="opacity:0.9;">{detail}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    intermediates = result.intermediates or {"final": result.image}
    sp_target_key = "perspective_corrected" if "perspective_corrected" in intermediates else "input"
    items = list(intermediates.items())

    cols_per_row = 3
    for start_idx in range(0, len(items), cols_per_row):
        row_items = items[start_idx : start_idx + cols_per_row]
        cols = st.columns(cols_per_row)
        for col, (stage_key, stage_img) in zip(cols, row_items):
            label = _INTERMEDIATE_LABELS.get(stage_key, stage_key)
            if (
                stage_key == sp_target_key
                and show_sp_overlay
                and result.sp_mask is not None
                and np.asarray(stage_img).shape[:2] == result.sp_mask.shape[:2]
            ):
                display_img = overlay_sp_mask(
                    stage_img,
                    result.sp_mask,
                    alpha=0.5,
                    color=(255, 0, 128),
                )
                flagged = int(result.sp_mask.sum())
                caption = f"{label} (S&P mask: {flagged} px)"
            else:
                display_img = to_display_rgb(stage_img)
                caption = label
            col.image(display_img, caption=caption, width="stretch")

    if result.telemetry is not None:
        with st.expander("Pipeline Telemetry (JSON)", expanded=False):
            st.json(result.telemetry)
