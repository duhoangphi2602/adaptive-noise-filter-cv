from __future__ import annotations

import streamlit as st

from app.utils import overlay_sp_mask, to_display_rgb
from noise_filter_cv import PipelineResult

_INTERMEDIATE_LABELS: dict[str, str] = {
    "input": "1. Input",
    "burst_merged": "2. Burst Merged",
    "adaptive_median": "3. Adaptive Median (M1)",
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
    """Render X-Ray pipeline stages, telemetry, and optional S&P mask overlay."""
    st.subheader("Pipeline X-Ray & Telemetry")

    noises_str = ", ".join(n.value for n in result.detected_noises) if result.detected_noises else "clean"
    filters_str = " -> ".join(result.applied_filters) if result.applied_filters else "none"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detected Noises", noises_str)
    c2.metric("Estimated Sigma", f"{result.sigma_estimate:.2f}")
    c3.metric("Latency", f"{result.latency_ms:.1f} ms")
    c4.metric("Filters Run", str(len(result.applied_filters)))
    st.caption(f"**Applied Filter Order:** `{filters_str}`")

    intermediates = result.intermediates or {"final": result.image}
    items = list(intermediates.items())

    cols_per_row = min(4, max(1, len(items)))
    for start_idx in range(0, len(items), cols_per_row):
        row_items = items[start_idx : start_idx + cols_per_row]
        cols = st.columns(len(row_items))
        for col, (stage_key, stage_img) in zip(cols, row_items):
            label = _INTERMEDIATE_LABELS.get(stage_key, stage_key)
            if stage_key == "input" and show_sp_overlay and result.sp_mask is not None:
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
            col.image(display_img, caption=caption, use_container_width=True)

    if result.telemetry is not None:
        with st.expander("Pipeline Telemetry (JSON)", expanded=False):
            st.json(result.telemetry)
