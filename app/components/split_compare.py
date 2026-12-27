from __future__ import annotations

import numpy as np
import streamlit as st

from app.utils import build_split_comparison_html, to_display_rgb


def render_split_comparison(
    before_img: np.ndarray,
    after_img: np.ndarray,
    *,
    before_label: str = "Before (Input)",
    after_label: str = "After (Restored)",
    max_height: int = 560,
) -> None:
    """Render an interactive Before/After split-comparison slider frame."""
    after_rgb = to_display_rgb(after_img)
    h, w = after_rgb.shape[:2]
    computed_height = max(260, min(int(max_height), round(720.0 * (h / max(1, w))) + 46))

    html_str = build_split_comparison_html(
        before_img,
        after_img,
        before_label=before_label,
        after_label=after_label,
    )

    if hasattr(st, "iframe"):
        st.iframe(
            html_str,
            width="stretch",
            height=computed_height,
            alt="Interactive Before and After split comparison",
        )
    else:  # pragma: no cover - legacy Streamlit fallback
        import streamlit.components.v1 as components

        components.html(html_str, height=computed_height)
