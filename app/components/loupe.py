from __future__ import annotations

import numpy as np
import streamlit as st

from app.utils import crop_loupe_pair, draw_roi_box


def render_loupe_panel(
    before_img: np.ndarray,
    after_img: np.ndarray,
    *,
    key_prefix: str = "studio",
) -> None:
    """Render synchronized 4x nearest-neighbor magnifier loupe for Before vs After."""
    st.subheader("4x Pixel-Accurate Magnifier Loupe")

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    x_pct = ctrl1.slider(
        "ROI Center X (%)",
        min_value=0,
        max_value=100,
        value=50,
        step=1,
        key=f"{key_prefix}_loupe_x",
    )
    y_pct = ctrl2.slider(
        "ROI Center Y (%)",
        min_value=0,
        max_value=100,
        value=50,
        step=1,
        key=f"{key_prefix}_loupe_y",
    )
    patch_px = ctrl3.selectbox(
        "Patch Size (px)",
        options=[32, 64, 96],
        index=1,
        key=f"{key_prefix}_loupe_patch",
    )

    zoom_before, zoom_after, roi_box = crop_loupe_pair(
        before_img,
        after_img,
        x_pct=float(x_pct),
        y_pct=float(y_pct),
        patch_px=int(patch_px),
        scale=4,
    )
    locator = draw_roi_box(before_img, roi_box)

    col_loc, col_b, col_a = st.columns(3)
    col_loc.image(
        locator,
        caption=f"ROI Locator ({roi_box[0]}:{roi_box[2]}, {roi_box[1]}:{roi_box[3]})",
        use_container_width=True,
    )
    col_b.image(
        zoom_before,
        caption=f"Before (4x, {patch_px}px patch)",
        use_container_width=True,
    )
    col_a.image(
        zoom_after,
        caption=f"After (4x, {patch_px}px patch)",
        use_container_width=True,
    )
