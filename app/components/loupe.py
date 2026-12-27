from __future__ import annotations

import numpy as np
import streamlit as st

from app.utils import crop_loupe_pair, draw_roi_box, find_text_focus_roi


@st.fragment
def render_loupe_panel(
    before_img: np.ndarray,
    after_img: np.ndarray,
    *,
    key_prefix: str = "studio",
    source_token: str | None = None,
) -> None:
    """Render synchronized 4x nearest-neighbor magnifier loupe for Before vs After."""
    st.subheader("4x Pixel-Accurate Magnifier Loupe")

    x_key = f"{key_prefix}_loupe_x"
    y_key = f"{key_prefix}_loupe_y"
    patch_key = f"{key_prefix}_loupe_patch"
    token_state_key = f"{key_prefix}_loupe_last_source_token"

    patch_px_init = int(st.session_state.get(patch_key, 64))
    needs_auto_init = x_key not in st.session_state or y_key not in st.session_state
    token_changed = (
        source_token is not None and st.session_state.get(token_state_key) != source_token
    )
    if needs_auto_init or token_changed:
        auto_x, auto_y = find_text_focus_roi(after_img, patch_px=patch_px_init)
        st.session_state[x_key] = max(0, min(100, int(auto_x)))
        st.session_state[y_key] = max(0, min(100, int(auto_y)))
        if source_token is not None:
            st.session_state[token_state_key] = source_token

    b1, b2, b3, b4 = st.columns(4)
    if b1.button(
        "Auto Text Focus",
        key=f"{key_prefix}_loupe_btn_auto",
        use_container_width=True,
        help="Jump ROI to the highest text-stroke gradient density region.",
    ):
        auto_x, auto_y = find_text_focus_roi(after_img, patch_px=patch_px_init)
        st.session_state[x_key] = max(0, min(100, int(auto_x)))
        st.session_state[y_key] = max(0, min(100, int(auto_y)))
    if b2.button(
        "Header",
        key=f"{key_prefix}_loupe_btn_header",
        use_container_width=True,
        help="Jump ROI to the upper document header region.",
    ):
        st.session_state[x_key] = 35
        st.session_state[y_key] = 15
    if b3.button(
        "Mid-Left",
        key=f"{key_prefix}_loupe_btn_mid",
        use_container_width=True,
        help="Jump ROI to the mid-left body text region.",
    ):
        st.session_state[x_key] = 25
        st.session_state[y_key] = 50
    if b4.button(
        "Lower-Right",
        key=f"{key_prefix}_loupe_btn_lower",
        use_container_width=True,
        help="Jump ROI to the lower-right totals/stamp region.",
    ):
        st.session_state[x_key] = 75
        st.session_state[y_key] = 80

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    x_pct = ctrl1.slider(
        "ROI Center X (%)",
        min_value=0,
        max_value=100,
        step=1,
        key=x_key,
        help="Horizontal center of the 4x magnifier patch as a percentage of image width.",
    )
    y_pct = ctrl2.slider(
        "ROI Center Y (%)",
        min_value=0,
        max_value=100,
        step=1,
        key=y_key,
        help="Vertical center of the 4x magnifier patch as a percentage of image height.",
    )
    patch_px = ctrl3.selectbox(
        "Patch Size (px)",
        options=[32, 64, 96],
        index=1,
        key=patch_key,
        help="Side length (in source pixels) cropped before 4x nearest-neighbor zoom.",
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
