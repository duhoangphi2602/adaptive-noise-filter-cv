from __future__ import annotations

import numpy as np
import streamlit as st

from app.utils import (
    crop_loupe_pair,
    default_loupe_zoom,
    draw_roi_box,
    find_bottom_text_roi,
    find_paper_background_roi,
    find_text_focus_roi,
    find_top_text_roi,
    get_loupe_patch_options,
    is_blank_roi,
)


@st.fragment
def render_loupe_panel(
    before_img: np.ndarray,
    after_img: np.ndarray,
    *,
    key_prefix: str = "studio",
    source_token: str | None = None,
) -> None:
    """Render synchronized 2x/4x nearest-neighbor magnifier loupe for Before vs After."""
    st.subheader("Pixel-Accurate Magnifier Loupe")
    st.caption(
        "Inspect nearest-neighbor zoomed pixels side-by-side; jump to text or paper regions "
        "or scrub the ROI sliders."
    )

    x_key = f"{key_prefix}_loupe_x"
    y_key = f"{key_prefix}_loupe_y"
    patch_key = f"{key_prefix}_loupe_patch"
    zoom_key = f"{key_prefix}_loupe_zoom"
    prev_patch_key = f"{key_prefix}_loupe_prev_patch"
    token_state_key = f"{key_prefix}_loupe_last_source_token"

    patch_options = get_loupe_patch_options(after_img.shape)
    default_patch = 64 if 64 in patch_options else patch_options[0]
    if patch_key not in st.session_state:
        st.session_state[patch_key] = default_patch
    elif int(st.session_state[patch_key]) not in patch_options:
        old_val = int(st.session_state[patch_key])
        clamped = max((p for p in patch_options if p <= old_val), default=patch_options[0])
        st.session_state[patch_key] = clamped

    patch_px_init = int(st.session_state[patch_key])

    if (
        zoom_key not in st.session_state
        or st.session_state.get(prev_patch_key) != patch_px_init
        or st.session_state[zoom_key] not in (2, 4)
    ):
        st.session_state[zoom_key] = default_loupe_zoom(patch_px_init)
    st.session_state[prev_patch_key] = patch_px_init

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
        width="stretch",
        help="Jump ROI to the highest text-stroke gradient density region.",
    ):
        auto_x, auto_y = find_text_focus_roi(after_img, patch_px=patch_px_init)
        st.session_state[x_key] = max(0, min(100, int(auto_x)))
        st.session_state[y_key] = max(0, min(100, int(auto_y)))
    if b2.button(
        "Top Text",
        key=f"{key_prefix}_loupe_btn_top",
        width="stretch",
        help="Jump ROI to the strongest text-stroke region in the upper document band.",
    ):
        top_x, top_y = find_top_text_roi(after_img, patch_px=patch_px_init)
        st.session_state[x_key] = max(0, min(100, int(top_x)))
        st.session_state[y_key] = max(0, min(100, int(top_y)))
    if b3.button(
        "Bottom Text",
        key=f"{key_prefix}_loupe_btn_bottom",
        width="stretch",
        help="Jump ROI to the strongest text-stroke region in the lower document band.",
    ):
        bot_x, bot_y = find_bottom_text_roi(after_img, patch_px=patch_px_init)
        st.session_state[x_key] = max(0, min(100, int(bot_x)))
        st.session_state[y_key] = max(0, min(100, int(bot_y)))
    if b4.button(
        "Paper Background",
        key=f"{key_prefix}_loupe_btn_paper",
        width="stretch",
        help="Jump ROI to flat, bright paper background to inspect residual grain or smudging.",
    ):
        paper_x, paper_y = find_paper_background_roi(after_img, patch_px=patch_px_init)
        st.session_state[x_key] = max(0, min(100, int(paper_x)))
        st.session_state[y_key] = max(0, min(100, int(paper_y)))

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns(4)
    x_pct = ctrl1.slider(
        "ROI Center X (%)",
        min_value=0,
        max_value=100,
        step=1,
        key=x_key,
        help="Horizontal center of the magnifier patch as a percentage of image width.",
    )
    y_pct = ctrl2.slider(
        "ROI Center Y (%)",
        min_value=0,
        max_value=100,
        step=1,
        key=y_key,
        help="Vertical center of the magnifier patch as a percentage of image height.",
    )
    patch_px = ctrl3.selectbox(
        "Patch Size (px)",
        options=patch_options,
        key=patch_key,
        help="Side length (32–256 px, clamped to image size) cropped before nearest-neighbor zoom.",
    )
    zoom_scale = ctrl4.selectbox(
        "Zoom",
        options=[2, 4],
        format_func=lambda z: f"{z}x",
        key=zoom_key,
        help="Nearest-neighbor magnification factor (defaults to 4x for <128px, 2x for >=128px).",
    )

    zoom_before, zoom_after, roi_box = crop_loupe_pair(
        before_img,
        after_img,
        x_pct=float(x_pct),
        y_pct=float(y_pct),
        patch_px=int(patch_px),
        scale=int(zoom_scale),
    )
    locator = draw_roi_box(before_img, roi_box)

    if is_blank_roi(after_img, roi_box):
        st.info(
            "Selected ROI sits on a mostly blank background. Click **Auto Text Focus** or move "
            "the ROI onto text strokes to inspect letter sharpness."
        )

    col_loc, col_b, col_a = st.columns(3)
    col_loc.image(
        locator,
        caption=f"ROI Locator ({roi_box[0]}:{roi_box[2]}, {roi_box[1]}:{roi_box[3]})",
        width="stretch",
    )
    col_b.image(
        zoom_before,
        caption=f"Before ({zoom_scale}x, {patch_px}px patch)",
        width="stretch",
    )
    col_a.image(
        zoom_after,
        caption=f"After ({zoom_scale}x, {patch_px}px patch)",
        width="stretch",
    )
