from __future__ import annotations

import cv2
import streamlit as st

from app.components.loupe import render_loupe_panel
from app.components.ocr_diff import render_ocr_diff_panel
from app.components.xray_viewer import render_xray_panel
from app.state import run_pipeline_with_ui_settings
from app.utils import (
    apply_synthetic_degradation,
    decode_uploaded_image,
    load_sample_catalog,
)
from noise_filter_cv import AdaptiveNoiseFilterPipeline


def _init_studio_state() -> None:
    defaults: dict[str, object] = {
        "studio_auto_restore": True,
        "studio_gaussian_mode": "auto",
        "studio_clahe_mode": "auto",
        "studio_override_adaptive_median": True,
        "studio_override_gaussian": True,
        "studio_override_illumination": True,
        "studio_override_clahe_enabled": False,
        "studio_override_clahe_value": False,
        "studio_override_sharpening": True,
        "studio_gt_text": "",
        "studio_last_sample_label": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _apply_auto_restore_preset() -> None:
    if st.session_state.get("studio_auto_restore", False):
        st.session_state["studio_gaussian_mode"] = "auto"
        st.session_state["studio_clahe_mode"] = "auto"
        st.session_state["studio_override_adaptive_median"] = True
        st.session_state["studio_override_gaussian"] = True
        st.session_state["studio_override_illumination"] = True
        st.session_state["studio_override_clahe_enabled"] = False
        st.session_state["studio_override_sharpening"] = True


def render(pipeline: AdaptiveNoiseFilterPipeline) -> None:
    """Render Tab 1: Document Studio & X-Ray."""
    _init_studio_state()
    st.header("Document Studio & X-Ray")

    src_col, deg_col = st.columns([1.2, 1.0])

    with src_col:
        input_source = st.radio(
            "Input Source",
            options=["Sample Image", "Upload Image"],
            horizontal=True,
            key="studio_input_source",
        )

        base_img = None
        if input_source == "Sample Image":
            catalog = load_sample_catalog()
            if not catalog:
                st.warning("No sample images found in `data/raw/`. Switch to Upload Image.")
                return
            labels = [item["label"] for item in catalog]
            selected_label = st.selectbox(
                "Sample Document / Image",
                options=labels,
                index=0,
                key="studio_sample_label",
            )
            selected_item = next(item for item in catalog if item["label"] == selected_label)
            if st.session_state.get("studio_last_sample_label") != selected_label:
                st.session_state["studio_last_sample_label"] = selected_label
                st.session_state["studio_gt_text"] = selected_item["ground_truth"]

            loaded = cv2.imread(str(selected_item["path"]), cv2.IMREAD_UNCHANGED)
            if loaded is None:
                st.error(f"Could not read sample image `{selected_item['path']}`.")
                return
            base_img = loaded
        else:
            uploaded = st.file_uploader(
                "Upload Document or Image",
                type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"],
                key="studio_uploader",
            )
            if uploaded is None:
                st.info("Upload an image file to inspect denoising stages, 4x loupe, and OCR diff.")
                return
            decoded = decode_uploaded_image(uploaded.getvalue())
            if decoded is None:
                st.error(
                    "Could not decode uploaded image. The file appears corrupted or unsupported."
                )
                return
            base_img = decoded

    with deg_col:
        st.markdown("**Synthetic Degradation (Demo)**")
        sp_ratio = st.slider(
            "Salt & Pepper Ratio",
            min_value=0.0,
            max_value=0.30,
            value=0.0,
            step=0.01,
            key="studio_sp_ratio",
        )
        gauss_sigma = st.slider(
            "Gaussian Sigma",
            min_value=0.0,
            max_value=50.0,
            value=0.0,
            step=1.0,
            key="studio_gauss_sigma",
        )
        shadow_mode = st.selectbox(
            "Document Shadow",
            options=["off", "diagonal", "radial"],
            index=0,
            key="studio_shadow_mode",
        )
        deg_seed = st.number_input(
            "Degradation Seed",
            min_value=0,
            max_value=999999,
            value=42,
            step=1,
            key="studio_seed",
        )

    gt_text = st.text_area(
        "Ground-Truth Text (optional, for CER / WER)",
        height=90,
        key="studio_gt_text",
    )

    st.divider()
    st.subheader("Pipeline Controls")

    preset_col, mode_col1, mode_col2, mask_col = st.columns([1.2, 1.0, 1.0, 1.2])
    with preset_col:
        st.toggle(
            "Auto-Restore v0.2.0",
            key="studio_auto_restore",
            on_change=_apply_auto_restore_preset,
            help=(
                "Preset enabling adaptive_median, gaussian, illumination, sharpening, "
                "gaussian_mode='auto', and clahe.mode='auto' (with CLAHE step override off)."
            ),
        )
    with mode_col1:
        gaussian_mode = st.selectbox(
            "gaussian_mode",
            options=["auto", "wiener", "bilateral", "nlm"],
            key="studio_gaussian_mode",
        )
    with mode_col2:
        clahe_mode = st.selectbox(
            "clahe.mode",
            options=["off", "on", "auto"],
            key="studio_clahe_mode",
        )
    with mask_col:
        show_sp_overlay = st.toggle(
            "Overlay S&P Mask on Input",
            value=False,
            key="studio_sp_overlay",
        )

    ov1, ov2, ov3, ov4, ov5, ov6 = st.columns(6)
    override_amf = ov1.toggle("adaptive_median", key="studio_override_adaptive_median")
    override_gauss = ov2.toggle("gaussian", key="studio_override_gaussian")
    override_illum = ov3.toggle("illumination", key="studio_override_illumination")
    override_clahe_enabled = ov4.toggle(
        "Override CLAHE step",
        key="studio_override_clahe_enabled",
        help="When off, clahe.mode ('off' | 'on' | 'auto') decides dynamically.",
    )
    override_clahe_value = ov5.toggle(
        "CLAHE",
        key="studio_override_clahe_value",
        disabled=not bool(override_clahe_enabled),
    )
    override_sharp = ov6.toggle("sharpening", key="studio_override_sharpening")

    degraded_img = apply_synthetic_degradation(
        base_img,
        sp_ratio=float(sp_ratio),
        gaussian_sigma=float(gauss_sigma),
        shadow_mode=str(shadow_mode),
        seed=int(deg_seed),
    )

    step_overrides: dict[str, bool] = {
        "adaptive_median": bool(override_amf),
        "gaussian": bool(override_gauss),
        "illumination": bool(override_illum),
        "sharpening": bool(override_sharp),
    }
    if override_clahe_enabled:
        step_overrides["clahe"] = bool(override_clahe_value)

    result = run_pipeline_with_ui_settings(
        pipeline,
        degraded_img,
        gaussian_mode=str(gaussian_mode),
        clahe_mode=str(clahe_mode),
        step_overrides=step_overrides,
        enable_clahe=None,
        return_intermediates=True,
    )

    st.divider()
    render_xray_panel(result, show_sp_overlay=bool(show_sp_overlay))

    st.divider()
    render_loupe_panel(degraded_img, result.image, key_prefix="studio")

    st.divider()
    render_ocr_diff_panel(
        degraded_img,
        result.image,
        ground_truth=gt_text,
        before_label="Input",
        after_label="Final",
    )
