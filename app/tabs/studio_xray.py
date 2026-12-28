from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import streamlit as st

from app.components.export_bar import render_image_export_bar
from app.components.loupe import render_loupe_panel
from app.components.ocr_diff import render_ocr_diff_panel
from app.components.split_compare import render_split_comparison
from app.components.xray_viewer import render_xray_panel
from app.state import run_pipeline_with_ui_settings
from app.utils import (
    apply_synthetic_degradation,
    decode_uploaded_image,
    estimate_uneven_illumination,
    get_studio_presets,
    load_sample_catalog,
    overlay_sp_mask,
    resolve_studio_step_overrides,
    to_display_rgb,
)
from noise_filter_cv import AdaptiveNoiseFilterPipeline

_STUDIO_STEPS: tuple[str, ...] = (
    "perspective",
    "deskew",
    "adaptive_median",
    "gaussian",
    "illumination",
    "clahe",
    "sharpening",
)
_DEFAULT_PRESET = "Demo: Mixed Noise + Shadow"
_SHADOW_LABELS: dict[str, str] = {
    "off": "Off (No Shadow)",
    "diagonal": "Diagonal Desk-Lamp Shadow",
    "radial": "Radial Low-Light Vignette",
}
_GAUSSIAN_MODE_LABELS: dict[str, str] = {
    "auto": "Auto (Adaptive σ Router)",
    "hybrid_auto": "Hybrid Auto (DIP + Finetuned ONNX)",
    "wiener": "Wiener (Light Noise)",
    "bilateral": "Bilateral (Edge-Preserving)",
    "nlm": "Non-Local Means (Strong Noise)",
    "hybrid_onnx": "Hybrid ONNX (Finetuned VI Doc)",
}
_CLAHE_MODE_LABELS: dict[str, str] = {
    "auto": "Auto (Trigger on Low Contrast)",
    "off": "Off (Keep Original Contrast)",
    "on": "Always On (Force Contrast Boost)",
}
_STUDIO_SNAPSHOT_KEYS: tuple[str, ...] = (
    "studio_preset",
    "studio_input_source",
    "studio_sample_label",
    "studio_sp_ratio",
    "studio_gauss_sigma",
    "studio_shadow_mode",
    "studio_seed",
    "studio_auto_restore",
    "studio_gaussian_mode",
    "studio_clahe_mode",
    "studio_sp_overlay",
    *(f"studio_step_{step}" for step in _STUDIO_STEPS),
    "studio_gt_text",
    "studio_hero_view_mode",
)


def _hydrate_studio_snapshot(
    presets: dict[str, dict[str, Any]],
    catalog: list[dict[str, Any]],
) -> None:
    snapshot = st.session_state.get("_studio_widget_snapshot")
    if not isinstance(snapshot, dict):
        return
    valid_labels = {item["label"] for item in catalog}
    for key in _STUDIO_SNAPSHOT_KEYS:
        if key in st.session_state or key not in snapshot:
            continue
        val = snapshot[key]
        if key == "studio_preset" and val not in presets:
            continue
        if key == "studio_input_source" and val not in ("Sample Image", "Upload Image"):
            continue
        if key == "studio_sample_label" and (not valid_labels or val not in valid_labels):
            continue
        if key == "studio_hero_view_mode" and val not in ("Side-by-Side", "Split Comparison"):
            continue
        st.session_state[key] = val


def _save_studio_snapshot() -> None:
    prev = st.session_state.get("_studio_widget_snapshot")
    snapshot: dict[str, Any] = dict(prev) if isinstance(prev, dict) else {}
    for key in _STUDIO_SNAPSHOT_KEYS:
        if key in st.session_state:
            snapshot[key] = st.session_state[key]
    st.session_state["_studio_widget_snapshot"] = snapshot


def _find_sample_item(catalog: list[dict[str, Any]], sample_prefix: str) -> dict[str, Any]:
    for item in catalog:
        if item["name"] == sample_prefix or str(item["name"]).startswith(sample_prefix):
            return item
    return catalog[0]


def _apply_studio_preset(
    preset_name: str,
    presets: dict[str, dict[str, Any]],
    catalog: list[dict[str, Any]],
) -> None:
    cfg = presets[preset_name]
    st.session_state["studio_preset"] = preset_name
    st.session_state["studio_applied_preset"] = preset_name
    st.session_state["studio_last_builtin_preset"] = preset_name
    st.session_state["studio_input_source"] = "Sample Image"
    st.session_state["studio_sp_ratio"] = float(cfg["sp_ratio"])
    st.session_state["studio_gauss_sigma"] = float(cfg["gauss_sigma"])
    st.session_state["studio_shadow_mode"] = str(cfg["shadow_mode"])
    st.session_state["studio_seed"] = int(cfg["seed"])
    st.session_state["studio_auto_restore"] = bool(cfg["auto_restore"])
    st.session_state["studio_gaussian_mode"] = str(cfg["gaussian_mode"])
    st.session_state["studio_clahe_mode"] = str(cfg["clahe_mode"])
    step_mode = str(cfg.get("steps", "Auto"))
    for step in _STUDIO_STEPS:
        st.session_state[f"studio_step_{step}"] = step_mode
    if "studio_sp_overlay" not in st.session_state:
        st.session_state["studio_sp_overlay"] = False

    if catalog:
        matched = _find_sample_item(catalog, str(cfg["sample_prefix"]))
        st.session_state["studio_sample_label"] = matched["label"]
        st.session_state["studio_last_sample_label"] = matched["label"]
        st.session_state["studio_gt_text"] = matched["ground_truth"]


def _sync_studio_preset_state(
    presets: dict[str, dict[str, Any]],
    catalog: list[dict[str, Any]],
) -> None:
    if "studio_applied_preset" not in st.session_state:
        _apply_studio_preset(_DEFAULT_PRESET, presets, catalog)
        return

    if bool(st.session_state.get("studio_reset_preset")):
        target = str(st.session_state.get("studio_preset", _DEFAULT_PRESET))
        if target == "Custom" or target not in presets:
            target = str(st.session_state.get("studio_last_builtin_preset", _DEFAULT_PRESET))
        _apply_studio_preset(target, presets, catalog)
        return

    current_preset = str(st.session_state.get("studio_preset", _DEFAULT_PRESET))
    applied_preset = str(st.session_state.get("studio_applied_preset", _DEFAULT_PRESET))

    if current_preset != applied_preset:
        if current_preset != "Custom" and current_preset in presets:
            _apply_studio_preset(current_preset, presets, catalog)
        else:
            st.session_state["studio_applied_preset"] = "Custom"
        return

    if applied_preset != "Custom" and applied_preset in presets:
        cfg = presets[applied_preset]
        expected_sample = (
            _find_sample_item(catalog, str(cfg["sample_prefix"]))["label"] if catalog else None
        )
        diverged = (
            st.session_state.get("studio_input_source") != "Sample Image"
            or abs(float(st.session_state.get("studio_sp_ratio", 0.0)) - float(cfg["sp_ratio"]))
            > 1e-6
            or abs(
                float(st.session_state.get("studio_gauss_sigma", 0.0)) - float(cfg["gauss_sigma"])
            )
            > 1e-6
            or st.session_state.get("studio_shadow_mode") != str(cfg["shadow_mode"])
            or int(st.session_state.get("studio_seed", 42)) != int(cfg["seed"])
            or bool(st.session_state.get("studio_auto_restore", True)) != bool(cfg["auto_restore"])
            or st.session_state.get("studio_gaussian_mode") != str(cfg["gaussian_mode"])
            or st.session_state.get("studio_clahe_mode") != str(cfg["clahe_mode"])
            or any(
                st.session_state.get(f"studio_step_{step}") != str(cfg.get("steps", "Auto"))
                for step in _STUDIO_STEPS
            )
            or (
                expected_sample is not None
                and st.session_state.get("studio_sample_label") != expected_sample
            )
        )
        if diverged:
            st.session_state["studio_preset"] = "Custom"
            st.session_state["studio_applied_preset"] = "Custom"


def _on_auto_restore_change() -> None:
    if bool(st.session_state.get("studio_auto_restore", True)):
        st.session_state["studio_gaussian_mode"] = "auto"
        st.session_state["studio_clahe_mode"] = "auto"
        for step in _STUDIO_STEPS:
            st.session_state[f"studio_step_{step}"] = "Auto"
    else:
        for step in _STUDIO_STEPS:
            st.session_state[f"studio_step_{step}"] = "Off"


def _on_quick_perspective_change() -> None:
    val = bool(st.session_state.get("studio_quick_perspective", False))
    st.session_state["studio_step_perspective"] = "Force On" if val else "Auto"


def _on_quick_deskew_change() -> None:
    val = bool(st.session_state.get("studio_quick_deskew", False))
    st.session_state["studio_step_deskew"] = "Force On" if val else "Auto"


def render(pipeline: AdaptiveNoiseFilterPipeline) -> None:
    """Render Tab 1: Document Studio & X-Ray."""
    st.header("Document Studio & X-Ray", anchor=False)
    st.caption(
        "Pick a demo preset or upload a document, inspect the live Before vs Restored preview "
        "immediately on the right, then dive into the 4x loupe, filter reasoning, and OCR diff."
    )

    presets = get_studio_presets()
    catalog = load_sample_catalog()
    _hydrate_studio_snapshot(presets, catalog)
    _sync_studio_preset_state(presets, catalog)

    controls_col, preview_col = st.columns([1.0, 1.45])

    base_img: np.ndarray | None = None
    selected_category = "document"
    source_token = "sample:none"
    preview_notice_kind: str | None = None
    preview_notice_msg = ""

    with controls_col:
        preset_col, reset_col = st.columns([2.2, 1.0])
        preset_col.selectbox(
            "Instructor Demo Preset",
            options=list(presets.keys()),
            key="studio_preset",
            help=(
                "Load a curated sample + noise + adaptive pipeline preset. "
                "Editing any parameter below automatically switches this selector to Custom."
            ),
        )
        reset_col.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        reset_col.button(
            "Reset to Preset",
            key="studio_reset_preset",
            width="stretch",
            help="Restore all sliders and adaptive pipeline controls to the active preset.",
        )

        input_source = st.radio(
            "Input Source",
            options=["Sample Image", "Upload Image"],
            horizontal=True,
            key="studio_input_source",
            help="Use a built-in document/natural image or upload your own PNG/JPG/TIFF file.",
        )

        if input_source == "Sample Image":
            if not catalog:
                preview_notice_kind = "warning"
                preview_notice_msg = (
                    "No sample images found in `data/raw/`. Switch to **Upload Image**."
                )
            else:
                labels = [item["label"] for item in catalog]
                selected_label = st.selectbox(
                    "Sample Document / Image",
                    options=labels,
                    key="studio_sample_label",
                    help="Built-in English/Vietnamese document scans and natural benchmark images.",
                )
                selected_item = next(item for item in catalog if item["label"] == selected_label)
                selected_category = str(selected_item["category"])
                source_token = f"sample:{selected_item['name']}"
                if st.session_state.get("studio_last_sample_label") != selected_label:
                    st.session_state["studio_last_sample_label"] = selected_label
                    st.session_state["studio_gt_text"] = selected_item["ground_truth"]

                loaded = cv2.imread(str(selected_item["path"]), cv2.IMREAD_UNCHANGED)
                if loaded is None:
                    preview_notice_kind = "error"
                    preview_notice_msg = f"Could not read sample image `{selected_item['path']}`."
                else:
                    base_img = loaded
        else:
            uploaded = st.file_uploader(
                "Upload Document or Image",
                type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"],
                key="studio_uploader",
                help="Upload a document scan or photo (PNG, JPG, BMP, WEBP, TIFF).",
            )
            if uploaded is None:
                preview_notice_kind = "info"
                preview_notice_msg = (
                    "Upload an image file on the left (or switch back to **Sample Image**) "
                    "to inspect denoising stages, 4x loupe, and OCR diff."
                )
            else:
                decoded = decode_uploaded_image(uploaded.getvalue())
                if decoded is None:
                    preview_notice_kind = "error"
                    preview_notice_msg = (
                        "Could not decode uploaded image. The file appears corrupted or unsupported."
                    )
                else:
                    base_img = decoded
                    selected_category = "document"
                    source_token = f"upload:{uploaded.name}:{uploaded.size}"

        st.markdown("**Synthetic Degradation (Demo)**")
        sp_ratio = st.slider(
            "Salt & Pepper Impulse Ratio",
            min_value=0.0,
            max_value=0.30,
            step=0.01,
            key="studio_sp_ratio",
            help="Proportion of black/white impulse pixels injected into the input image.",
        )
        gauss_sigma = st.slider(
            "Sensor Noise Strength (σ)",
            min_value=0.0,
            max_value=50.0,
            step=1.0,
            key="studio_gauss_sigma",
            help="Zero-mean Gaussian sensor noise standard deviation (0–255 scale).",
        )
        deg_c1, deg_c2 = st.columns([1.4, 1.0])
        shadow_mode = deg_c1.selectbox(
            "Uneven Lighting / Shadow",
            options=["off", "diagonal", "radial"],
            format_func=lambda opt: _SHADOW_LABELS.get(str(opt), str(opt)),
            key="studio_shadow_mode",
            help="Simulate desk-lamp diagonal shadow or low-light radial vignette on the page.",
        )
        deg_seed = deg_c2.number_input(
            "Noise Seed",
            min_value=0,
            max_value=999999,
            step=1,
            key="studio_seed",
            help="Deterministic RNG seed for reproducible synthetic noise & shadow patterns.",
        )

        st.markdown("**Adaptive Pipeline Controls**")
        st.toggle(
            "Auto-Restore v0.2.0",
            key="studio_auto_restore",
            on_change=_on_auto_restore_change,
            help=(
                "ON: lets the noise classifier & illumination check auto-select filters and skip "
                "clean images. OFF: bypasses all 5 pipeline stages unless manually turned on below."
            ),
        )
        if not bool(st.session_state.get("studio_auto_restore", True)):
            st.info(
                "Manual / Bypass mode active: all 5 stages default to **Off**. "
                "Turn individual stages on below or re-enable **Auto-Restore v0.2.0**."
            )

        mode_c1, mode_c2 = st.columns(2)
        gaussian_mode = mode_c1.selectbox(
            "Gaussian Denoiser Strategy",
            options=["auto", "hybrid_auto", "wiener", "bilateral", "nlm", "hybrid_onnx"],
            format_func=lambda opt: _GAUSSIAN_MODE_LABELS.get(str(opt), str(opt)),
            key="studio_gaussian_mode",
            help="Choose how Gaussian sensor noise is removed (`auto` routes by estimated σ).",
        )
        clahe_mode = mode_c2.selectbox(
            "Contrast Boost (CLAHE)",
            options=["auto", "off", "on"],
            format_func=lambda opt: _CLAHE_MODE_LABELS.get(str(opt), str(opt)),
            key="studio_clahe_mode",
            help="`auto` triggers CLAHE only when contrast or brightness falls below thresholds.",
        )

        show_sp_overlay = st.toggle(
            "Overlay Salt & Pepper Mask on Input",
            key="studio_sp_overlay",
            help="Highlight detected impulse pixels in magenta directly on the Hero Before image.",
        )

        st.session_state["studio_quick_perspective"] = (
            st.session_state.get("studio_step_perspective") == "Force On"
        )
        st.session_state["studio_quick_deskew"] = (
            st.session_state.get("studio_step_deskew") == "Force On"
        )
        geo_c1, geo_c2 = st.columns(2)
        geo_c1.toggle(
            "Perspective Crop",
            key="studio_quick_perspective",
            on_change=_on_quick_perspective_change,
            help="Detect 4-corner document contour and rectify perspective (Force On vs Auto).",
        )
        geo_c2.toggle(
            "Deskew (±15°)",
            key="studio_quick_deskew",
            on_change=_on_quick_deskew_change,
            help="Estimate and straighten tilted document text lines (Force On vs Auto).",
        )

        with st.expander("Advanced Per-Step Overrides (Ablation)", expanded=False):
            st.caption(
                "`Auto` lets the adaptive detector decide; `Force On` always runs the stage; "
                "`Off` skips the stage."
            )
            step_options = ["Auto", "Force On", "Off"]
            s0a, s0b = st.columns(2)
            s0a.selectbox(
                "0a. Perspective Correction",
                options=step_options,
                key="studio_step_perspective",
                help="4-corner document contour rectification before noise detection.",
            )
            s0b.selectbox(
                "0b. Document Deskew",
                options=step_options,
                key="studio_step_deskew",
                help="Classical DIP skew correction (±15°) after impulse removal.",
            )
            s1, s2 = st.columns(2)
            s1.selectbox(
                "1. Adaptive Median (M1)",
                options=step_options,
                key="studio_step_adaptive_median",
                help="Impulse noise filter with thin-stroke preservation.",
            )
            s2.selectbox(
                "2. Gaussian Denoiser",
                options=step_options,
                key="studio_step_gaussian",
                help="Wiener / Bilateral / NLM smoothing stage.",
            )
            s3, s4 = st.columns(2)
            s3.selectbox(
                "3. Illumination Norm (M2)",
                options=step_options,
                key="studio_step_illumination",
                help="`Auto` runs only when uneven shadows or dark document paper are detected.",
            )
            s4.selectbox(
                "4. CLAHE Contrast (M3)",
                options=step_options,
                key="studio_step_clahe",
                help="Override automatic contrast enhancement decision.",
            )
            st.selectbox(
                "5. Unsharp Sharpening",
                options=step_options,
                key="studio_step_sharpening",
                help="Post-denoising edge crispening (auto-skipped on untouched clean images).",
            )

        with st.expander("Ground-Truth Text (optional, for CER / WER)", expanded=False):
            gt_text = st.text_area(
                "Reference Text",
                height=90,
                key="studio_gt_text",
                help="Expected document text used to calculate Character/Word Error Rate below.",
            )

    _save_studio_snapshot()

    if base_img is None:
        with preview_col:
            st.subheader("Hero Restoration Preview", anchor=False)
            if preview_notice_kind == "error":
                st.error(preview_notice_msg)
            elif preview_notice_kind == "warning":
                st.warning(preview_notice_msg)
            else:
                st.info(preview_notice_msg)
        return

    with preview_col:
        st.subheader("Hero Restoration Preview", anchor=False)
        with st.spinner("Classifying noise and running adaptive restoration..."):
            degraded_img = apply_synthetic_degradation(
                base_img,
                sp_ratio=float(sp_ratio),
                gaussian_sigma=float(gauss_sigma),
                shadow_mode=str(shadow_mode),
                seed=int(deg_seed),
            )
            is_doc = (
                selected_category == "document"
                or input_source == "Upload Image"
                or str(shadow_mode) != "off"
            )
            uneven_illum = estimate_uneven_illumination(degraded_img, is_document=is_doc)
            step_modes = {step: str(st.session_state[f"studio_step_{step}"]) for step in _STUDIO_STEPS}
            step_overrides = resolve_studio_step_overrides(step_modes, uneven_illum=uneven_illum)
            try:
                result = run_pipeline_with_ui_settings(
                    pipeline,
                    degraded_img,
                    gaussian_mode=str(gaussian_mode),
                    clahe_mode=str(clahe_mode),
                    step_overrides=step_overrides,
                    enable_clahe=None,
                    return_intermediates=True,
                )
            except (FileNotFoundError, ImportError) as exc:
                if str(gaussian_mode) != "hybrid_onnx":
                    raise
                st.warning(
                    f"Hybrid ONNX model unavailable ({exc}); "
                    "falling back to Non-Local Means (`nlm`)."
                )
                result = run_pipeline_with_ui_settings(
                    pipeline,
                    degraded_img,
                    gaussian_mode="nlm",
                    clahe_mode=str(clahe_mode),
                    step_overrides=step_overrides,
                    enable_clahe=None,
                    return_intermediates=True,
                )

        noises_str = (
            ", ".join(n.value for n in result.detected_noises) if result.detected_noises else "clean"
        )
        filters_str = " -> ".join(result.applied_filters) if result.applied_filters else "none"
        if result.applied_filters:
            st.success(
                f"**Detected:** `{noises_str}` (σ={result.sigma_estimate:.2f}) | "
                f"**Filters Applied ({len(result.applied_filters)}):** `{filters_str}` | "
                f"**Latency:** {result.latency_ms:.1f} ms"
            )
        else:
            st.info(
                f"**Detected:** `{noises_str}` (σ={result.sigma_estimate:.2f}) | "
                f"**Filters Applied (0):** `none` — input preserved untouched "
                f"({result.latency_ms:.1f} ms)."
            )

        degraded_shape_2d = np.asarray(degraded_img).shape[:2]
        result_shape_2d = np.asarray(result.image).shape[:2]
        sp_mask_shape_matches = (
            result.sp_mask is not None and degraded_shape_2d == result.sp_mask.shape[:2]
        )

        if bool(show_sp_overlay) and result.sp_mask is not None and sp_mask_shape_matches:
            hero_before = overlay_sp_mask(
                degraded_img,
                result.sp_mask,
                alpha=0.5,
                color=(255, 0, 128),
            )
            flagged_px = int(np.sum(np.asarray(result.sp_mask, dtype=bool)))
            before_caption = f"Before (Input — S&P mask: {flagged_px} px)"
        else:
            hero_before = to_display_rgb(degraded_img)
            before_caption = "Before (Input)"
            if bool(show_sp_overlay) and result.sp_mask is not None and not sp_mask_shape_matches:
                st.caption(
                    "Perspective crop altered frame dimensions; S&P mask overlay is attached to "
                    "`2a. Perspective Corrected` in Pipeline X-Ray below."
                )

        if degraded_shape_2d != result_shape_2d:
            aligned_before = (result.intermediates or {}).get("perspective_corrected", degraded_img)
            if (
                bool(show_sp_overlay)
                and result.sp_mask is not None
                and np.asarray(aligned_before).shape[:2] == result.sp_mask.shape[:2]
            ):
                split_before = overlay_sp_mask(
                    aligned_before,
                    result.sp_mask,
                    alpha=0.5,
                    color=(255, 0, 128),
                )
                flagged_px = int(np.sum(np.asarray(result.sp_mask, dtype=bool)))
                split_before_label = f"Before (Perspective Crop — S&P mask: {flagged_px} px)"
            else:
                split_before = to_display_rgb(aligned_before)
                split_before_label = "Before (Perspective Crop)"
        else:
            aligned_before = degraded_img
            split_before = hero_before
            split_before_label = before_caption

        if "studio_hero_view_mode" not in st.session_state:
            st.session_state["studio_hero_view_mode"] = "Side-by-Side"
        view_mode = st.segmented_control(
            "Hero View",
            options=["Side-by-Side", "Split Comparison"],
            selection_mode="single",
            required=True,
            key="studio_hero_view_mode",
            label_visibility="collapsed",
        )
        _save_studio_snapshot()
        if view_mode == "Split Comparison":
            render_split_comparison(
                split_before,
                result.image,
                before_label=split_before_label,
                after_label="After (Restored)",
            )
        else:
            hero_b, hero_a = st.columns(2)
            hero_b.image(hero_before, caption=before_caption, width="stretch")
            hero_a.image(
                to_display_rgb(result.image),
                caption="After (Restored)",
                width="stretch",
            )
        render_image_export_bar(
            result.image,
            filename_stem="restored_document",
            key_prefix="studio_img",
        )

    st.divider()
    render_loupe_panel(
        aligned_before,
        result.image,
        key_prefix="studio",
        source_token=source_token,
    )

    st.divider()
    render_xray_panel(result, show_sp_overlay=bool(show_sp_overlay))

    st.divider()
    render_ocr_diff_panel(
        degraded_img,
        result.image,
        ground_truth=gt_text,
        before_label="Input",
        after_label="Final",
        detected_noises=[n.value for n in result.detected_noises],
        applied_filters=list(result.applied_filters),
        latency_ms=result.latency_ms,
        filename_stem="studio_ocr",
        key_prefix="studio_ocr",
    )
