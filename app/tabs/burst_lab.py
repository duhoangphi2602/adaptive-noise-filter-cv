from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import streamlit as st

from app.components.export_bar import render_image_export_bar
from app.components.loupe import render_loupe_panel
from app.components.ocr_diff import render_ocr_diff_panel
from app.state import run_pipeline_with_ui_settings
from app.utils import (
    decode_uploaded_image,
    get_burst_presets,
    load_sample_catalog,
    to_display_rgb,
)
from noise_filter_cv import AdaptiveNoiseFilterPipeline
from noise_filter_cv.metrics.benchmark import generate_burst_sequence

_DEFAULT_BURST_PRESET = "Hand-Held Dark Receipt (5 Frames)"
_CLAHE_MODE_LABELS: dict[str, str] = {
    "auto": "Auto (Trigger on Low Contrast)",
    "off": "Off (Keep Original Contrast)",
    "on": "Always On (Force Contrast Boost)",
}
_BURST_SNAPSHOT_KEYS: tuple[str, ...] = (
    "burst_preset",
    "burst_source",
    "burst_sample_label",
    "burst_num_frames",
    "burst_sigma",
    "burst_max_shift",
    "burst_brightness",
    "burst_seed",
    "burst_illumination",
    "burst_clahe_mode",
)


def _hydrate_burst_snapshot(
    presets: dict[str, dict[str, Any]],
    catalog: list[dict[str, Any]],
) -> None:
    snapshot = st.session_state.get("_burst_widget_snapshot")
    if not isinstance(snapshot, dict):
        return
    valid_labels = {item["label"] for item in catalog}
    for key in _BURST_SNAPSHOT_KEYS:
        if key in st.session_state or key not in snapshot:
            continue
        val = snapshot[key]
        if key == "burst_preset" and val not in presets:
            continue
        if key == "burst_source" and val not in (
            "Synthetic Burst Generator",
            "Upload Frames (3–7)",
        ):
            continue
        if key == "burst_sample_label" and (not valid_labels or val not in valid_labels):
            continue
        st.session_state[key] = val


def _save_burst_snapshot() -> None:
    prev = st.session_state.get("_burst_widget_snapshot")
    snapshot: dict[str, Any] = dict(prev) if isinstance(prev, dict) else {}
    for key in _BURST_SNAPSHOT_KEYS:
        if key in st.session_state:
            snapshot[key] = st.session_state[key]
    st.session_state["_burst_widget_snapshot"] = snapshot


def _apply_burst_preset(preset_name: str, presets: dict[str, dict[str, Any]]) -> None:
    cfg = presets[preset_name]
    st.session_state["burst_preset"] = preset_name
    st.session_state["burst_applied_preset"] = preset_name
    st.session_state["burst_last_builtin_preset"] = preset_name
    st.session_state["burst_source"] = "Synthetic Burst Generator"
    st.session_state["burst_num_frames"] = int(cfg["num_frames"])
    st.session_state["burst_sigma"] = float(cfg["sigma"])
    st.session_state["burst_max_shift"] = float(cfg["max_shift_px"])
    st.session_state["burst_brightness"] = float(cfg["brightness_scale"])
    st.session_state["burst_seed"] = int(cfg["seed"])
    st.session_state["burst_illumination"] = bool(cfg["illumination"])
    st.session_state["burst_clahe_mode"] = str(cfg["clahe_mode"])


def _sync_burst_preset_state(presets: dict[str, dict[str, Any]]) -> None:
    if "burst_applied_preset" not in st.session_state:
        _apply_burst_preset(_DEFAULT_BURST_PRESET, presets)
        return

    if bool(st.session_state.get("burst_reset_preset")):
        target = str(st.session_state.get("burst_preset", _DEFAULT_BURST_PRESET))
        if target == "Custom" or target not in presets:
            target = str(st.session_state.get("burst_last_builtin_preset", _DEFAULT_BURST_PRESET))
        _apply_burst_preset(target, presets)
        return

    current_preset = str(st.session_state.get("burst_preset", _DEFAULT_BURST_PRESET))
    applied_preset = str(st.session_state.get("burst_applied_preset", _DEFAULT_BURST_PRESET))

    if current_preset != applied_preset:
        if current_preset != "Custom" and current_preset in presets:
            _apply_burst_preset(current_preset, presets)
        else:
            st.session_state["burst_applied_preset"] = "Custom"
        return

    if applied_preset != "Custom" and applied_preset in presets:
        cfg = presets[applied_preset]
        diverged = (
            st.session_state.get("burst_source") != "Synthetic Burst Generator"
            or int(st.session_state.get("burst_num_frames", 5)) != int(cfg["num_frames"])
            or abs(float(st.session_state.get("burst_sigma", 0.0)) - float(cfg["sigma"])) > 1e-6
            or abs(
                float(st.session_state.get("burst_max_shift", 0.0)) - float(cfg["max_shift_px"])
            )
            > 1e-6
            or abs(
                float(st.session_state.get("burst_brightness", 0.0))
                - float(cfg["brightness_scale"])
            )
            > 1e-6
            or int(st.session_state.get("burst_seed", 42)) != int(cfg["seed"])
            or bool(st.session_state.get("burst_illumination", True))
            != bool(cfg["illumination"])
            or st.session_state.get("burst_clahe_mode") != str(cfg["clahe_mode"])
        )
        if diverged:
            st.session_state["burst_preset"] = "Custom"
            st.session_state["burst_applied_preset"] = "Custom"


def render(pipeline: AdaptiveNoiseFilterPipeline) -> None:
    """Render Tab 2: Burst Document Lab."""
    st.header("Burst Document Lab", anchor=False)
    st.caption(
        "Simulate or upload a burst of 3–7 hand-held frames: multi-frame alignment averages out "
        "random sensor noise and sharpens text before illumination normalization and CLAHE."
    )

    presets = get_burst_presets()
    catalog = load_sample_catalog()
    _hydrate_burst_snapshot(presets, catalog)
    _sync_burst_preset_state(presets)

    controls_col, preview_col = st.columns([1.0, 1.45])

    frames: list[np.ndarray] = []
    ground_truth = ""
    source_token = "burst:none"
    preview_notice_kind: str | None = None
    preview_notice_msg = ""
    truncated_warning = ""

    with controls_col:
        preset_col, reset_col = st.columns([2.2, 1.0])
        preset_col.selectbox(
            "Burst Demo Preset",
            options=list(presets.keys()),
            key="burst_preset",
            help=(
                "Load a curated multi-frame hand-held capture or <3 frame fallback demo. "
                "Adjusting any slider below switches this selector to Custom."
            ),
        )
        reset_col.markdown("<div style='height:1.72rem;'></div>", unsafe_allow_html=True)
        reset_col.button(
            "Reset to Preset",
            key="burst_reset_preset",
            width="stretch",
            help="Restore burst frame count, shake, brightness, and filter controls to preset.",
        )

        burst_source = st.radio(
            "Burst Source",
            options=["Synthetic Burst Generator", "Upload Frames (3–7)"],
            horizontal=True,
            key="burst_source",
            help="Generate a synthetic jittered low-light burst or upload 3–7 captured frames.",
        )

        if burst_source == "Synthetic Burst Generator":
            base_upload = st.file_uploader(
                "Optional Base Image Override",
                type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"],
                key="burst_base_uploader",
                help="Optionally replace the sample document with your own clean base image.",
            )
            base_img: np.ndarray | None = None
            if base_upload is not None:
                decoded = decode_uploaded_image(base_upload.getvalue())
                if decoded is None:
                    preview_notice_kind = "error"
                    preview_notice_msg = (
                        "Could not decode uploaded base image. "
                        "The file appears corrupted or unsupported."
                    )
                else:
                    base_img = decoded
                    source_token = f"burst_base_upload:{base_upload.name}:{base_upload.size}"
            else:
                if not catalog:
                    preview_notice_kind = "warning"
                    preview_notice_msg = (
                        "No sample images found in `data/raw/`. Please upload a base image."
                    )
                else:
                    labels = [item["label"] for item in catalog]
                    selected_label = st.selectbox(
                        "Sample Base Image",
                        options=labels,
                        index=0,
                        key="burst_sample_label",
                        help="Document or image used to synthesize hand-held shifted burst frames.",
                    )
                    selected_item = next(item for item in catalog if item["label"] == selected_label)
                    ground_truth = str(selected_item["ground_truth"])
                    source_token = f"burst_sample:{selected_item['name']}"
                    loaded = cv2.imread(str(selected_item["path"]), cv2.IMREAD_UNCHANGED)
                    if loaded is None:
                        preview_notice_kind = "error"
                        preview_notice_msg = f"Could not read sample image `{selected_item['path']}`."
                    else:
                        base_img = loaded

            num_frames = st.slider(
                "Number of Frames (N)",
                min_value=1,
                max_value=7,
                step=1,
                key="burst_num_frames",
                help="3–7 frames enable multi-frame alignment; <3 frames trigger single-frame fallback.",
            )
            sigma = st.slider(
                "Sensor Noise Strength (σ)",
                min_value=0.0,
                max_value=50.0,
                step=1.0,
                key="burst_sigma",
                help="Independent Gaussian noise added to every burst frame (0–255 scale).",
            )
            max_shift_px = st.slider(
                "Hand-Shake Max Shift (px)",
                min_value=0.0,
                max_value=8.0,
                step=0.5,
                key="burst_max_shift",
                help="Maximum random sub-pixel/pixel shift between consecutive hand-held frames.",
            )
            b_c1, b_c2 = st.columns([1.4, 1.0])
            brightness_scale = b_c1.slider(
                "Low-Light Brightness Scale",
                min_value=0.30,
                max_value=1.0,
                step=0.05,
                key="burst_brightness",
                help="Simulate dim ambient lighting (< 1.0 darkens all frames).",
            )
            seed = b_c2.number_input(
                "Burst Seed",
                min_value=0,
                max_value=999999,
                step=1,
                key="burst_seed",
                help="Deterministic RNG seed for burst shifts and per-frame sensor noise.",
            )

            if base_img is not None:
                frames = generate_burst_sequence(
                    base_img,
                    num_frames=int(num_frames),
                    sigma=float(sigma),
                    rng=np.random.default_rng(int(seed)),
                    max_shift_px=float(max_shift_px),
                    brightness_scale=float(brightness_scale),
                )
        else:
            uploaded_frames = st.file_uploader(
                "Upload 3–7 Burst Frames",
                type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"],
                accept_multiple_files=True,
                key="burst_uploader",
                help="Select 3 to 7 burst frames with matching width, height, and channel count.",
            )
            if not uploaded_frames:
                preview_notice_kind = "info"
                preview_notice_msg = (
                    "Upload 3 to 7 frames of identical dimensions on the left "
                    "(or switch back to **Synthetic Burst Generator**) to run burst alignment."
                )
            else:
                if len(uploaded_frames) > 7:
                    truncated_warning = (
                        f"Received {len(uploaded_frames)} frames; using the first 7 frames."
                    )
                    uploaded_frames = uploaded_frames[:7]

                source_token = "burst_upload:" + "|".join(
                    f"{f.name}:{f.size}" for f in uploaded_frames
                )
                for file_obj in uploaded_frames:
                    decoded = decode_uploaded_image(file_obj.getvalue())
                    if decoded is None:
                        preview_notice_kind = "error"
                        preview_notice_msg = (
                            f"Could not decode uploaded frame `{file_obj.name}`. "
                            "The file appears corrupted or unsupported."
                        )
                        frames = []
                        break
                    frames.append(decoded)

        st.markdown("**Post-Merge Restoration Options**")
        opt1, opt2 = st.columns(2)
        illum_enabled = opt1.toggle(
            "Illumination Norm (M2)",
            key="burst_illumination",
            help="Normalize uneven lighting and dim background after burst merging.",
        )
        clahe_mode = opt2.selectbox(
            "Contrast Boost (CLAHE)",
            options=["off", "on", "auto"],
            format_func=lambda opt: _CLAHE_MODE_LABELS.get(str(opt), str(opt)),
            key="burst_clahe_mode",
            help="`auto` enhances contrast only if merged document contrast/brightness is low.",
        )

        with st.expander("How Multi-Frame Burst Alignment Works", expanded=False):
            st.markdown(
                """
                - **3–7 Frames (Multi-Frame Alignment):** Matches ORB keypoints + RANSAC homography
                  across frames (`burst_orb_homography`), falling back to sub-pixel phase correlation
                  (`burst_phase_correlation`) if features are sparse. Averaging registered frames
                  cuts random Gaussian noise by roughly `√N` before single-frame cleanup.
                - **< 3 Frames (Single-Frame Fallback):** When fewer than 3 frames are provided,
                  registration is skipped (`burst_fallback_single_frame`) and Frame #1 goes straight
                  into the single-frame denoising pipeline.
                """
            )

    _save_burst_snapshot()

    if preview_notice_kind is None and frames:
        ref_shape = frames[0].shape
        for idx, frame in enumerate(frames[1:], start=1):
            if frame.shape != ref_shape:
                preview_notice_kind = "error"
                preview_notice_msg = (
                    f"Frame dimension mismatch at frame #{idx + 1}: expected shape {ref_shape}, "
                    f"got {frame.shape}. All burst frames must have identical dimensions."
                )
                break

    if preview_notice_kind is None and frames and min(frames[0].shape[0], frames[0].shape[1]) < 2:
        h, w = frames[0].shape[:2]
        preview_notice_kind = "error"
        preview_notice_msg = (
            f"Burst frames are too small ({w}x{h} px) for multi-frame alignment. "
            "Please provide frames of at least 2x2 pixels."
        )
        frames = []

    if preview_notice_kind is not None or not frames:
        with preview_col:
            st.subheader("3-Column Burst Comparison", anchor=False)
            if preview_notice_kind == "error":
                st.error(preview_notice_msg)
            elif preview_notice_kind == "warning":
                st.warning(preview_notice_msg)
            else:
                st.info(preview_notice_msg)
        return

    with preview_col:
        st.subheader("3-Column Burst Comparison", anchor=False)
        if truncated_warning:
            st.warning(truncated_warning)
        if len(frames) < 3:
            st.warning(
                f"Only {len(frames)} frame(s) provided (< 3). "
                "Falling back to single-frame denoising mode."
            )

        with st.spinner("Aligning burst frames and running restoration pipeline..."):
            try:
                result = run_pipeline_with_ui_settings(
                    pipeline,
                    frames,
                    gaussian_mode="auto",
                    clahe_mode=str(clahe_mode),
                    step_overrides={"illumination": bool(illum_enabled)},
                    enable_clahe=None,
                    return_intermediates=True,
                )
            except cv2.error as exc:
                st.error(f"Burst processing failed: {exc}")
                return

        telemetry = result.telemetry or {}
        burst_method = telemetry.get("burst_method")
        if burst_method is None:
            burst_method = (
                "burst_fallback_single_frame"
                if "burst_fallback_single_frame" in result.applied_filters
                else "n/a"
            )

        intermediates = result.intermediates or {}
        if "burst_merged" in intermediates:
            st.success(
                f"**Multi-Frame Alignment Active:** Registered {len(frames)} frames via "
                f"`{burst_method}` (residual σ={result.sigma_estimate:.2f})."
            )
        else:
            st.info(
                f"**Single-Frame Fallback Active:** Processed Frame #1 directly "
                f"(`{burst_method}`, residual σ={result.sigma_estimate:.2f})."
            )

        m1, m2, m3, m4 = st.columns([2.2, 0.65, 0.8, 0.8])
        m1.metric("Burst Alignment Method", str(burst_method))
        m2.metric("Frames", str(len(frames)))
        m3.metric("Residual Sigma", f"{result.sigma_estimate:.2f}")
        m4.metric("Latency", f"{result.latency_ms:.1f} ms")
        st.caption(f"**Applied Filters:** `{' -> '.join(result.applied_filters) or 'none'}`")

        c1, c2, c3 = st.columns(3)
        c1.image(to_display_rgb(frames[0]), caption="Frame #1 (Input)", width="stretch")

        if "burst_merged" in intermediates:
            c2.image(
                to_display_rgb(intermediates["burst_merged"]),
                caption=f"Merged Burst ({burst_method})",
                width="stretch",
            )
        else:
            c2.info("Single-frame fallback active (`burst_merged` skipped because < 3 frames).")

        c3.image(
            to_display_rgb(result.image),
            caption="Final Pipeline Output",
            width="stretch",
        )
        render_image_export_bar(
            result.image,
            filename_stem="burst_restored",
            key_prefix="burst_img",
        )

    st.divider()
    render_loupe_panel(
        frames[0],
        result.image,
        key_prefix="burst",
        source_token=source_token,
    )

    st.divider()
    render_ocr_diff_panel(
        frames[0],
        result.image,
        ground_truth=ground_truth,
        before_label="Frame #1",
        after_label="Final",
        detected_noises=[n.value for n in result.detected_noises],
        applied_filters=list(result.applied_filters),
        latency_ms=result.latency_ms,
        filename_stem="burst_ocr",
        key_prefix="burst_ocr",
    )
