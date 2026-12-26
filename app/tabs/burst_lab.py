from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from app.components.ocr_diff import render_ocr_diff_panel
from app.state import run_pipeline_with_ui_settings
from app.utils import decode_uploaded_image, load_sample_catalog, to_display_rgb
from noise_filter_cv import AdaptiveNoiseFilterPipeline
from noise_filter_cv.metrics.benchmark import generate_burst_sequence


def render(pipeline: AdaptiveNoiseFilterPipeline) -> None:
    """Render Tab 2: Burst Document Lab."""
    st.header("Burst Document Lab")

    burst_source = st.radio(
        "Burst Source",
        options=["Synthetic Burst Generator", "Upload Frames (3–7)"],
        horizontal=True,
        key="burst_source",
    )

    frames: list[np.ndarray] = []
    ground_truth = ""

    if burst_source == "Synthetic Burst Generator":
        c_src, c_cfg = st.columns([1.1, 1.2])
        with c_src:
            catalog = load_sample_catalog()
            base_upload = st.file_uploader(
                "Optional Base Image Override",
                type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"],
                key="burst_base_uploader",
            )
            if base_upload is not None:
                decoded = decode_uploaded_image(base_upload.getvalue())
                if decoded is None:
                    st.error(
                        "Could not decode uploaded base image. The file appears corrupted or unsupported."
                    )
                    return
                base_img = decoded
            else:
                if not catalog:
                    st.warning("No sample images found in `data/raw/`. Please upload a base image.")
                    return
                labels = [item["label"] for item in catalog]
                selected_label = st.selectbox(
                    "Sample Base Image",
                    options=labels,
                    index=0,
                    key="burst_sample_label",
                )
                selected_item = next(item for item in catalog if item["label"] == selected_label)
                ground_truth = selected_item["ground_truth"]
                loaded = cv2.imread(str(selected_item["path"]), cv2.IMREAD_UNCHANGED)
                if loaded is None:
                    st.error(f"Could not read sample image `{selected_item['path']}`.")
                    return
                base_img = loaded

        with c_cfg:
            num_frames = st.slider(
                "Number of Frames (N)",
                min_value=1,
                max_value=7,
                value=5,
                step=1,
                key="burst_num_frames",
            )
            sigma = st.slider(
                "Gaussian Sigma",
                min_value=0.0,
                max_value=50.0,
                value=20.0,
                step=1.0,
                key="burst_sigma",
            )
            max_shift_px = st.slider(
                "Hand-Shake Max Shift (px)",
                min_value=0.0,
                max_value=8.0,
                value=3.0,
                step=0.5,
                key="burst_max_shift",
            )
            brightness_scale = st.slider(
                "Brightness Scale",
                min_value=0.30,
                max_value=1.0,
                value=0.65,
                step=0.05,
                key="burst_brightness",
            )
            seed = st.number_input(
                "Burst Seed",
                min_value=0,
                max_value=999999,
                value=42,
                step=1,
                key="burst_seed",
            )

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
        )
        if not uploaded_frames:
            st.info("Upload 3 to 7 frames of identical dimensions to run burst alignment.")
            return

        for file_obj in uploaded_frames:
            decoded = decode_uploaded_image(file_obj.getvalue())
            if decoded is None:
                st.error(
                    f"Could not decode uploaded frame `{file_obj.name}`. "
                    "The file appears corrupted or unsupported."
                )
                return
            frames.append(decoded)

        if len(frames) > 7:
            st.warning(f"Received {len(frames)} frames; using the first 7 frames.")
            frames = frames[:7]

    ref_shape = frames[0].shape
    for idx, frame in enumerate(frames[1:], start=1):
        if frame.shape != ref_shape:
            st.error(
                f"Frame dimension mismatch at frame #{idx + 1}: expected shape {ref_shape}, "
                f"got {frame.shape}. All burst frames must have identical dimensions."
            )
            return

    if len(frames) < 3:
        st.warning(
            f"Only {len(frames)} frame(s) provided (< 3). "
            "Falling back to single-frame denoising mode."
        )

    opt1, opt2 = st.columns(2)
    illum_enabled = opt1.toggle("Illumination Norm (M2)", value=True, key="burst_illumination")
    clahe_mode = opt2.selectbox(
        "clahe.mode",
        options=["off", "on", "auto"],
        index=2,
        key="burst_clahe_mode",
    )

    result = run_pipeline_with_ui_settings(
        pipeline,
        frames,
        gaussian_mode="auto",
        clahe_mode=str(clahe_mode),
        step_overrides={"illumination": bool(illum_enabled)},
        enable_clahe=None,
        return_intermediates=True,
    )

    telemetry = result.telemetry or {}
    burst_method = telemetry.get("burst_method")
    if burst_method is None:
        burst_method = (
            "burst_fallback_single_frame"
            if "burst_fallback_single_frame" in result.applied_filters
            else "n/a"
        )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Burst Alignment Method", str(burst_method))
    m2.metric("Frames", str(len(frames)))
    m3.metric("Residual Sigma", f"{result.sigma_estimate:.2f}")
    m4.metric("Latency", f"{result.latency_ms:.1f} ms")
    st.caption(f"**Applied Filters:** `{' -> '.join(result.applied_filters) or 'none'}`")

    st.subheader("3-Column Burst Comparison")
    c1, c2, c3 = st.columns(3)
    c1.image(to_display_rgb(frames[0]), caption="Frame #1 (Input)", use_container_width=True)

    intermediates = result.intermediates or {}
    if "burst_merged" in intermediates:
        c2.image(
            to_display_rgb(intermediates["burst_merged"]),
            caption=f"Merged Burst ({burst_method})",
            use_container_width=True,
        )
    else:
        c2.info("Single-frame fallback active (`burst_merged` skipped because < 3 frames).")

    c3.image(
        to_display_rgb(result.image),
        caption="Final Pipeline Output",
        use_container_width=True,
    )

    st.divider()
    render_ocr_diff_panel(
        frames[0],
        result.image,
        ground_truth=ground_truth,
        before_label="Frame #1",
        after_label="Final",
    )
