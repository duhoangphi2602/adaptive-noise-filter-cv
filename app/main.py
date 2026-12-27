from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_ROOT = _REPO_ROOT / "src"
for _path in (_SRC_ROOT, _REPO_ROOT):
    _path_str = str(_path)
    if _path_str not in sys.path:
        sys.path.insert(0, _path_str)

from app.state import get_pipeline
from app.tabs import batch_studio, benchmark_viewer, burst_lab, studio_xray
from app.utils import discover_config_files


def main() -> None:
    """Entrypoint for Document Denoising & X-Ray Studio."""
    st.set_page_config(
        page_title="Document Denoising & X-Ray Studio (v0.3.0)",
        page_icon="🔬",
        layout="wide",
    )

    st.markdown(
        """
        <style>
        [data-testid="stMetricValue"],
        [data-testid="stMetricValue"] > div,
        [data-testid="stMetricLabel"] > div {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
            overflow-wrap: anywhere !important;
            line-height: 1.25 !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.15rem !important;
            padding-right: 0.5rem;
        }
        [data-testid="stCheckbox"] label p,
        [data-testid="stToggle"] label p {
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: clip !important;
        }
        [data-testid="stBaseButton-secondary"] p,
        [data-testid="stBaseButton-primary"] p {
            white-space: normal !important;
            line-height: 1.2 !important;
        }
        [data-testid="stMainBlockContainer"] {
            padding-top: 4.5rem !important;
        }
        [data-testid="stSidebarHeader"] {
            min-height: 3.75rem;
        }
        [data-testid="stSidebarUserContent"] {
            padding-top: 0.5rem !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("Studio Settings", anchor=False)
        config_files = discover_config_files()
        selected_config = st.selectbox(
            "Pipeline YAML Config",
            options=config_files,
            index=0,
            key="sidebar_config_path",
            help="Select the YAML parameter preset used to instantiate the denoising pipeline.",
        )
        st.caption(
            "Adaptive Noise Classification & Filtering Pipeline — "
            "Document Denoising & X-Ray Studio (`v0.3.0`)."
        )
        st.divider()
        st.subheader("Quick Guide & Pipeline Legend", anchor=False)
        st.markdown(
            """
            - **Perspective & Deskew (opt-in):** 4-corner homography crop and ±15° classical DIP
              skew straightening (`enabled: false` by default).
            - **M1 · Adaptive Median + Stroke Guard:** Removes Salt & Pepper impulses while
              protecting thin text strokes and diacritics.
            - **Gaussian Denoiser (`auto`):** Routes to `wiener`, `bilateral`, or `nlm` based on
              estimated sensor noise `σ`.
            - **M2 · Illumination Norm:** Flattens uneven desk-lamp shadows and page gradients
              on documents.
            - **M3 · Auto-CLAHE + Unsharp:** Boosts faded ink when contrast/brightness triggers
              it, then lightly sharpens edges.
            - **Burst Alignment:** Registers 3–7 handheld frames (`ORB` / phase correlation)
              before denoising.
            """
        )
        st.info(
            "**EN vs VI OCR Note:** The default `ch_v4` (`PP-OCRv4 ch`) engine reads English/Latin "
            "text (`EN`) accurately, while Vietnamese tone/vowel diacritics (`VI`) may be dropped. "
            "Switch the **OCR Model Profile** selector to `vi_v6` (`PP-OCRv6 vi`) for "
            "diacritic-accurate Vietnamese document recognition."
        )

    pipeline = get_pipeline(selected_config)

    st.title("Document Denoising & X-Ray Studio", anchor=False)
    st.caption(
        "Automatically classifies impulse, Gaussian, and shadow degradations on scans or photos, "
        "restores readable text without washing out clean pages, and lets you inspect every "
        "filter stage, 4x pixel crop, and OCR diff live · Supported inputs: PNG, JPG, JPEG, "
        "BMP, WEBP, TIFF, PDF."
    )
    with st.expander("Quick Start Guide (3 Steps)", expanded=False):
        st.markdown(
            """
            1. **Pick or Upload Document** — Choose a preset scenario, built-in sample, or upload your own scan/burst.
            2. **Tune Noise & Adaptive Pipeline** — Simulate noise/shadows or toggle `Auto` / `Force On` / `Off` stages.
            3. **Inspect Hero, 4x Loupe, X-Ray & OCR** — Verify stroke sharpness, filter reasoning, and CER/WER improvements.
            """
        )

    def _page_studio() -> None:
        studio_xray.render(pipeline)

    def _page_burst() -> None:
        burst_lab.render(pipeline)

    def _page_benchmark() -> None:
        benchmark_viewer.render(config_path=selected_config)

    def _page_batch() -> None:
        batch_studio.render(pipeline)

    pg = st.navigation(
        [
            st.Page(
                _page_studio,
                title="Document Studio & X-Ray",
                url_path="studio",
                default=True,
            ),
            st.Page(_page_burst, title="Burst Document Lab", url_path="burst"),
            st.Page(_page_benchmark, title="Benchmark & Ablation Viewer", url_path="benchmark"),
            st.Page(_page_batch, title="Batch & Multi-Page PDF", url_path="batch"),
        ],
        position="top",
    )
    pg.run()


if __name__ == "__main__":
    main()
