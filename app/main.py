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
        .studio-onboarding-banner {
            padding: 0.75rem 1rem;
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 0.6rem;
            background: rgba(148, 163, 184, 0.08);
            margin-bottom: 0.75rem;
        }
        .studio-onboarding-summary {
            margin: 0 0 0.55rem 0;
            font-size: 0.94rem;
            line-height: 1.45;
        }
        .studio-workflow-steps {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
            gap: 0.5rem;
        }
        .studio-workflow-step {
            padding: 0.45rem 0.65rem;
            border-radius: 0.45rem;
            border: 1px solid rgba(148, 163, 184, 0.28);
            background: rgba(148, 163, 184, 0.06);
            font-size: 0.85rem;
            line-height: 1.35;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("Studio Settings")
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
        st.subheader("Quick Guide & Pipeline Legend")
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

    st.title("Document Denoising & X-Ray Studio")
    st.markdown(
        """
        <div class="studio-onboarding-banner">
          <p class="studio-onboarding-summary">
            <strong>What this studio does:</strong> Automatically classifies impulse, Gaussian, and
            shadow degradations on scans or photos, restores readable text without washing out clean
            pages, and lets you inspect every filter stage, 4x pixel crop, and OCR diff live.
            <span style="opacity:0.8;">Supported inputs: PNG, JPG, JPEG, BMP, WEBP, TIFF, PDF.</span>
          </p>
          <div class="studio-workflow-steps">
            <div class="studio-workflow-step">
              <strong>1. Pick or Upload Document</strong><br/>
              Choose a preset scenario, built-in sample, or upload your own scan/burst.
            </div>
            <div class="studio-workflow-step">
              <strong>2. Tune Noise &amp; Adaptive Pipeline</strong><br/>
              Simulate noise/shadows or toggle <code>Auto</code> / <code>Force On</code> /
              <code>Off</code> stages.
            </div>
            <div class="studio-workflow-step">
              <strong>3. Inspect Hero, 4x Loupe, X-Ray &amp; OCR</strong><br/>
              Verify stroke sharpness, filter reasoning, and CER/WER improvements.
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Document Studio & X-Ray",
            "Burst Document Lab",
            "Benchmark & Ablation Viewer",
            "Batch & Multi-Page PDF",
        ]
    )

    with tab1:
        studio_xray.render(pipeline)
    with tab2:
        burst_lab.render(pipeline)
    with tab3:
        benchmark_viewer.render(config_path=selected_config)
    with tab4:
        batch_studio.render(pipeline)


if __name__ == "__main__":
    main()
