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
from app.tabs import benchmark_viewer, burst_lab, studio_xray
from app.utils import discover_config_files


def main() -> None:
    """Entrypoint for Document Denoising & X-Ray Studio."""
    st.set_page_config(
        page_title="Document Denoising & X-Ray Studio (v0.2.0)",
        page_icon="🔬",
        layout="wide",
    )

    with st.sidebar:
        st.title("Studio Settings")
        config_files = discover_config_files()
        selected_config = st.selectbox(
            "Pipeline YAML Config",
            options=config_files,
            index=0,
            key="sidebar_config_path",
        )
        st.caption(
            "Adaptive Noise Classification & Filtering Pipeline — "
            "Document Denoising & X-Ray Studio (`v0.2.0`)."
        )

    pipeline = get_pipeline(selected_config)

    st.title("Document Denoising & X-Ray Studio")
    tab1, tab2, tab3 = st.tabs(
        [
            "Document Studio & X-Ray",
            "Burst Document Lab",
            "Benchmark & Ablation Viewer",
        ]
    )

    with tab1:
        studio_xray.render(pipeline)
    with tab2:
        burst_lab.render(pipeline)
    with tab3:
        benchmark_viewer.render()


if __name__ == "__main__":
    main()
