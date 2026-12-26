from __future__ import annotations

from pathlib import Path
from typing import Any

import plotly.express as px
import streamlit as st

from app.utils import filter_benchmark_results, parse_benchmark_report_json

_DEFAULT_REPORT_PATH = Path("data/outputs/benchmark_report.json")
_SCENARIO_GROUPS = ["all", "salt_pepper", "gaussian", "mixed", "shadow", "burst"]
_METRIC_OPTIONS = [
    "mean_psnr_db",
    "mean_ssim",
    "mean_latency_ms",
    "mean_cer",
    "mean_wer",
    "mean_ocr_confidence",
]


def _render_ocr_language_section(ocr_by_lang: dict[str, Any]) -> None:
    st.subheader("OCR Language Breakdown (EN vs VI)")
    st.caption(
        "Note: Default `rapidocr-onnxruntime` uses `PP-OCRv4 ch`, which reads English Latin text "
        "accurately (`EN`) but often drops Vietnamese tone/vowel diacritics (`VI`)."
    )

    col_en, col_vi = st.columns(2)
    for col, lang_key, title in (
        (col_en, "en", "English Documents (EN)"),
        (col_vi, "vi", "Vietnamese Documents (VI)"),
    ):
        section = ocr_by_lang.get(lang_key)
        with col:
            st.markdown(f"**{title}**")
            if not isinstance(section, dict):
                st.info(f"No `{lang_key}` language summary available.")
                continue
            docs = section.get("documents", [])
            st.caption(f"Documents ({len(docs)}): {', '.join(docs) if docs else 'none'}")
            summary = section.get("summary_by_method", {})
            if isinstance(summary, dict) and summary:
                rows = [
                    {
                        "method": method,
                        "count": vals.get("count"),
                        "mean_cer": vals.get("mean_cer"),
                        "mean_wer": vals.get("mean_wer"),
                        "mean_ocr_confidence": vals.get("mean_ocr_confidence"),
                    }
                    for method, vals in summary.items()
                    if isinstance(vals, dict)
                ]
                st.dataframe(rows, use_container_width=True)
            else:
                st.info(f"No method summary rows for `{lang_key}`.")


def render() -> None:
    """Render Tab 3: Benchmark & Ablation Viewer."""
    st.header("Benchmark & Ablation Viewer")

    uploaded_json = st.file_uploader(
        "Upload benchmark_report.json (optional)",
        type=["json"],
        key="bench_uploader",
    )

    report: dict[str, Any] | None = None
    if uploaded_json is not None:
        report, err = parse_benchmark_report_json(uploaded_json.getvalue())
        if err is not None:
            st.error(err)
            return
    elif _DEFAULT_REPORT_PATH.is_file():
        try:
            raw_text = _DEFAULT_REPORT_PATH.read_text(encoding="utf-8")
        except OSError as exc:
            st.error(f"Could not read `{_DEFAULT_REPORT_PATH}`: {exc}")
            return
        report, err = parse_benchmark_report_json(raw_text)
        if err is not None:
            st.error(f"Error loading `{_DEFAULT_REPORT_PATH}`: {err}")
            return
    else:
        st.info(
            "No `data/outputs/benchmark_report.json` found. Generate one by running:\n\n"
            "```bash\n"
            "uv run python -m noise_filter_cv.metrics.benchmark --with-ocr\n"
            "```\n\n"
            "Or upload a valid `benchmark_report.json` file above."
        )
        return

    assert report is not None

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Schema Version", str(report.get("schema_version", "unknown")))
    m2.metric("Seed", str(report.get("seed", "-")))
    m3.metric("Quick Mode", str(report.get("quick", False)))
    m4.metric("OCR Engine", str(report.get("ocr_engine") or "off"))

    eval_imgs = report.get("eval_images", [])
    eval_docs = report.get("eval_document_images", [])
    st.caption(
        f"**Eval Natural Images ({len(eval_imgs)}):** {', '.join(eval_imgs) or 'none'}  |  "
        f"**Eval Document Images ({len(eval_docs)}):** {', '.join(eval_docs) or 'none'}"
    )

    f1, f2 = st.columns(2)
    selected_group = f1.selectbox(
        "Scenario Group",
        options=_SCENARIO_GROUPS,
        index=0,
        key="bench_group",
    )
    selected_metric = f2.selectbox(
        "Chart Metric",
        options=_METRIC_OPTIONS,
        index=0,
        key="bench_metric",
    )

    filtered = filter_benchmark_results(report["results"], selected_group)
    if not filtered:
        st.info(f"No benchmark entries matched scenario group `{selected_group}`.")
        return

    plot_rows = [
        row
        for row in filtered
        if isinstance(row, dict)
        and row.get(selected_metric) is not None
        and "scenario" in row
        and "method" in row
    ]
    if not plot_rows:
        st.info(
            f"All values for `{selected_metric}` in group `{selected_group}` are null/unavailable. "
            "Run benchmark with `--with-ocr` to populate OCR metrics."
        )
    else:
        fig = px.bar(
            plot_rows,
            x="scenario",
            y=selected_metric,
            color="method",
            barmode="group",
            title=f"{selected_metric} by Scenario & Method ({selected_group})",
        )
        fig.update_layout(xaxis_tickangle=-25, legend_title_text="Method")
        st.plotly_chart(fig, use_container_width=True)

    ocr_by_lang = report.get("ocr_by_language")
    if isinstance(ocr_by_lang, dict) and ocr_by_lang:
        _render_ocr_language_section(ocr_by_lang)

    st.subheader(f"Results Table ({len(filtered)} rows)")
    st.dataframe(filtered, use_container_width=True)
