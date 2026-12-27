from __future__ import annotations

from pathlib import Path
from typing import Any

import plotly.express as px
import streamlit as st

from app.components.export_bar import render_benchmark_export_bar
from app.state import get_ocr_evaluator, run_quick_inapp_benchmark
from app.utils import (
    filter_benchmark_results,
    format_benchmark_value,
    parse_benchmark_report_json,
    summarize_benchmark_takeaways,
)
from noise_filter_cv.metrics.ocr_eval import get_available_ocr_profiles

_DEFAULT_REPORT_PATH = Path("data/outputs/benchmark_report.json")
_BUNDLED_REPORT_PATH = (
    Path(__file__).resolve().parents[1] / "assets" / "sample_benchmark_report.json"
)
_SCENARIO_GROUPS = ["all", "salt_pepper", "gaussian", "mixed", "shadow", "burst"]
_METRIC_OPTIONS = [
    "mean_psnr_db",
    "mean_ssim",
    "mean_latency_ms",
    "mean_cer",
    "mean_wer",
    "mean_ocr_confidence",
]
_GROUP_LABELS: dict[str, str] = {
    "all": "All Scenarios",
    "salt_pepper": "Salt & Pepper Impulse",
    "gaussian": "Gaussian Sensor Noise",
    "mixed": "Mixed (S&P + Gaussian)",
    "shadow": "Document Shadow & Combo",
    "burst": "Multi-Frame Burst",
}
_METRIC_LABELS: dict[str, str] = {
    "mean_psnr_db": "Mean PSNR (dB — higher better)",
    "mean_ssim": "Mean SSIM (higher better)",
    "mean_latency_ms": "Mean Latency (ms — lower better)",
    "mean_cer": "Mean OCR CER (lower better)",
    "mean_wer": "Mean OCR WER (lower better)",
    "mean_ocr_confidence": "Mean OCR Confidence (higher better)",
}


def _default_fallback_source() -> str | None:
    if st.session_state.get("bench_inapp_report") is not None:
        return "inapp"
    if _DEFAULT_REPORT_PATH.is_file():
        return "local"
    if _BUNDLED_REPORT_PATH.is_file():
        return "bundled"
    return None


def _render_ocr_language_section(ocr_by_lang: dict[str, Any]) -> None:
    st.subheader("OCR Language Breakdown (EN vs VI)", anchor=False)
    st.caption(
        "Note: Default `ch_v4` (`PP-OCRv4 ch`) reads English Latin text accurately (`EN`) but "
        "often drops Vietnamese tone/vowel diacritics (`VI`). Select `vi_v6` (`PP-OCRv6 vi`) in "
        "the OCR Model Profile selector or run CLI with `--ocr-profile vi_v6` for "
        "diacritic-accurate Vietnamese OCR."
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
                st.dataframe(
                    rows,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "method": st.column_config.TextColumn("Method"),
                        "count": st.column_config.NumberColumn("Count", format="%d"),
                        "mean_cer": st.column_config.NumberColumn("Mean CER", format="%.3f"),
                        "mean_wer": st.column_config.NumberColumn("Mean WER", format="%.3f"),
                        "mean_ocr_confidence": st.column_config.NumberColumn(
                            "Mean OCR Conf",
                            format="%.3f",
                        ),
                    },
                )
            else:
                st.info(f"No method summary rows for `{lang_key}`.")


def _render_takeaway_cards(report: dict[str, Any]) -> None:
    takeaways = summarize_benchmark_takeaways(
        report.get("results", []),
        report.get("ocr_by_language"),
    )
    st.subheader("Executive Takeaways", anchor=False)
    k1, k2, k3, k4 = st.columns([1.15, 1.15, 1.1, 0.9])

    psnr_method = takeaways.get("best_psnr_method")
    psnr_gain = takeaways.get("best_psnr_gain_db")
    psnr_gain_str = format_benchmark_value(psnr_gain, decimals=2)
    k1.metric(
        "Top PSNR Gain vs No Filter",
        f"+{psnr_gain_str} dB" if psnr_gain_str != "—" else "—",
        delta=str(psnr_method) if psnr_method else None,
        help="Best average PSNR improvement over un-filtered degraded images across scenarios.",
    )

    cer_method = takeaways.get("best_en_cer_method")
    cer_drop = takeaways.get("best_en_cer_drop")
    cer_drop_str = format_benchmark_value(cer_drop, decimals=3)
    k2.metric(
        "Best EN CER Reduction",
        f"-{cer_drop_str}" if cer_drop_str != "—" else "—",
        delta=str(cer_method) if cer_method else None,
        help="Largest drop in English Character Error Rate vs un-filtered baseline.",
    )

    burst_gain = takeaways.get("burst_vs_single_psnr_gain_db")
    burst_gain_str = format_benchmark_value(burst_gain, decimals=2)
    k3.metric(
        "Burst PSNR Gain vs No Filter",
        f"+{burst_gain_str} dB" if burst_gain_str != "—" else "—",
        help="Average PSNR improvement achieved on multi-frame burst scenarios.",
    )

    k4.metric(
        "Benchmark Coverage",
        f"{takeaways.get('total_scenarios', 0)} scenarios",
        delta=f"{takeaways.get('total_rows', 0)} rows",
        help="Total evaluated scenarios and method-scenario rows in the active report.",
    )


@st.fragment
def _render_benchmark_visualizations(
    results: list[dict[str, Any]],
    ocr_by_language: dict[str, Any] | None = None,
) -> None:
    """Render benchmark filter controls, Plotly comparison chart, OCR breakdown, and table."""
    frag_snap = st.session_state.get("_bench_fragment_snapshot")
    if isinstance(frag_snap, dict):
        if "bench_group" not in st.session_state and frag_snap.get("bench_group") in _SCENARIO_GROUPS:
            st.session_state["bench_group"] = frag_snap["bench_group"]
        if "bench_metric" not in st.session_state and frag_snap.get("bench_metric") in _METRIC_OPTIONS:
            st.session_state["bench_metric"] = frag_snap["bench_metric"]

    f1, f2 = st.columns(2)
    selected_group = f1.selectbox(
        "Scenario Group",
        options=_SCENARIO_GROUPS,
        index=0,
        format_func=lambda opt: _GROUP_LABELS.get(str(opt), str(opt)),
        key="bench_group",
        help="Filter benchmark scenarios by noise/degradation category.",
    )
    selected_metric = f2.selectbox(
        "Chart Metric",
        options=_METRIC_OPTIONS,
        index=0,
        format_func=lambda opt: _METRIC_LABELS.get(str(opt), str(opt)),
        key="bench_metric",
        help="Select the image-quality, latency, or OCR accuracy metric to plot.",
    )
    st.session_state["_bench_fragment_snapshot"] = {
        "bench_group": selected_group,
        "bench_metric": selected_metric,
    }

    filtered = filter_benchmark_results(results, selected_group)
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
            "Run benchmark with `--with-ocr` (or enable OCR above) to populate OCR metrics."
        )
    else:
        fig = px.bar(
            plot_rows,
            x="scenario",
            y=selected_metric,
            color="method",
            barmode="group",
            title=f"{_METRIC_LABELS.get(selected_metric, selected_metric)} ({selected_group})",
        )
        fig.update_layout(xaxis_tickangle=-25, legend_title_text="Method")
        st.plotly_chart(fig, width="stretch")

    if isinstance(ocr_by_language, dict) and ocr_by_language:
        _render_ocr_language_section(ocr_by_language)

    st.subheader(f"Results Table ({len(filtered)} rows)", anchor=False)
    st.dataframe(
        filtered,
        width="stretch",
        hide_index=True,
        column_config={
            "scenario": st.column_config.TextColumn("Scenario"),
            "method": st.column_config.TextColumn("Method"),
            "count": st.column_config.NumberColumn("Count", format="%d"),
            "mean_psnr_db": st.column_config.NumberColumn("Mean PSNR (dB)", format="%.2f"),
            "mean_ssim": st.column_config.NumberColumn("Mean SSIM", format="%.4f"),
            "mean_latency_ms": st.column_config.NumberColumn("Mean Latency (ms)", format="%.1f"),
            "mean_cer": st.column_config.NumberColumn("Mean CER", format="%.3f"),
            "mean_wer": st.column_config.NumberColumn("Mean WER", format="%.3f"),
            "mean_ocr_confidence": st.column_config.NumberColumn(
                "Mean OCR Conf",
                format="%.3f",
            ),
        },
    )


def render(config_path: str = "configs/default.yaml") -> None:
    """Render Tab 3: Benchmark & Ablation Viewer."""
    st.header("Benchmark & Ablation Viewer", anchor=False)
    st.caption(
        "Compare adaptive restoration (`v0.2.0`) against single fixed filters and ablations "
        "using the bundled verified report, local outputs, an uploaded JSON, or a live quick run."
    )

    ocr_evaluator, ocr_err = get_ocr_evaluator()
    ocr_available = ocr_evaluator is not None
    bench_snap = st.session_state.get("_bench_widget_snapshot")
    if isinstance(bench_snap, dict):
        if "bench_run_with_ocr" not in st.session_state and "bench_run_with_ocr" in bench_snap:
            st.session_state["bench_run_with_ocr"] = bool(bench_snap["bench_run_with_ocr"])
        if (
            "bench_ocr_profile" not in st.session_state
            and bench_snap.get("bench_ocr_profile") in ("ch_v4", "vi_v6")
        ):
            st.session_state["bench_ocr_profile"] = bench_snap["bench_ocr_profile"]
    if not ocr_available:
        st.session_state["bench_run_with_ocr"] = False

    ctrl_up, ctrl_ocr, ctrl_btn = st.columns([1.6, 1.0, 1.0])
    with ctrl_up:
        uploaded_json = st.file_uploader(
            "Upload benchmark_report.json (optional)",
            type=["json"],
            key="bench_uploader",
            help="Load a custom benchmark_report.json generated by the CLI benchmark runner.",
        )
    with ctrl_ocr:
        st.markdown("<div style='height:1.25rem;'></div>", unsafe_allow_html=True)
        run_with_ocr = st.toggle(
            "Include OCR Evaluation (slower)",
            key="bench_run_with_ocr",
            disabled=not ocr_available,
            help=(
                "Run RapidOCR during the in-app quick benchmark to populate CER/WER metrics."
                if ocr_available
                else (ocr_err or "OCR evaluator is unavailable.")
            ),
        )
        profiles = get_available_ocr_profiles()
        selected_bench_profile = str(
            st.selectbox(
                "OCR Profile",
                options=["ch_v4", "vi_v6"],
                index=0,
                format_func=lambda opt: str(profiles.get(opt, {}).get("label", opt)),
                key="bench_ocr_profile",
                disabled=not ocr_available,
                label_visibility="collapsed",
                help="Select OCR recognition profile for the in-app quick benchmark.",
            )
        )
        if not ocr_available:
            st.caption("`[ocr]` extra unavailable; quick run uses PSNR/SSIM/Latency only.")
    with ctrl_btn:
        st.markdown("<div style='height:1.25rem;'></div>", unsafe_allow_html=True)
        run_quick_clicked = st.button(
            "Run Quick In-App Benchmark",
            key="bench_run_quick",
            width="stretch",
            help="Execute a quick synthetic benchmark in a temporary directory without altering repo files.",
        )

    st.session_state["_bench_widget_snapshot"] = {
        "bench_run_with_ocr": bool(run_with_ocr),
        "bench_ocr_profile": selected_bench_profile,
    }

    if run_quick_clicked:
        with st.spinner("Running quick synthetic benchmark in temporary workspace..."):
            if selected_bench_profile == "ch_v4":
                inapp_report, inapp_err = run_quick_inapp_benchmark(
                    config_path=config_path,
                    with_ocr=bool(run_with_ocr),
                )
            else:
                inapp_report, inapp_err = run_quick_inapp_benchmark(
                    config_path=config_path,
                    with_ocr=bool(run_with_ocr),
                    ocr_profile=selected_bench_profile,
                )
        if inapp_err is not None or inapp_report is None:
            st.error(inapp_err or "In-app quick benchmark failed.")
            return
        st.session_state["bench_inapp_report"] = inapp_report
        st.session_state["bench_active_source"] = "inapp"
        if uploaded_json is not None:
            st.session_state["bench_last_upload_sig"] = (uploaded_json.name, uploaded_json.size)

    if uploaded_json is not None:
        upload_sig = (uploaded_json.name, uploaded_json.size)
        if upload_sig != st.session_state.get("bench_last_upload_sig"):
            st.session_state["bench_last_upload_sig"] = upload_sig
            st.session_state["bench_active_source"] = "upload"
    else:
        st.session_state["bench_last_upload_sig"] = None
        if st.session_state.get("bench_active_source") == "upload":
            st.session_state["bench_active_source"] = _default_fallback_source()

    active_source = st.session_state.get("bench_active_source")
    if active_source is None:
        active_source = _default_fallback_source()
        st.session_state["bench_active_source"] = active_source

    if (
        (active_source == "upload" and uploaded_json is None)
        or (active_source == "inapp" and st.session_state.get("bench_inapp_report") is None)
    ):
        active_source = _default_fallback_source()
        st.session_state["bench_active_source"] = active_source
    elif active_source == "local" and not _DEFAULT_REPORT_PATH.is_file():
        active_source = "bundled" if _BUNDLED_REPORT_PATH.is_file() else None
        st.session_state["bench_active_source"] = active_source
    elif active_source == "bundled" and not _BUNDLED_REPORT_PATH.is_file():
        active_source = "local" if _DEFAULT_REPORT_PATH.is_file() else None
        st.session_state["bench_active_source"] = active_source

    report: dict[str, Any] | None = None
    source_badge = ""

    if active_source == "upload" and uploaded_json is not None:
        report, err = parse_benchmark_report_json(uploaded_json.getvalue())
        if err is not None:
            st.error(err)
            return
        source_badge = f"Uploaded JSON (`{uploaded_json.name}`)"
    elif active_source == "inapp":
        report = st.session_state.get("bench_inapp_report")
        source_badge = "In-App Quick Benchmark (Live Run)"
    elif active_source == "local" and _DEFAULT_REPORT_PATH.is_file():
        try:
            raw_text = _DEFAULT_REPORT_PATH.read_text(encoding="utf-8")
        except OSError as exc:
            st.error(f"Could not read `{_DEFAULT_REPORT_PATH}`: {exc}")
            return
        report, err = parse_benchmark_report_json(raw_text)
        if err is not None:
            st.error(f"Error loading `{_DEFAULT_REPORT_PATH}`: {err}")
            return
        source_badge = f"Local Report (`{_DEFAULT_REPORT_PATH}`)"
    elif active_source == "bundled" and _BUNDLED_REPORT_PATH.is_file():
        try:
            raw_text = _BUNDLED_REPORT_PATH.read_text(encoding="utf-8")
        except OSError as exc:
            st.error(f"Could not read `{_BUNDLED_REPORT_PATH}`: {exc}")
            return
        report, err = parse_benchmark_report_json(raw_text)
        if err is not None:
            st.error(f"Error loading `{_BUNDLED_REPORT_PATH}`: {err}")
            return
        source_badge = "Bundled Sample Report (`v0.2.0`, seed=42, OCR included)"
    else:
        st.info(
            "No `data/outputs/benchmark_report.json` or bundled sample report found. "
            "Click **Run Quick In-App Benchmark** above, upload a valid `benchmark_report.json` "
            "file, or generate one via CLI:\n\n"
            "```bash\n"
            "uv run python -m noise_filter_cv.metrics.benchmark --with-ocr\n"
            "```"
        )
        return

    assert report is not None

    st.info(f"**Active Report Source:** {source_badge}")

    m1, m2, m3, m4 = st.columns([0.9, 0.7, 0.8, 1.6])
    m1.metric("Schema Version", str(report.get("schema_version", "unknown")))
    m2.metric("Seed", str(report.get("seed", "-")))
    m3.metric("Quick Mode", str(report.get("quick", False)))
    ocr_engine_val = report.get("ocr_engine")
    ocr_profile_val = report.get("ocr_profile")
    ocr_display = (
        f"{ocr_engine_val} ({ocr_profile_val})"
        if ocr_engine_val and ocr_profile_val
        else str(ocr_engine_val or "off")
    )
    m4.metric("OCR Engine", ocr_display)

    eval_imgs = report.get("eval_images", [])
    eval_docs = report.get("eval_document_images", [])
    st.caption(
        f"**Eval Natural Images ({len(eval_imgs)}):** {', '.join(eval_imgs) or 'none'}  |  "
        f"**Eval Document Images ({len(eval_docs)}):** {', '.join(eval_docs) or 'none'}"
    )

    _render_takeaway_cards(report)

    render_benchmark_export_bar(report, key_prefix="bench")

    _render_benchmark_visualizations(
        report.get("results", []),
        report.get("ocr_by_language"),
    )
