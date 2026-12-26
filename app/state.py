from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from noise_filter_cv import AdaptiveNoiseFilterPipeline, PipelineResult


@st.cache_resource
def get_pipeline(config_path: str = "configs/default.yaml") -> AdaptiveNoiseFilterPipeline:
    """Load and cache AdaptiveNoiseFilterPipeline from YAML config."""
    path = Path(config_path)
    if path.is_file():
        return AdaptiveNoiseFilterPipeline.from_yaml(path)
    return AdaptiveNoiseFilterPipeline()


@st.cache_resource
def get_ocr_evaluator() -> tuple[Any | None, str | None]:
    """Lazy-load OcrEvaluator with graceful fallback if [ocr] extra is missing."""
    try:
        from noise_filter_cv.metrics.ocr_eval import OcrEvaluator

        return OcrEvaluator(), None
    except ImportError:
        msg = (
            "Optional `[ocr]` dependency (`rapidocr-onnxruntime`) is not installed. "
            "Run `uv sync --locked --extra ocr` to enable OCR evaluation and token diffing."
        )
        return None, msg
    except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover - defensive runtime guard
        return None, f"OCR evaluator could not be initialized: {exc}"


def run_pipeline_with_ui_settings(
    pipeline: AdaptiveNoiseFilterPipeline,
    input_data: np.ndarray | list[np.ndarray],
    *,
    gaussian_mode: str = "auto",
    clahe_mode: str | None = None,
    step_overrides: dict[str, bool] | None = None,
    enable_clahe: bool | None = None,
    return_intermediates: bool = True,
) -> PipelineResult:
    """Execute pipeline without mutating cached ``pipeline.config`` in-place.

    When ``clahe_mode`` differs from the cached YAML config, clones ``pipeline.config``
    and builds a lightweight per-run ``AdaptiveNoiseFilterPipeline`` instance.
    """
    cached_clahe_mode = str(
        pipeline.config.get("postprocessing", {}).get("clahe", {}).get("mode", "off")
    )
    if clahe_mode is not None and clahe_mode != cached_clahe_mode:
        cfg = copy.deepcopy(pipeline.config)
        cfg.setdefault("postprocessing", {}).setdefault("clahe", {})["mode"] = clahe_mode
        active_pipeline = AdaptiveNoiseFilterPipeline(cfg)
    else:
        active_pipeline = pipeline

    return active_pipeline.run(
        input_data,
        gaussian_mode=gaussian_mode,
        enable_clahe=enable_clahe,
        return_intermediates=return_intermediates,
        step_overrides=step_overrides,
    )
