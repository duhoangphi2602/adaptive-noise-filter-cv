from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from noise_filter_cv import AdaptiveNoiseFilterPipeline, PipelineResult

_REPO_ROOT = Path(__file__).resolve().parent.parent


@st.cache_resource
def get_pipeline(config_path: str = "configs/default.yaml") -> AdaptiveNoiseFilterPipeline:
    """Load and cache AdaptiveNoiseFilterPipeline from YAML config."""
    path = Path(config_path)
    if path.is_file():
        return AdaptiveNoiseFilterPipeline.from_yaml(path)
    return AdaptiveNoiseFilterPipeline()


@st.cache_resource
def _load_ocr_evaluator(model_profile: str = "ch_v4") -> Any:
    """Load and cache OcrEvaluator for a profile; raises on failure (no negative cache)."""
    from noise_filter_cv.metrics.ocr_eval import OcrEvaluator, normalize_ocr_profile

    profile = normalize_ocr_profile(model_profile)
    if profile == "ch_v4":
        return OcrEvaluator()
    return OcrEvaluator(model_profile=profile)


def get_ocr_evaluator(model_profile: str = "ch_v4") -> tuple[Any | None, str | None]:
    """Lazy-load OcrEvaluator with graceful fallback if [ocr] extra or weights are unavailable."""
    try:
        return _load_ocr_evaluator(model_profile), None
    except ImportError:
        msg = (
            "Optional `[ocr]` dependency (`rapidocr-onnxruntime`) is not installed. "
            "Run `uv sync --locked --extra ocr` to enable OCR evaluation and token diffing."
        )
        return None, msg
    except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover - defensive runtime guard
        return None, f"OCR evaluator ({model_profile}) could not be initialized: {exc}"


def _execute_pipeline_uncached(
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


@st.cache_data(max_entries=12, ttl=300, show_spinner=False)
def _run_cached_pipeline(
    is_burst: bool,
    frame_keys: tuple[tuple[bytes, tuple[int, ...], str], ...],
    config_key: str,
    pipeline_type: str,
    gaussian_mode: str,
    clahe_mode: str | None,
    step_overrides_key: tuple[tuple[str, bool], ...] | None,
    enable_clahe: bool | None,
    return_intermediates: bool,
    _pipeline: AdaptiveNoiseFilterPipeline,
) -> PipelineResult:
    """Cached pipeline execution keyed by frame bytes/shape/dtype and normalized config/params."""
    _ = (config_key, pipeline_type)
    frames = [
        np.frombuffer(buf, dtype=np.dtype(dtype_str)).reshape(shape).copy()
        for buf, shape, dtype_str in frame_keys
    ]
    input_data: np.ndarray | list[np.ndarray] = frames if is_burst else frames[0]
    step_overrides = dict(step_overrides_key) if step_overrides_key is not None else None
    return _execute_pipeline_uncached(
        _pipeline,
        input_data,
        gaussian_mode=gaussian_mode,
        clahe_mode=clahe_mode,
        step_overrides=step_overrides,
        enable_clahe=enable_clahe,
        return_intermediates=return_intermediates,
    )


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
    """Execute pipeline via ``@st.cache_data`` without mutating ``pipeline.config`` in-place."""
    if isinstance(input_data, list):
        if len(input_data) == 0:
            return _execute_pipeline_uncached(
                pipeline,
                input_data,
                gaussian_mode=gaussian_mode,
                clahe_mode=clahe_mode,
                step_overrides=step_overrides,
                enable_clahe=enable_clahe,
                return_intermediates=return_intermediates,
            )
        is_burst = True
        frame_keys = tuple(
            (arr.tobytes(), arr.shape, str(arr.dtype))
            for arr in (np.ascontiguousarray(frame) for frame in input_data)
        )
    else:
        is_burst = False
        arr = np.ascontiguousarray(input_data)
        frame_keys = ((arr.tobytes(), arr.shape, str(arr.dtype)),)

    config_key = json.dumps(pipeline.config, sort_keys=True, default=str)
    pipeline_type = f"{type(pipeline).__module__}.{type(pipeline).__qualname__}"
    step_overrides_key = (
        tuple(sorted((str(k), bool(v)) for k, v in step_overrides.items()))
        if step_overrides is not None
        else None
    )

    return _run_cached_pipeline(
        is_burst,
        frame_keys,
        config_key,
        pipeline_type,
        gaussian_mode,
        clahe_mode,
        step_overrides_key,
        enable_clahe,
        return_intermediates,
        _pipeline=pipeline,
    )


def run_quick_inapp_benchmark(
    config_path: str = "configs/default.yaml",
    *,
    with_ocr: bool = False,
    seed: int = 42,
    ocr_profile: str = "ch_v4",
) -> tuple[dict[str, Any] | None, str | None]:
    """Run quick synthetic benchmark into a temporary directory without mutating repo outputs."""
    if with_ocr:
        evaluator, err = (
            get_ocr_evaluator()
            if ocr_profile == "ch_v4"
            else get_ocr_evaluator(model_profile=ocr_profile)
        )
        if evaluator is None:
            return None, err

    try:
        from noise_filter_cv.metrics.benchmark import run_benchmark

        cfg_path = Path(config_path)
        if not cfg_path.is_file() and not cfg_path.is_absolute():
            candidate = _REPO_ROOT / cfg_path
            if candidate.is_file():
                cfg_path = candidate

        raw_dir = Path("data/raw")
        if not raw_dir.exists() and (_REPO_ROOT / "data" / "raw").exists():
            raw_dir = _REPO_ROOT / "data" / "raw"

        with tempfile.TemporaryDirectory() as tmp_dir:
            bench_kwargs: dict[str, Any] = {
                "raw_dir": raw_dir,
                "output_dir": Path(tmp_dir),
                "config_path": cfg_path,
                "seed": int(seed),
                "quick": True,
                "with_ocr": bool(with_ocr),
            }
            if ocr_profile != "ch_v4":
                bench_kwargs["ocr_profile"] = ocr_profile
            report = run_benchmark(**bench_kwargs)
        return report, None
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return None, f"In-app quick benchmark failed: {exc}"
