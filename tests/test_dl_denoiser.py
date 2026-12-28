from __future__ import annotations

import numpy as np
import pytest

from noise_filter_cv import AdaptiveNoiseFilterPipeline
from noise_filter_cv.filters import dl_denoise_filter, is_onnx_denoiser_available
from noise_filter_cv.filters import dl_denoiser as dl_mod


class _DummyInput:
    name = "input"


class _DummySession:
    def get_inputs(self):
        return [_DummyInput()]

    def run(self, _outputs, feed):
        arr = feed["input"]
        return [np.clip(arr * 0.95 + 0.025, 0.0, 1.0).astype(np.float32)]


def test_dl_denoise_filter_preserves_shapes_and_dtypes_with_mock(monkeypatch, tmp_path) -> None:
    dummy_model = tmp_path / "dummy.onnx"
    dummy_model.write_bytes(b"onnx")
    monkeypatch.setattr(dl_mod, "_get_onnx_session", lambda _path: _DummySession())

    for shape, dtype in (
        ((53, 77), np.uint8),
        ((53, 77), np.float32),
        ((53, 77, 1), np.uint8),
        ((53, 77, 3), np.uint8),
        ((53, 77, 3), np.float32),
    ):
        if dtype == np.uint8:
            img = np.full(shape, 180, dtype=np.uint8)
        else:
            img = np.full(shape, 0.7, dtype=np.float32)

        out = dl_denoise_filter(img, model_path=dummy_model)
        assert out.shape == shape
        assert out.dtype == dtype


def test_dl_denoise_empty_and_missing_model(tmp_path) -> None:
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    assert dl_denoise_filter(empty).shape == (0, 0, 3)
    assert not is_onnx_denoiser_available(tmp_path / "missing.onnx")


def test_pipeline_hybrid_auto_routes_by_sigma(monkeypatch) -> None:
    monkeypatch.setattr(
        "noise_filter_cv.pipeline.is_onnx_denoiser_available",
        lambda _path=None: True,
    )
    monkeypatch.setattr(
        "noise_filter_cv.pipeline.dl_denoise_filter",
        lambda img, model_path=None: img,
    )

    pipeline = AdaptiveNoiseFilterPipeline.from_yaml("configs/default.yaml")
    assert pipeline._select_gaussian_filter(25.0, "hybrid_auto") == "hybrid_onnx"
    assert pipeline._select_gaussian_filter(15.0, "hybrid_auto") == "nlm"
    assert pipeline._select_gaussian_filter(9.5, "hybrid_auto") == "bilateral"
    assert pipeline._select_gaussian_filter(5.0, "hybrid_auto") == "wiener"
    assert pipeline._select_gaussian_filter(5.0, "hybrid_onnx") == "hybrid_onnx"


def test_pipeline_hybrid_auto_falls_back_when_onnx_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(
        "noise_filter_cv.pipeline.is_onnx_denoiser_available",
        lambda _path=None: False,
    )
    pipeline = AdaptiveNoiseFilterPipeline.from_yaml("configs/default.yaml")
    assert pipeline._select_gaussian_filter(25.0, "hybrid_auto") == "nlm"


@pytest.mark.skipif(
    not is_onnx_denoiser_available(),
    reason="onnxruntime or models/vi_doc_denoiser.onnx not available in environment",
)
def test_real_vi_doc_onnx_denoiser_reduces_heavy_gaussian() -> None:
    rng = np.random.default_rng(42)
    clean = np.full((96, 128, 3), 235, dtype=np.uint8)
    clean[30:40, 20:100] = 25
    noisy = np.clip(
        clean.astype(np.float32) + rng.normal(0.0, 35.0, size=clean.shape),
        0,
        255,
    ).astype(np.uint8)

    pipeline = AdaptiveNoiseFilterPipeline.from_yaml("configs/default.yaml")
    res = pipeline.run(noisy, gaussian_mode="hybrid_onnx", return_intermediates=True)

    assert "hybrid_onnx" in res.applied_filters
    assert res.image.shape == noisy.shape
    assert res.image.dtype == np.uint8

    mse_in = float(np.mean((noisy.astype(np.float32) - clean.astype(np.float32)) ** 2))
    mse_out = float(np.mean((res.image.astype(np.float32) - clean.astype(np.float32)) ** 2))
    assert mse_out < mse_in
