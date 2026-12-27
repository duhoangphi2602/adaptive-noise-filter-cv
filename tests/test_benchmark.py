from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

import noise_filter_cv.metrics.benchmark as benchmark_mod
from noise_filter_cv.classifier.detector import NoiseType
from noise_filter_cv.metrics.benchmark import (
    _SINGLE_FILTER_OVERRIDES,
    _expected_label_matched,
    add_document_shadow,
    add_gaussian_noise,
    add_mixed_noise,
    add_salt_pepper_noise,
    ensure_sample_document_images,
    generate_burst_sequence,
    run_benchmark,
    split_raw_images,
)
from noise_filter_cv.metrics.ocr_eval import OcrEvaluationResult, compute_cer, compute_wer
from noise_filter_cv.pipeline import AdaptiveNoiseFilterPipeline


def _sample_image(shape: tuple[int, ...] = (64, 64, 3), dtype: type = np.uint8) -> np.ndarray:
    rng = np.random.default_rng(123)
    base = rng.integers(40, 215, size=shape, dtype=np.uint8)
    if dtype == np.float32:
        return base.astype(np.float32) / 255.0
    return base


def test_noise_generators_preserve_dtype_shape_and_seed() -> None:
    img_u8 = _sample_image((64, 64, 3), np.uint8)
    img_f32 = _sample_image((64, 64), np.float32)

    sp1 = add_salt_pepper_noise(img_u8, ratio=0.1, rng=np.random.default_rng(7))
    sp2 = add_salt_pepper_noise(img_u8, ratio=0.1, rng=np.random.default_rng(7))
    assert sp1.dtype == np.uint8
    assert sp1.shape == img_u8.shape
    assert np.array_equal(sp1, sp2)

    g1 = add_gaussian_noise(img_f32, sigma=20.0, rng=np.random.default_rng(7))
    assert g1.dtype == np.float32
    assert g1.shape == img_f32.shape
    assert 0.0 <= float(g1.min()) <= float(g1.max()) <= 1.0

    mixed = add_mixed_noise(img_u8, sp_ratio=0.05, sigma=15.0, rng=np.random.default_rng(9))
    assert mixed.dtype == np.uint8
    assert mixed.shape == img_u8.shape

    burst = generate_burst_sequence(img_u8, num_frames=4, sigma=10.0, rng=np.random.default_rng(9))
    assert len(burst) == 4
    assert all(f.shape == img_u8.shape and f.dtype == np.uint8 for f in burst)


def test_noise_generator_validation() -> None:
    img = _sample_image((32, 32), np.uint8)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        add_salt_pepper_noise(img, ratio=1.5, rng=rng)
    with pytest.raises(ValueError):
        add_gaussian_noise(img, sigma=-1.0, rng=rng)
    with pytest.raises(ValueError):
        generate_burst_sequence(img, num_frames=0, sigma=10.0, rng=rng)


def test_split_raw_images_no_overlap() -> None:
    assert split_raw_images([]) == ([], [])
    single = [Path("a.png")]
    assert split_raw_images(single) == ([], single)

    paths = [Path(f"img_{i}.png") for i in range(4)]
    tune, test = split_raw_images(paths, tune_ratio=0.5)
    assert len(tune) == 2
    assert len(test) == 2
    assert set(tune).isdisjoint(set(test))


def test_run_benchmark_quick_creates_reports_and_improves_psnr(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "outputs"
    raw_dir.mkdir()

    # Create 2 clean synthetic images so split_raw_images puts 1 in tune and 1 in test
    for idx in range(2):
        y, x = np.mgrid[0:64, 0:64]
        img = np.clip(40 + (x * 2) + (y * 1), 0, 255).astype(np.uint8)
        cv2.imwrite(str(raw_dir / f"scene_{idx}.png"), img)

    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    report = run_benchmark(
        raw_dir=raw_dir,
        output_dir=out_dir,
        config_path=config_path,
        seed=42,
        quick=True,
    )

    assert (out_dir / "benchmark_report.json").is_file()
    assert (out_dir / "benchmark_report.md").is_file()

    loaded = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    rows = {(r["scenario"], r["method"]): r for r in loaded["results"]}

    assert ("salt_pepper_p=0.15", "adaptive_auto") in rows
    assert ("gaussian_sigma=35", "single_nlm") in rows
    assert ("gaussian_sigma=35", "ablation_clahe_after") in rows
    assert ("mixed_p=0.05_sigma=10", "ablation_reverse_gaussian_first") in rows
    assert ("burst_n=3_sigma=20", "adaptive_auto") in rows

    # Adaptive pipeline must beat no_filter on S&P 0.15
    assert (
        rows[("salt_pepper_p=0.15", "adaptive_auto")]["mean_psnr_db"]
        > rows[("salt_pepper_p=0.15", "no_filter")]["mean_psnr_db"]
    )
    assert len(report["results"]) == len(loaded["results"])


def test_add_document_shadow_preserves_dtype_shape_and_seed() -> None:
    img_u8 = np.full((64, 80, 3), 240, dtype=np.uint8)
    img_f32 = np.full((64, 80, 1), 0.9, dtype=np.float32)

    s1 = add_document_shadow(img_u8, rng=np.random.default_rng(7), mode="diagonal", min_gain=0.35)
    s2 = add_document_shadow(img_u8, rng=np.random.default_rng(7), mode="diagonal", min_gain=0.35)
    assert s1.dtype == np.uint8
    assert s1.shape == img_u8.shape
    assert np.array_equal(s1, s2)
    # Shadow must darken at least part of the uniform page without exceeding original value
    assert s1.min() < s1.max()
    assert int(s1.max()) <= 240

    sr = add_document_shadow(img_f32, rng=np.random.default_rng(11), mode="radial", min_gain=0.4)
    assert sr.dtype == np.float32
    assert sr.shape == img_f32.shape
    assert 0.0 <= float(sr.min()) < float(sr.max()) <= 0.9 + 1e-6

    sa = add_document_shadow(img_u8[:, :, 0], rng=np.random.default_rng(5), mode="auto")
    assert sa.dtype == np.uint8
    assert sa.shape == (64, 80)

    with pytest.raises(ValueError):
        add_document_shadow(img_u8, rng=np.random.default_rng(0), mode="invalid")
    with pytest.raises(ValueError):
        add_document_shadow(img_u8, rng=np.random.default_rng(0), min_gain=0.0)


def test_generate_burst_sequence_low_light_and_validation() -> None:
    img = np.full((32, 32), 200, dtype=np.uint8)
    frames = generate_burst_sequence(
        img, num_frames=3, sigma=5.0, rng=np.random.default_rng(42), brightness_scale=0.65
    )
    assert len(frames) == 3
    assert float(frames[0].mean()) == pytest.approx(200 * 0.65, abs=5.0)

    with pytest.raises(ValueError):
        generate_burst_sequence(
            img, num_frames=2, sigma=5.0, rng=np.random.default_rng(0), brightness_scale=1.5
        )


def _create_mini_raw_and_doc_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Create compact synthetic natural + EN/VI document fixtures for fast integration tests."""
    raw_dir = tmp_path / "raw"
    doc_dir = tmp_path / "docs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)

    y, x = np.mgrid[0:64, 0:64]
    nat_img = np.clip(40 + (x * 2) + (y * 1), 0, 255).astype(np.uint8)
    for idx in range(2):
        cv2.imwrite(str(raw_dir / f"scene_{idx}.png"), nat_img)

    # First 2 alphabetically go to tune; last 2 (_en_ and _vi_) go to test in split_raw_images
    stems_and_gt = [
        ("doc_01_tune_en", "TUNE DOC ONE"),
        ("doc_02_tune_vi", "TÀI LIỆU MẪU"),
        ("doc_en_test_03", "INVOICE 2026 TOTAL 125.00"),
        ("doc_vi_test_04", "HÓA ĐƠN BÁN LẺ TIẾNG VIỆT"),
    ]
    for stem, gt in stems_and_gt:
        page = np.full((96, 128, 3), 245, dtype=np.uint8)
        cv2.putText(page, "DOC 123", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (15, 15, 15), 2)
        cv2.imwrite(str(doc_dir / f"{stem}.png"), page)
        (doc_dir / f"{stem}.txt").write_text(gt + "\n", encoding="utf-8")

    return raw_dir, doc_dir


def _extract_markdown_section(md_text: str, heading: str) -> str:
    """Return markdown content under `## <heading>` up to the next `## ` heading."""
    pattern = rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)"
    match = re.search(pattern, md_text, flags=re.MULTILINE | re.DOTALL)
    assert match is not None, f"Missing markdown section: ## {heading}"
    return match.group(1)


def test_ensure_sample_document_images_creates_paired_gt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_body_sizes: list[int] = []
    orig_render = benchmark_mod._render_document_page

    def _spy_render(spec: dict[str, Any], size: tuple[int, int] = (840, 560)) -> tuple[np.ndarray, str]:
        captured_body_sizes.append(int(spec.get("body_size", 17)))
        return orig_render(spec, size=size)

    monkeypatch.setattr(benchmark_mod, "_render_document_page", _spy_render)

    doc_dir = tmp_path / "docs"
    created = ensure_sample_document_images(doc_dir)
    assert len(created) == 8
    en_pages = [p for p in created if "_en_" in p.stem]
    vi_pages = [p for p in created if "_vi_" in p.stem]
    assert len(en_pages) == 6
    assert len(vi_pages) == 2
    assert len(captured_body_sizes) == 8
    assert all(16 <= size <= 18 for size in captured_body_sizes)

    for img_path in created:
        gt_path = img_path.with_suffix(".txt")
        assert img_path.is_file()
        assert gt_path.is_file()
        assert gt_path.read_text(encoding="utf-8").strip() != ""
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        assert img is not None and img.ndim == 3

    # Calling again is idempotent and returns existing files
    second = ensure_sample_document_images(doc_dir)
    assert second == created


def test_run_benchmark_v020_schema_and_document_scenarios(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "outputs"
    raw_dir.mkdir()
    for idx in range(2):
        y, x = np.mgrid[0:64, 0:64]
        img = np.clip(40 + (x * 2) + (y * 1), 0, 255).astype(np.uint8)
        cv2.imwrite(str(raw_dir / f"scene_{idx}.png"), img)

    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    report = run_benchmark(
        raw_dir=raw_dir,
        output_dir=out_dir,
        config_path=config_path,
        seed=42,
        quick=True,
        with_ocr=False,
    )

    assert report["schema_version"] == "0.2.0"
    assert report["ocr_engine"] is None
    assert len(report["eval_document_images"]) >= 1

    loaded = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "0.2.0"
    assert loaded["ocr_engine"] is None

    rows = {(r["scenario"], r["method"]): r for r in loaded["results"]}
    assert ("document_shadow_sigma=10", "no_filter") in rows
    assert ("document_shadow_sigma=10", "ablation_illum_before_denoise") in rows
    assert ("document_shadow_sigma=10", "adaptive_auto_v010") in rows
    assert ("document_shadow_sigma=10", "adaptive_auto_v020") in rows
    assert ("document_combo_p=0.05_sigma=15", "single_wiener") in rows
    assert ("document_combo_p=0.05_sigma=15", "single_bilateral") in rows
    assert ("document_combo_p=0.05_sigma=15", "single_nlm") in rows
    assert ("document_combo_p=0.05_sigma=15", "ablation_clahe_before") in rows
    assert ("document_combo_p=0.05_sigma=15", "ablation_reverse_gaussian_first") in rows
    assert ("document_ocr_stress_p=0.15_sigma=25", "adaptive_auto_v020") in rows
    assert ("document_burst_n=3_sigma=20", "adaptive_auto_v020") in rows

    for r in loaded["results"]:
        assert r["mean_cer"] is None
        assert r["mean_wer"] is None
        assert r["mean_ocr_confidence"] is None

    assert set(loaded["ocr_by_language"].keys()) == {"en", "vi"}
    for lang_key in ("en", "vi"):
        lang_block = loaded["ocr_by_language"][lang_key]
        assert len(lang_block["documents"]) >= 1
        for stats in lang_block["summary_by_method"].values():
            assert stats["mean_cer"] is None
            assert stats["mean_wer"] is None
            assert stats["mean_ocr_confidence"] is None

    md_text = (out_dir / "benchmark_report.md").read_text(encoding="utf-8")
    assert "## Summary 1 — Single-Frame Document Ablation" in md_text
    assert "## Summary 2 — Document Burst Comparison" in md_text
    assert "## OCR Language Breakdown (EN vs VI)" in md_text
    assert "PP-OCRv4" in md_text
    assert "| Method | Scenarios | PSNR (dB) |" in md_text
    assert "adaptive_auto_v020" in md_text
    assert "adaptive_auto_v010" in md_text


@pytest.mark.parametrize("gaussian_mode", ["wiener", "bilateral", "nlm"])
def test_single_filter_isolation_overrides_exclude_m1_m2_m3(gaussian_mode: str) -> None:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"
    base_pipeline = AdaptiveNoiseFilterPipeline.from_yaml(config_path)
    pipeline_v020 = benchmark_mod._build_v020_pipeline(base_pipeline)

    clean = np.full((96, 128, 3), 245, dtype=np.uint8)
    cv2.putText(clean, "TEXT", (16, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)
    rng = np.random.default_rng(7)
    noisy_doc = add_mixed_noise(
        add_document_shadow(clean, rng=rng, mode="diagonal", min_gain=0.25),
        sp_ratio=0.10,
        sigma=20.0,
        rng=rng,
    )

    isolated = pipeline_v020.run(
        noisy_doc,
        gaussian_mode=gaussian_mode,
        step_overrides=_SINGLE_FILTER_OVERRIDES,
    )
    full_v020 = pipeline_v020.run(noisy_doc)

    assert isolated.applied_filters == [gaussian_mode]
    assert "adaptive_median" not in isolated.applied_filters
    assert "illumination_normalize" not in isolated.applied_filters
    assert "clahe" not in isolated.applied_filters
    assert not any(f.startswith("sharpen") for f in isolated.applied_filters)
    assert full_v020.applied_filters != isolated.applied_filters
    assert not np.array_equal(isolated.image, full_v020.image)


def test_run_benchmark_isolates_single_filters_and_separates_summaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir, doc_dir = _create_mini_raw_and_doc_dirs(tmp_path)
    out_dir = tmp_path / "outputs"
    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"

    recorded_single_filters: list[tuple[str, list[str]]] = []
    orig_run = AdaptiveNoiseFilterPipeline.run

    def _spy_run(
        self: AdaptiveNoiseFilterPipeline,
        input_data: Any,
        gaussian_mode: str | None = None,
        enable_clahe: bool | None = None,
        return_intermediates: bool = False,
        step_overrides: dict[str, bool] | None = None,
    ) -> Any:
        res = orig_run(
            self,
            input_data,
            gaussian_mode=gaussian_mode,
            enable_clahe=enable_clahe,
            return_intermediates=return_intermediates,
            step_overrides=step_overrides,
        )
        if step_overrides == _SINGLE_FILTER_OVERRIDES and gaussian_mode is not None:
            recorded_single_filters.append((gaussian_mode, list(res.applied_filters)))
        return res

    monkeypatch.setattr(AdaptiveNoiseFilterPipeline, "run", _spy_run)

    report = run_benchmark(
        raw_dir=raw_dir,
        doc_dir=doc_dir,
        output_dir=out_dir,
        config_path=config_path,
        seed=42,
        quick=True,
        with_ocr=False,
    )

    # 2 test docs x 3 single-frame document scenarios (shadow, combo, stress) x 3 single modes = 18
    assert len(recorded_single_filters) == 18
    for mode, applied in recorded_single_filters:
        assert applied == [mode]

    rows = {(r["scenario"], r["method"]): r for r in report["results"]}
    assert (
        rows[("document_ocr_stress_p=0.15_sigma=25", "single_bilateral")]["mean_psnr_db"]
        != rows[("document_ocr_stress_p=0.15_sigma=25", "adaptive_auto_v020")]["mean_psnr_db"]
    )

    md_text = (out_dir / "benchmark_report.md").read_text(encoding="utf-8")
    summary_1 = _extract_markdown_section(md_text, "Summary 1 — Single-Frame Document Ablation")
    summary_2 = _extract_markdown_section(md_text, "Summary 2 — Document Burst Comparison")

    s1_rows = [
        line
        for line in summary_1.splitlines()
        if line.startswith("| `")
    ]
    s1_methods = [line.split("|")[1].strip().strip("`") for line in s1_rows]
    s1_counts = [int(line.split("|")[2].strip()) for line in s1_rows]
    assert s1_methods == [
        "no_filter",
        "single_wiener",
        "single_bilateral",
        "single_nlm",
        "ablation_clahe_before",
        "ablation_illum_before_denoise",
        "adaptive_auto_v010",
        "adaptive_auto_v020",
    ]
    # Single-frame common count is 3 (shadow, combo, stress), excluding document_burst_*
    assert s1_counts == [3] * len(s1_methods)
    assert "ablation_reverse_gaussian_first" in summary_1
    assert "Evaluated only on the 2 mixed-noise single-frame document scenarios" in summary_1

    s2_rows = [
        line
        for line in summary_2.splitlines()
        if line.startswith("| `")
    ]
    s2_methods = [line.split("|")[1].strip().strip("`") for line in s2_rows]
    s2_counts = [int(line.split("|")[2].strip()) for line in s2_rows]
    assert s2_methods == ["no_filter", "adaptive_auto_v010", "adaptive_auto_v020"]
    assert s2_counts == [1, 1, 1]
    assert "single_bilateral" not in summary_2
    assert "ablation_clahe_before" not in summary_2


def test_document_ocr_stress_seeded_reproducibility(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir, doc_dir = _create_mini_raw_and_doc_dirs(tmp_path)
    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"

    stress_shadow_gains: list[float] = []
    stress_mixed_params: list[tuple[float, float]] = []
    orig_shadow = benchmark_mod.add_document_shadow
    orig_mixed = benchmark_mod.add_mixed_noise

    def _spy_shadow(
        image: np.ndarray,
        rng: np.random.Generator,
        mode: str = "auto",
        min_gain: float = 0.35,
    ) -> np.ndarray:
        stress_shadow_gains.append(min_gain)
        return orig_shadow(image, rng=rng, mode=mode, min_gain=min_gain)

    def _spy_mixed(
        image: np.ndarray,
        sp_ratio: float,
        sigma: float,
        rng: np.random.Generator,
    ) -> np.ndarray:
        stress_mixed_params.append((sp_ratio, sigma))
        return orig_mixed(image, sp_ratio=sp_ratio, sigma=sigma, rng=rng)

    monkeypatch.setattr(benchmark_mod, "add_document_shadow", _spy_shadow)
    monkeypatch.setattr(benchmark_mod, "add_mixed_noise", _spy_mixed)

    rep1 = run_benchmark(
        raw_dir=raw_dir,
        doc_dir=doc_dir,
        output_dir=tmp_path / "out1",
        config_path=config_path,
        seed=42,
        quick=True,
        with_ocr=False,
    )
    rep2 = run_benchmark(
        raw_dir=raw_dir,
        doc_dir=doc_dir,
        output_dir=tmp_path / "out2",
        config_path=config_path,
        seed=42,
        quick=True,
        with_ocr=False,
    )
    rep_diff = run_benchmark(
        raw_dir=raw_dir,
        doc_dir=doc_dir,
        output_dir=tmp_path / "out3",
        config_path=config_path,
        seed=99,
        quick=True,
        with_ocr=False,
    )

    assert 0.22 in stress_shadow_gains
    assert (0.15, 25.0) in stress_mixed_params

    stress_rows_1 = {
        r["method"]: r
        for r in rep1["results"]
        if r["scenario"] == "document_ocr_stress_p=0.15_sigma=25"
    }
    stress_rows_2 = {
        r["method"]: r
        for r in rep2["results"]
        if r["scenario"] == "document_ocr_stress_p=0.15_sigma=25"
    }
    stress_rows_diff = {
        r["method"]: r
        for r in rep_diff["results"]
        if r["scenario"] == "document_ocr_stress_p=0.15_sigma=25"
    }

    expected_methods = {
        "no_filter",
        "single_wiener",
        "single_bilateral",
        "single_nlm",
        "ablation_clahe_before",
        "ablation_reverse_gaussian_first",
        "ablation_illum_before_denoise",
        "adaptive_auto_v010",
        "adaptive_auto_v020",
    }
    assert set(stress_rows_1.keys()) == expected_methods
    for method in expected_methods:
        assert stress_rows_1[method]["mean_psnr_db"] == pytest.approx(
            stress_rows_2[method]["mean_psnr_db"], abs=1e-12
        )
        assert stress_rows_1[method]["mean_ssim"] == pytest.approx(
            stress_rows_2[method]["mean_ssim"], abs=1e-12
        )

    assert stress_rows_1["no_filter"]["mean_psnr_db"] != pytest.approx(
        stress_rows_diff["no_filter"]["mean_psnr_db"], abs=1e-6
    )
    assert _expected_label_matched(
        "document_ocr_stress_p=0.15_sigma=25",
        [NoiseType.SALT_PEPPER, NoiseType.GAUSSIAN],
    )
    assert not _expected_label_matched(
        "document_ocr_stress_p=0.15_sigma=25",
        [NoiseType.GAUSSIAN],
    )


def test_run_benchmark_with_mocked_ocr_populates_language_breakdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir, doc_dir = _create_mini_raw_and_doc_dirs(tmp_path)
    out_dir = tmp_path / "outputs"
    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"

    class FakeOcrEvaluator:
        def evaluate(self, image: np.ndarray, ground_truth: str) -> OcrEvaluationResult:
            is_vi = "VIỆT" in ground_truth
            if is_vi:
                pred = "HOA DON BAN LE TIENG VIET"
                conf = 0.72
            else:
                pred = "INVOICE 2026 TOTAL 125.00"
                conf = 0.94
            return OcrEvaluationResult(
                predicted_text=pred,
                ground_truth=ground_truth,
                cer=compute_cer(ground_truth, pred),
                wer=compute_wer(ground_truth, pred),
                mean_confidence=conf,
                num_boxes=1,
                boxes=[],
            )

    import noise_filter_cv.metrics.ocr_eval as ocr_eval_mod

    monkeypatch.setattr(ocr_eval_mod, "OcrEvaluator", FakeOcrEvaluator)
    monkeypatch.setattr(benchmark_mod, "_get_ocr_engine_version", lambda: "rapidocr-onnxruntime==mock")

    report = run_benchmark(
        raw_dir=raw_dir,
        doc_dir=doc_dir,
        output_dir=out_dir,
        config_path=config_path,
        seed=42,
        quick=True,
        with_ocr=True,
    )

    loaded = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert report["ocr_engine"] == "rapidocr-onnxruntime==mock"
    assert loaded["ocr_engine"] == "rapidocr-onnxruntime==mock"

    doc_entries = [r for r in loaded["results"] if r["scenario"].startswith("document_")]
    nat_entries = [r for r in loaded["results"] if not r["scenario"].startswith("document_")]
    assert doc_entries and nat_entries
    assert all(r["mean_cer"] is not None for r in doc_entries)
    assert all(r["mean_wer"] is not None for r in doc_entries)
    assert all(r["mean_ocr_confidence"] is not None for r in doc_entries)
    assert all(r["mean_cer"] is None for r in nat_entries)

    lang_split = loaded["ocr_by_language"]
    assert set(lang_split.keys()) == {"en", "vi"}
    assert lang_split["en"]["documents"] == ["doc_en_test_03.png"]
    assert lang_split["vi"]["documents"] == ["doc_vi_test_04.png"]

    for lang_key, expected_conf in (("en", 0.94), ("vi", 0.72)):
        section = lang_split[lang_key]
        assert section["summary_by_method"]
        assert section["results"]
        for stats in section["summary_by_method"].values():
            assert stats["mean_cer"] is not None
            assert stats["mean_wer"] is not None
            assert stats["mean_ocr_confidence"] == pytest.approx(expected_conf)
        for row in section["results"]:
            assert row["mean_cer"] is not None
            assert row["mean_wer"] is not None
            assert row["mean_ocr_confidence"] == pytest.approx(expected_conf)

    assert lang_split["en"]["summary_by_method"]["adaptive_auto_v020"]["mean_cer"] == pytest.approx(0.0)
    assert lang_split["vi"]["summary_by_method"]["adaptive_auto_v020"]["mean_cer"] > 0.0

    md_text = (out_dir / "benchmark_report.md").read_text(encoding="utf-8")
    ocr_section = _extract_markdown_section(md_text, "OCR Language Breakdown (EN vs VI)")
    assert "PP-OCRv4" in ocr_section
    assert "Vietnamese" in ocr_section
    assert "### English Documents (EN)" in ocr_section
    assert "### Vietnamese Documents (VI)" in ocr_section
    assert "0.9400" in ocr_section
    assert "0.7200" in ocr_section
    assert loaded["ocr_profile"] == "ch_v4"


def test_benchmark_cli_ocr_profile_vi_v6_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir, doc_dir = _create_mini_raw_and_doc_dirs(tmp_path)
    out_dir = tmp_path / "outputs_vi"
    config_path = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"

    init_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class SpyOcrEvaluator:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            init_calls.append((args, kwargs))

        def evaluate(self, image: np.ndarray, ground_truth: str) -> OcrEvaluationResult:
            pred = ground_truth.strip()
            return OcrEvaluationResult(
                predicted_text=pred,
                ground_truth=ground_truth,
                cer=0.0,
                wer=0.0,
                mean_confidence=0.95,
                num_boxes=1,
                boxes=[],
            )

    import noise_filter_cv.metrics.ocr_eval as ocr_eval_mod

    monkeypatch.setattr(ocr_eval_mod, "OcrEvaluator", SpyOcrEvaluator)
    monkeypatch.setattr(benchmark_mod, "_get_ocr_engine_version", lambda: "rapidocr-onnxruntime==mock")

    exit_code = benchmark_mod.main(
        [
            "--raw-dir",
            str(raw_dir),
            "--doc-dir",
            str(doc_dir),
            "--output-dir",
            str(out_dir),
            "--config",
            str(config_path),
            "--quick",
            "--with-ocr",
            "--ocr-profile",
            "vi_v6",
        ]
    )
    assert exit_code == 0
    assert init_calls == [((), {"model_profile": "vi_v6"})]

    loaded = json.loads((out_dir / "benchmark_report.json").read_text(encoding="utf-8"))
    assert loaded["ocr_profile"] == "vi_v6"
    md_text = (out_dir / "benchmark_report.md").read_text(encoding="utf-8")
    assert "**OCR Profile:** `vi_v6`" in md_text
    assert loaded["ocr_by_language"]["vi"]["summary_by_method"]["adaptive_auto_v020"]["mean_cer"] == pytest.approx(0.0)

    # Without OCR, ocr_profile is recorded as None
    out_no_ocr = tmp_path / "outputs_no_ocr"
    rep_no_ocr = run_benchmark(
        raw_dir=raw_dir,
        doc_dir=doc_dir,
        output_dir=out_no_ocr,
        config_path=config_path,
        seed=42,
        quick=True,
        with_ocr=False,
    )
    assert rep_no_ocr["ocr_profile"] is None
