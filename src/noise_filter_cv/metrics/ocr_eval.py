from __future__ import annotations

import copy
import difflib
import hashlib
import os
import re
import tempfile
import unicodedata
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_WHITESPACE_RE = re.compile(r"\s+")

OCR_MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "ch_v4": {
        "label": "Default (PP-OCRv4 ch — EN/ZH)",
        "description": "Bundled RapidOCR PP-OCRv4 recognition model (English & Chinese; no download).",
        "filename": None,
        "url": None,
        "sha256": None,
        "size_bytes": None,
        "min_bytes": None,
    },
    "vi_v6": {
        "label": "Vietnamese Diacritics (PP-OCRv6 vi)",
        "description": (
            "PP-OCRv6 Vietnamese/Latin recognition ONNX model with full diacritic support (~21 MB)."
        ),
        "filename": "rec_vi.onnx",
        "url": "https://huggingface.co/antialberteinstein/PP-OCRv6-small-rec-vi/resolve/main/rec_vi.onnx",
        "sha256": "1494d0e5b66ff958851e89d228a8813ae2214a42f6d7594e5b2b695678853c54",
        "size_bytes": 21261117,
        "min_bytes": 1_000_000,
    },
}

_OCR_PROFILE_ALIASES: dict[str, str] = {
    "default": "ch_v4",
    "ch": "ch_v4",
    "vi": "vi_v6",
}


def normalize_ocr_profile(model_profile: str) -> str:
    """Normalize OCR profile name or alias to canonical profile key."""
    if not isinstance(model_profile, str):
        raise TypeError(f"model_profile must be a string, got {type(model_profile).__name__}")
    key = model_profile.strip().lower()
    key = _OCR_PROFILE_ALIASES.get(key, key)
    if key not in OCR_MODEL_PROFILES:
        valid = ", ".join(sorted(OCR_MODEL_PROFILES))
        raise ValueError(f"Unknown OCR model profile {model_profile!r}. Expected one of: {valid}")
    return key


def get_available_ocr_profiles() -> dict[str, dict[str, Any]]:
    """Return a deep copy of supported OCR model profile metadata."""
    return copy.deepcopy(OCR_MODEL_PROFILES)


def _resolve_cache_dir(model_cache_dir: str | Path | None) -> Path:
    if model_cache_dir is not None:
        return Path(model_cache_dir)
    env_dir = os.environ.get("NOISE_FILTER_CV_OCR_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    return Path.home() / ".cache" / "noise_filter_cv" / "ocr_models"


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _download_ocr_model(
    url: str,
    dest_path: Path,
    *,
    expected_sha256: str,
    min_bytes: int = 1_000_000,
    timeout: float = 60.0,
) -> None:
    """Download OCR model atomically via temp file with size and SHA-256 verification."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            hasher = hashlib.sha256()
            total_bytes = 0
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "noise-filter-cv/0.3"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    tmp_file.write(chunk)
                    hasher.update(chunk)
                    total_bytes += len(chunk)

        if total_bytes < min_bytes:
            raise RuntimeError(
                f"Downloaded OCR model from {url} is unexpectedly small "
                f"({total_bytes} bytes < {min_bytes} bytes). "
                "Use model_profile='ch_v4' or pass rec_model_path=/path/to/rec_vi.onnx."
            )
        actual_sha256 = hasher.hexdigest()
        if actual_sha256 != expected_sha256:
            raise RuntimeError(
                f"SHA-256 verification failed for downloaded OCR model from {url}: "
                f"expected {expected_sha256}, got {actual_sha256}. "
                "Use model_profile='ch_v4' or pass rec_model_path=/path/to/rec_vi.onnx."
            )
        os.replace(tmp_path, dest_path)
        tmp_path = None
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        raise RuntimeError(
            f"Failed to download OCR model from {url}: {exc}. "
            "Use model_profile='ch_v4' or pass rec_model_path=/path/to/rec_vi.onnx."
        ) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def resolve_ocr_model_paths(
    model_profile: str = "ch_v4",
    *,
    rec_model_path: str | Path | None = None,
    rec_keys_path: str | Path | None = None,
    model_cache_dir: str | Path | None = None,
    auto_download: bool = True,
) -> tuple[Path | None, Path | None]:
    """Resolve recognition model and optional dictionary paths for the requested profile."""
    profile_key = normalize_ocr_profile(model_profile)

    if rec_model_path is not None:
        model_path = Path(rec_model_path)
        if not model_path.is_file():
            raise FileNotFoundError(f"Explicit rec_model_path does not exist: {model_path}")
        keys_path = Path(rec_keys_path) if rec_keys_path is not None else None
        if keys_path is not None and not keys_path.is_file():
            raise FileNotFoundError(f"Explicit rec_keys_path does not exist: {keys_path}")
        return model_path, keys_path

    if rec_keys_path is not None:
        keys_path = Path(rec_keys_path)
        if not keys_path.is_file():
            raise FileNotFoundError(f"Explicit rec_keys_path does not exist: {keys_path}")
    else:
        keys_path = None

    if profile_key == "ch_v4":
        return None, keys_path

    meta = OCR_MODEL_PROFILES[profile_key]
    filename = str(meta["filename"])
    expected_sha256 = str(meta["sha256"])
    min_bytes = int(meta["min_bytes"])
    url = str(meta["url"])

    cache_dir = _resolve_cache_dir(model_cache_dir)
    target_path = cache_dir / filename

    if target_path.is_file():
        size_ok = target_path.stat().st_size >= min_bytes
        hash_ok = _sha256_file(target_path) == expected_sha256 if size_ok else False
        if size_ok and hash_ok:
            return target_path, keys_path
        if not auto_download:
            raise RuntimeError(
                f"Cached OCR model at '{target_path}' failed SHA-256 verification. "
                "Delete the corrupted file, set auto_download=True, or fall back to "
                "model_profile='ch_v4'."
            )
    elif not auto_download:
        raise FileNotFoundError(
            f"OCR model '{target_path}' not found in cache and auto_download=False. "
            f"Download {filename} or pass rec_model_path=..., or use model_profile='ch_v4'."
        )

    _download_ocr_model(
        url,
        target_path,
        expected_sha256=expected_sha256,
        min_bytes=min_bytes,
    )
    return target_path, keys_path


@dataclass(frozen=True)
class OcrEvaluationResult:
    """Structured OCR evaluation output for a single image against ground truth."""

    predicted_text: str
    ground_truth: str
    cer: float
    wer: float
    mean_confidence: float
    num_boxes: int
    boxes: list[dict[str, Any]]


def normalize_ocr_text(text: str, *, lowercase: bool = False) -> str:
    """Normalize text with Unicode NFC, collapsed whitespace, and optional lowercasing."""
    normalized = _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFC", text)).strip()
    return normalized.lower() if lowercase else normalized


def _levenshtein_distance(seq_a: str | list[str], seq_b: str | list[str]) -> int:
    """Compute exact Levenshtein edit distance in O(min(len(a), len(b))) memory."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a

    len_b = len(seq_b)
    if len_b == 0:
        return len(seq_a)

    prev_row = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr_row = [i] + [0] * len_b
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr_row[j] = min(
                prev_row[j] + 1,        # deletion
                curr_row[j - 1] + 1,    # insertion
                prev_row[j - 1] + cost, # substitution
            )
        prev_row = curr_row
    return prev_row[len_b]


def compute_cer(reference: str, hypothesis: str, *, normalize: bool = True) -> float:
    """Compute Character Error Rate (CER >= 0.0; lower is better)."""
    ref = normalize_ocr_text(reference) if normalize else reference
    hyp = normalize_ocr_text(hypothesis) if normalize else hypothesis
    if not ref and not hyp:
        return 0.0
    return _levenshtein_distance(ref, hyp) / max(1, len(ref))


def compute_wer(reference: str, hypothesis: str, *, normalize: bool = True) -> float:
    """Compute Word Error Rate (WER >= 0.0; lower is better)."""
    ref = normalize_ocr_text(reference) if normalize else reference
    hyp = normalize_ocr_text(hypothesis) if normalize else hypothesis
    ref_words = ref.split()
    hyp_words = hyp.split()
    if not ref_words and not hyp_words:
        return 0.0
    return _levenshtein_distance(ref_words, hyp_words) / max(1, len(ref_words))


def diff_ocr_texts(before: str, after: str) -> list[dict[str, str]]:
    """Compute token-level diff between two OCR outputs using SequenceMatcher.

    Returns a list of dicts matching docs/demo-spec.md Section 4.2:
        [{"op": "equal" | "replace" | "delete" | "insert", "before": str, "after": str}]
    """
    before_tokens = normalize_ocr_text(before).split()
    after_tokens = normalize_ocr_text(after).split()
    matcher = difflib.SequenceMatcher(a=before_tokens, b=after_tokens, autojunk=False)
    diff: list[dict[str, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        diff.append(
            {
                "op": tag,
                "before": " ".join(before_tokens[i1:i2]),
                "after": " ".join(after_tokens[j1:j2]),
            }
        )
    return diff


def _to_uint8_bgr(image: np.ndarray) -> np.ndarray:
    """Convert uint8 or float32 [0, 1] image (2D, (H,W,1), or 3D) to uint8 BGR."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.dtype != np.uint8:
        arr = np.clip(arr.astype(np.float32) * 255.0, 0.0, 255.0).round().astype(np.uint8)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    if arr.ndim == 3 and arr.shape[2] == 3:
        return arr
    raise ValueError(f"Unsupported image shape for OCR: {arr.shape}")


def _sort_boxes_reading_order(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort OCR boxes in natural reading order: top-to-bottom rows, then left-to-right."""
    if len(boxes) <= 1:
        return list(boxes)

    metrics: list[tuple[float, float, float, dict[str, Any]]] = []
    heights: list[float] = []
    for box in boxes:
        pts = box["polygon"]
        ys = [float(p[1]) for p in pts]
        xs = [float(p[0]) for p in pts]
        y_center = (min(ys) + max(ys)) / 2.0
        x_min = min(xs)
        height = max(1.0, max(ys) - min(ys))
        heights.append(height)
        metrics.append((y_center, x_min, height, box))

    row_tol = max(4.0, 0.5 * float(np.median(heights)))
    metrics.sort(key=lambda item: (item[0], item[1]))

    rows: list[list[tuple[float, float, float, dict[str, Any]]]] = []
    row_centers: list[float] = []
    for item in metrics:
        y_center = item[0]
        if not rows or abs(y_center - row_centers[-1]) > row_tol:
            rows.append([item])
            row_centers.append(y_center)
        else:
            rows[-1].append(item)
            row_centers[-1] = float(np.mean([entry[0] for entry in rows[-1]]))

    ordered: list[dict[str, Any]] = []
    for row in rows:
        row.sort(key=lambda item: item[1])
        ordered.extend(item[3] for item in row)
    return ordered


class OcrEvaluator:
    """Lazy-loading wrapper around RapidOCR ONNX for document denoising evaluation."""

    def __init__(
        self,
        model_profile: str = "ch_v4",
        *,
        rec_model_path: str | Path | None = None,
        rec_keys_path: str | Path | None = None,
        model_cache_dir: str | Path | None = None,
        auto_download: bool = True,
    ) -> None:
        self.model_profile = normalize_ocr_profile(model_profile)
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise ImportError(
                "Optional dependency 'rapidocr-onnxruntime' is not installed. "
                "Run: uv sync --extra ocr"
            ) from exc

        resolved_model, resolved_keys = resolve_ocr_model_paths(
            self.model_profile,
            rec_model_path=rec_model_path,
            rec_keys_path=rec_keys_path,
            model_cache_dir=model_cache_dir,
            auto_download=auto_download,
        )
        engine_kwargs: dict[str, Any] = {}
        if resolved_model is not None:
            engine_kwargs["rec_model_path"] = str(resolved_model)
        if resolved_keys is not None:
            engine_kwargs["rec_keys_path"] = str(resolved_keys)
        self._engine = RapidOCR(**engine_kwargs)

    def run_ocr(self, image: np.ndarray) -> tuple[str, float, list[dict[str, Any]]]:
        """Run OCR on a uint8 or float32 [0, 1] image.

        Returns:
            (predicted_text, mean_confidence, ordered_boxes)
        """
        bgr = _to_uint8_bgr(image)
        raw_result, _ = self._engine(bgr)
        if not raw_result:
            return "", 0.0, []

        boxes: list[dict[str, Any]] = []
        for item in raw_result:
            if len(item) < 3:
                continue
            polygon_raw, text_raw, conf_raw = item[0], item[1], item[2]
            text = str(text_raw).strip()
            if not text:
                continue
            polygon = [[float(pt[0]), float(pt[1])] for pt in polygon_raw]
            confidence = float(conf_raw)
            boxes.append(
                {
                    "text": text,
                    "confidence": confidence,
                    "polygon": polygon,
                }
            )

        if not boxes:
            return "", 0.0, []

        ordered = _sort_boxes_reading_order(boxes)
        predicted_text = " ".join(b["text"] for b in ordered)
        mean_confidence = float(np.mean([b["confidence"] for b in ordered]))
        return predicted_text, mean_confidence, ordered

    def evaluate(self, image: np.ndarray, ground_truth: str) -> OcrEvaluationResult:
        """Run OCR and compute CER, WER, and mean confidence against ground truth."""
        predicted_text, mean_confidence, boxes = self.run_ocr(image)
        return OcrEvaluationResult(
            predicted_text=predicted_text,
            ground_truth=ground_truth,
            cer=compute_cer(ground_truth, predicted_text),
            wer=compute_wer(ground_truth, predicted_text),
            mean_confidence=mean_confidence,
            num_boxes=len(boxes),
            boxes=boxes,
        )
