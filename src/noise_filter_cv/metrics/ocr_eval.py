from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

_WHITESPACE_RE = re.compile(r"\s+")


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

    def __init__(self) -> None:
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ImportError as exc:
            raise ImportError(
                "Optional dependency 'rapidocr-onnxruntime' is not installed. "
                "Run: uv sync --extra ocr"
            ) from exc
        self._engine = RapidOCR()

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
