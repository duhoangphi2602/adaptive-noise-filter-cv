from __future__ import annotations

import math
from typing import Any, overload

import cv2
import numpy as np

_VALID_DESKEW_METHODS = {"auto", "hough", "projection", "min_area_rect"}


def _normalize_to_01(image: np.ndarray) -> tuple[np.ndarray, np.dtype[Any], bool]:
    """Validate 2D/3D image and normalize to internal ``float32 [0, 1]``."""
    arr = np.asarray(image)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] not in (1, 3):
        raise ValueError(f"Expected 1 or 3 channels, got shape {arr.shape}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"Image dimensions must be non-zero, got shape {arr.shape}")

    orig_dtype = arr.dtype
    has_singleton = arr.ndim == 3 and arr.shape[2] == 1
    work = arr[:, :, 0] if has_singleton else arr

    if orig_dtype == np.uint8:
        work_01 = work.astype(np.float32) / 255.0
    elif np.issubdtype(orig_dtype, np.floating):
        work_01 = work.astype(np.float32)
        if work_01.size > 0 and float(np.max(work_01)) > 1.0 + 1e-5:
            work_01 = work_01 / 255.0
    else:
        work_01 = work.astype(np.float32) / 255.0

    return np.clip(work_01, 0.0, 1.0).astype(np.float32), orig_dtype, has_singleton


def _restore_from_01(
    image_01: np.ndarray,
    orig_dtype: np.dtype[Any],
    has_singleton: bool,
) -> np.ndarray:
    """Restore internal ``float32 [0, 1]`` array to original dtype and channel layout."""
    clipped = np.clip(image_01, 0.0, 1.0)
    if has_singleton and clipped.ndim == 2:
        clipped = clipped[:, :, np.newaxis]

    if orig_dtype == np.uint8:
        return np.clip(np.rint(clipped * 255.0), 0, 255).astype(np.uint8)
    if orig_dtype == np.float32:
        return clipped.astype(np.float32)
    return clipped.astype(orig_dtype)


def _to_gray_u8(work_01: np.ndarray) -> np.ndarray:
    """Convert internal ``float32 [0, 1]`` 2D or 3D BGR image to 2D ``uint8`` grayscale."""
    if work_01.ndim == 2:
        gray_01 = work_01
    else:
        gray_01 = cv2.cvtColor(work_01, cv2.COLOR_BGR2GRAY)
    return np.clip(np.rint(gray_01 * 255.0), 0, 255).astype(np.uint8)


def _binarize_text_mask(gray_u8: np.ndarray) -> np.ndarray:
    """Produce a foreground text mask (255 = ink, 0 = paper) with S&P median guard.

    Technical note (Course-Docs-First):
        Follows classical Otsu global thresholding preceded by a 3x3 median filter so
        isolated Salt & Pepper impulses do not bias foreground binarization. Automatic
        polarity inversion handles both dark-on-light and light-on-dark documents.
    """
    h, w = gray_u8.shape[:2]
    blurred = cv2.medianBlur(gray_u8, 3) if min(h, w) >= 3 else gray_u8
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if float(np.mean(binary > 0)) > 0.55:
        binary = cv2.bitwise_not(binary)
    return binary


def _hough_skew(binary: np.ndarray, max_angle_deg: float) -> tuple[float, int]:
    """Estimate signed skew angle using morphological line grouping + probabilistic Hough."""
    _h, w = binary.shape[:2]
    kernel_w = max(9, w // 40)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    dilated = cv2.dilate(binary, kernel)
    edges = cv2.Canny(dilated, 50, 150)

    min_len = max(20, w // 12)
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=40,
        minLineLength=min_len,
        maxLineGap=10,
    )
    if lines is None:
        return 0.0, 0

    angles: list[float] = []
    weights: list[float] = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        if dx < 0.0:
            dx = -dx
            dy = -dy
        if dx == 0.0 and dy == 0.0:
            continue
        seg_angle = math.degrees(math.atan2(dy, dx))
        if abs(seg_angle) <= max_angle_deg:
            angles.append(seg_angle)
            weights.append(math.hypot(dx, dy))

    if not angles:
        return 0.0, 0

    ang_arr = np.asarray(angles, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    order = np.argsort(ang_arr)
    sorted_ang = ang_arr[order]
    sorted_w = w_arr[order]
    cdf = np.cumsum(sorted_w) / max(1e-12, float(np.sum(sorted_w)))
    idx = int(np.searchsorted(cdf, 0.5))
    idx = min(max(0, idx), len(sorted_ang) - 1)
    return float(sorted_ang[idx]), len(angles)


def _min_area_rect_skew(binary: np.ndarray, max_angle_deg: float) -> float:
    """Estimate signed skew angle via ``cv2.minAreaRect`` with OpenCV 4.8+/5.x normalization."""
    _h, w = binary.shape[:2]
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(5, w // 60), 3))
    grouped = cv2.dilate(binary, kernel)
    ys, xs = np.nonzero(grouped)
    if xs.size < 10:
        ys, xs = np.nonzero(binary)
    if xs.size < 10:
        return 0.0

    pts = np.column_stack((xs, ys)).astype(np.float32)
    _, (rect_w, rect_h), raw_angle = cv2.minAreaRect(pts)
    if rect_w <= 0.0 or rect_h <= 0.0:
        return 0.0

    angle = float(raw_angle + 90.0) if rect_w < rect_h else float(raw_angle)
    if angle > 45.0:
        angle -= 90.0
    elif angle < -45.0:
        angle += 90.0

    if abs(angle) > max_angle_deg + 0.5:
        return 0.0
    return float(max(-max_angle_deg, min(max_angle_deg, angle)))


def _projection_skew(binary: np.ndarray, max_angle_deg: float) -> float:
    """Estimate signed skew angle by maximizing horizontal projection profile variance."""
    h, w = binary.shape[:2]
    max_side = max(h, w)
    if max_side > 400:
        scale = 400.0 / float(max_side)
        sw = max(16, round(w * scale))
        sh = max(16, round(h * scale))
        small = cv2.resize(binary, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = binary
        sh, sw = small.shape[:2]

    center = (sw / 2.0, sh / 2.0)

    def _score(cand_deg: float) -> float:
        rot_mat = cv2.getRotationMatrix2D(center, float(cand_deg), 1.0)
        rotated = cv2.warpAffine(
            small,
            rot_mat,
            (sw, sh),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        row_sums = np.sum(rotated > 0, axis=1, dtype=np.float32)
        return float(np.var(row_sums))

    coarse_grid = np.arange(-max_angle_deg, max_angle_deg + 1e-6, 0.5)
    best_coarse = 0.0
    best_score = -1.0
    for cand in coarse_grid:
        cand_f = float(cand)
        sc = _score(cand_f)
        if sc > best_score + 1e-9 or (abs(sc - best_score) <= 1e-9 and abs(cand_f) < abs(best_coarse)):
            best_score = sc
            best_coarse = cand_f

    fine_lo = max(-max_angle_deg, best_coarse - 0.6)
    fine_hi = min(max_angle_deg, best_coarse + 0.6)
    fine_grid = np.arange(fine_lo, fine_hi + 1e-6, 0.1)
    best_angle = best_coarse
    best_fine_score = best_score
    for cand in fine_grid:
        cand_f = float(cand)
        sc = _score(cand_f)
        if sc > best_fine_score + 1e-9 or (
            abs(sc - best_fine_score) <= 1e-9 and abs(cand_f) < abs(best_angle)
        ):
            best_fine_score = sc
            best_angle = cand_f

    return float(best_angle)


def estimate_skew_angle(
    image: np.ndarray,
    *,
    max_angle_deg: float = 15.0,
    method: str = "auto",
) -> float:
    """Estimate signed document skew angle in degrees ``[-max_angle_deg, +max_angle_deg]``.

    Signed convention (image coordinates with ``+x`` right, ``+y`` down):
        Positive ``+theta`` denotes clockwise-downward text-line tilt (matching synthetic
        skew produced by ``cv2.getRotationMatrix2D(center, -theta, 1.0)``). Applying
        ``cv2.getRotationMatrix2D(center, +theta, 1.0)`` counter-rotates the page back
        to horizontal alignment.

    Technical note (Course-Docs-First):
        Supports three classical DIP estimators: probabilistic Hough line grouping
        (``"hough"``), horizontal projection profile variance maximization
        (``"projection"``), and minimum-area bounding box orientation
        (``"min_area_rect"``). ``"auto"`` uses Hough when >= 3 qualifying line segments
        are found and falls back to projection profile otherwise.
    """
    if method not in _VALID_DESKEW_METHODS:
        raise ValueError(
            f"Unsupported deskew method {method!r}; expected one of {sorted(_VALID_DESKEW_METHODS)}"
        )
    if float(max_angle_deg) <= 0.0:
        raise ValueError(f"max_angle_deg must be > 0, got {max_angle_deg}")

    work_01, _, _ = _normalize_to_01(image)
    h, w = work_01.shape[:2]
    if min(h, w) < 16 or float(np.ptp(work_01)) < 1e-6:
        return 0.0

    gray_u8 = _to_gray_u8(work_01)
    if float(np.ptp(gray_u8)) < 1.0:
        return 0.0

    binary = _binarize_text_mask(gray_u8)
    if int(np.count_nonzero(binary)) < 10:
        return 0.0

    max_ang = float(max_angle_deg)
    if method == "hough":
        angle, _ = _hough_skew(binary, max_ang)
        return float(angle)
    if method == "projection":
        return float(_projection_skew(binary, max_ang))
    if method == "min_area_rect":
        return float(_min_area_rect_skew(binary, max_ang))

    hough_angle, n_lines = _hough_skew(binary, max_ang)
    if n_lines >= 3:
        return float(hough_angle)
    return float(_projection_skew(binary, max_ang))


@overload
def deskew_document(
    image: np.ndarray,
    *,
    max_angle_deg: float = 15.0,
    min_angle_deg: float = 0.3,
    method: str = "auto",
    return_angle: bool = False,
) -> np.ndarray: ...


@overload
def deskew_document(
    image: np.ndarray,
    *,
    max_angle_deg: float = 15.0,
    min_angle_deg: float = 0.3,
    method: str = "auto",
    return_angle: bool = True,
) -> tuple[np.ndarray, float]: ...


def deskew_document(
    image: np.ndarray,
    *,
    max_angle_deg: float = 15.0,
    min_angle_deg: float = 0.3,
    method: str = "auto",
    return_angle: bool = False,
) -> np.ndarray | tuple[np.ndarray, float]:
    """Deskew a rotated document using classical angle estimation and bicubic rotation.

    Technical note:
        Processes internally in ``float32 [0, 1]`` and fills exposed corner wedges with
        the median of the 1px outer image perimeter (``cv2.BORDER_CONSTANT``) to avoid
        dark corner wedges and border-replicated edge smear. Preserves input ``dtype``
        (``uint8`` or ``float32``) and 2D / ``(H, W, 1)`` / 3D shape invariants.
    """
    arr = np.asarray(image)
    work_01, orig_dtype, has_singleton = _normalize_to_01(arr)

    angle = estimate_skew_angle(image, max_angle_deg=max_angle_deg, method=method)
    if abs(angle) < float(min_angle_deg) or abs(angle) > float(max_angle_deg):
        unchanged = arr.copy()
        return (unchanged, 0.0) if return_angle else unchanged

    h, w = work_01.shape[:2]
    perimeter = np.concatenate(
        [work_01[0, :], work_01[-1, :], work_01[:, 0], work_01[:, -1]],
        axis=0,
    )
    if work_01.ndim == 2:
        border_val: float | tuple[float, float, float] = float(np.median(perimeter))
    else:
        med_bgr = np.median(perimeter, axis=0)
        border_val = (float(med_bgr[0]), float(med_bgr[1]), float(med_bgr[2]))

    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, float(angle), 1.0)
    rotated_01 = cv2.warpAffine(
        work_01,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )
    restored = _restore_from_01(rotated_01, orig_dtype, has_singleton)
    return (restored, float(angle)) if return_angle else restored


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 corner coordinates consistently as ``[TL, TR, BR, BL]``."""
    pts_f = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts_f.sum(axis=1)
    d = np.diff(pts_f, axis=1).reshape(4)
    tl = pts_f[int(np.argmin(s))]
    br = pts_f[int(np.argmax(s))]
    tr = pts_f[int(np.argmin(d))]
    bl = pts_f[int(np.argmax(d))]
    return np.array([tl, tr, br, bl], dtype=np.float32)


def detect_document_quad(
    image: np.ndarray,
    *,
    min_area_ratio: float = 0.20,
    canny_low: int = 50,
    canny_high: int = 150,
) -> np.ndarray | None:
    """Detect a clear 4-corner document quadrilateral ``[TL, TR, BR, BL]``, or ``None``.

    Technical note (Course-Docs-First):
        Applies a 5x5 median filter (Salt & Pepper guard) and Gaussian smoothing before
        Canny edge detection, morphological closing, and ``cv2.approxPolyDP`` polygon
        approximation. Rejects near-full-frame borders and rejects inner tables/boxes on
        flat unframed pages when >= 85% of exterior pixels are uniform bright paper
        (``>= 235`` with ``std < 12.0``).
    """
    work_01, _, _ = _normalize_to_01(image)
    h, w = work_01.shape[:2]
    if min(h, w) < 32 or float(np.ptp(work_01)) < 1e-6:
        return None

    gray_u8 = _to_gray_u8(work_01)
    if float(np.ptp(gray_u8)) < 1.0:
        return None

    med = cv2.medianBlur(gray_u8, 5)
    blur = cv2.GaussianBlur(med, (5, 5), 0)
    edges = cv2.Canny(blur, int(canny_low), int(canny_high))
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, se)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    img_area = float(h * w)
    top_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    frame_corners = np.array(
        [[0.0, 0.0], [float(w - 1), 0.0], [float(w - 1), float(h - 1)], [0.0, float(h - 1)]],
        dtype=np.float32,
    )

    for cnt in top_contours:
        area = float(cv2.contourArea(cnt))
        if area < float(min_area_ratio) * img_area:
            continue

        peri = cv2.arcLength(cnt, True)
        if peri <= 0.0:
            continue
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue

        ordered = _order_quad_points(approx)
        edge_lengths = [
            float(np.linalg.norm(ordered[1] - ordered[0])),
            float(np.linalg.norm(ordered[2] - ordered[1])),
            float(np.linalg.norm(ordered[3] - ordered[2])),
            float(np.linalg.norm(ordered[0] - ordered[3])),
        ]
        if min(edge_lengths) < 16.0:
            continue

        # Reject trivial boundary rectangles matching the whole image frame
        if (
            area >= 0.985 * img_area
            and float(np.max(np.linalg.norm(ordered - frame_corners, axis=1))) <= 2.5
        ):
            continue

        # Reject inner tables/boxes sitting on uniform bright white paper margins.
        # Dilate quad_mask slightly so the table's own 2px border pixels don't skew outside std.
        quad_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(quad_mask, [np.rint(ordered).astype(np.int32)], 255)
        outside_guard_mask = cv2.dilate(quad_mask, se)
        outside = med[outside_guard_mask == 0]
        if outside.size >= 100:
            bright_ratio = float(np.mean(outside >= 235))
            outside_std = float(np.std(outside))
            if bright_ratio >= 0.85 and outside_std < 12.0:
                continue

        return ordered

    return None


@overload
def correct_perspective(
    image: np.ndarray,
    *,
    min_area_ratio: float = 0.20,
    return_applied: bool = False,
) -> np.ndarray: ...


@overload
def correct_perspective(
    image: np.ndarray,
    *,
    min_area_ratio: float = 0.20,
    return_applied: bool = True,
) -> tuple[np.ndarray, bool]: ...


def correct_perspective(
    image: np.ndarray,
    *,
    min_area_ratio: float = 0.20,
    return_applied: bool = False,
) -> np.ndarray | tuple[np.ndarray, bool]:
    """Rectify a 4-corner photographed document via homography, with safe fallback.

    Technical note:
        Uses ``cv2.getPerspectiveTransform`` and ``cv2.warpPerspective`` (bicubic)
        on ``float32 [0, 1]`` when a clear 4-corner document contour is detected;
        otherwise returns an unchanged copy of the input image. Preserves ``dtype``
        and 2D / ``(H, W, 1)`` / 3D channel conventions.
    """
    arr = np.asarray(image)
    work_01, orig_dtype, has_singleton = _normalize_to_01(arr)

    quad = detect_document_quad(image, min_area_ratio=min_area_ratio)
    if quad is None:
        unchanged = arr.copy()
        return (unchanged, False) if return_applied else unchanged

    tl, tr, br, bl = quad
    width_top = float(np.linalg.norm(tr - tl))
    width_bottom = float(np.linalg.norm(br - bl))
    dst_w = max(16, round(max(width_top, width_bottom)))

    height_right = float(np.linalg.norm(br - tr))
    height_left = float(np.linalg.norm(bl - tl))
    dst_h = max(16, round(max(height_left, height_right)))

    dst_rect = np.array(
        [
            [0.0, 0.0],
            [float(dst_w - 1), 0.0],
            [float(dst_w - 1), float(dst_h - 1)],
            [0.0, float(dst_h - 1)],
        ],
        dtype=np.float32,
    )
    homography = cv2.getPerspectiveTransform(quad, dst_rect)
    warped_01 = cv2.warpPerspective(
        work_01,
        homography,
        (dst_w, dst_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    restored = _restore_from_01(warped_01, orig_dtype, has_singleton)
    return (restored, True) if return_applied else restored
