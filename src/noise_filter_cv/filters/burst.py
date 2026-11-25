from __future__ import annotations

import cv2
import numpy as np


def _to_u8_gray(img_f32: np.ndarray) -> np.ndarray:
    u8 = np.clip(np.rint(img_f32 * 255.0), 0, 255).astype(np.uint8)
    if u8.ndim == 3 and u8.shape[2] == 3:
        return cv2.cvtColor(u8, cv2.COLOR_BGR2GRAY)
    if u8.ndim == 3 and u8.shape[2] == 1:
        return u8[:, :, 0]
    return u8


def _align_orb_homography(
    ref_gray: np.ndarray,
    frame_gray: np.ndarray,
    frame_f32: np.ndarray,
    max_features: int,
    good_match_ratio: float,
    min_inliers: int,
) -> np.ndarray | None:
    orb = cv2.ORB_create(nfeatures=max_features)
    kp1, des1 = orb.detectAndCompute(ref_gray, None)
    kp2, des2 = orb.detectAndCompute(frame_gray, None)
    if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(des1, des2), key=lambda m: m.distance)
    keep_count = max(min_inliers, int(len(matches) * good_match_ratio))
    good_matches = matches[:keep_count]
    if len(good_matches) < min_inliers:
        return None

    dst_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    src_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    matrix, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if matrix is None or mask is None or int(np.sum(mask)) < min_inliers:
        return None

    h, w = ref_gray.shape[:2]
    warped = cv2.warpPerspective(
        frame_f32,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return warped.astype(np.float32)


def _align_phase_correlation(
    ref_gray_f32: np.ndarray,
    frame_gray_f32: np.ndarray,
    frame_f32: np.ndarray,
) -> np.ndarray:
    h, w = ref_gray_f32.shape[:2]
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)
    shift, _ = cv2.phaseCorrelate(frame_gray_f32, ref_gray_f32, window=hann)
    dx, dy = float(shift[0]), float(shift[1])
    warp_mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        frame_f32,
        warp_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    ).astype(np.float32)


def _align_template_matching(
    ref_gray_f32: np.ndarray,
    frame_gray_f32: np.ndarray,
    frame_f32: np.ndarray,
) -> np.ndarray:
    h, w = ref_gray_f32.shape[:2]
    margin_y = max(1, h // 8)
    margin_x = max(1, w // 8)
    if h <= 2 * margin_y + 4 or w <= 2 * margin_x + 4:
        return frame_f32.copy()

    template = ref_gray_f32[margin_y : h - margin_y, margin_x : w - margin_x]
    res = cv2.matchTemplate(frame_gray_f32, template, cv2.TM_CCOEFF_NORMED)
    _, _, _, max_loc = cv2.minMaxLoc(res)
    dx = float(margin_x - max_loc[0])
    dy = float(margin_y - max_loc[1])
    warp_mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        frame_f32,
        warp_mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    ).astype(np.float32)


def align_and_merge_burst_with_info(
    frames: list[np.ndarray],
    max_features: int = 1000,
    good_match_ratio: float = 0.15,
    min_inliers: int = 10,
    fallback_method: str = "phase_correlation",
) -> tuple[np.ndarray, str]:
    """Align burst frames (ORB+Homography with fallback) and merge via temporal averaging."""
    if not frames:
        raise ValueError("Burst frames list cannot be empty.")
    if len(frames) == 1:
        return np.asarray(frames[0], dtype=np.float32), "single_frame"

    ref_shape = frames[0].shape
    for idx, frame in enumerate(frames):
        if frame.shape != ref_shape:
            raise ValueError(
                f"All burst frames must share the same shape; frame 0 is {ref_shape}, "
                f"frame {idx} is {frame.shape}."
            )

    ref_idx = len(frames) // 2
    ref_frame = np.asarray(frames[ref_idx], dtype=np.float32)
    ref_u8_gray = _to_u8_gray(ref_frame)
    ref_f32_gray = ref_u8_gray.astype(np.float32) / 255.0

    aligned_frames: list[np.ndarray] = []
    used_orb = 0
    used_fallback = 0

    for idx, frame in enumerate(frames):
        f32 = np.asarray(frame, dtype=np.float32)
        if idx == ref_idx:
            aligned_frames.append(f32)
            continue

        frame_u8_gray = _to_u8_gray(f32)
        warped = _align_orb_homography(
            ref_u8_gray,
            frame_u8_gray,
            f32,
            max_features=max_features,
            good_match_ratio=good_match_ratio,
            min_inliers=min_inliers,
        )
        if warped is not None:
            aligned_frames.append(warped)
            used_orb += 1
            continue

        frame_f32_gray = frame_u8_gray.astype(np.float32) / 255.0
        if fallback_method == "template_matching":
            warped = _align_template_matching(ref_f32_gray, frame_f32_gray, f32)
        else:
            warped = _align_phase_correlation(ref_f32_gray, frame_f32_gray, f32)
        aligned_frames.append(warped)
        used_fallback += 1

    merged = np.mean(np.stack(aligned_frames, axis=0), axis=0)
    method_label = (
        "burst_orb_homography"
        if used_fallback == 0
        else f"burst_{fallback_method}"
        if used_orb == 0
        else f"burst_hybrid_{fallback_method}"
    )
    return np.clip(merged, 0.0, 1.0).astype(np.float32), method_label


def align_and_merge_burst(
    frames: list[np.ndarray],
    max_features: int = 1000,
    good_match_ratio: float = 0.15,
    min_inliers: int = 10,
    fallback_method: str = "phase_correlation",
) -> np.ndarray:
    """Align burst frames and return merged float32 [0, 1] image."""
    merged, _ = align_and_merge_burst_with_info(
        frames,
        max_features=max_features,
        good_match_ratio=good_match_ratio,
        min_inliers=min_inliers,
        fallback_method=fallback_method,
    )
    return merged
