"""Follow a pitch calibration through a panning or zooming camera.

Frame 0 needs a calibration you trust. Each later frame is matched to a keyframe on pitch
texture (ORB features and RANSAC, with players masked out), which follows pans and zooms.
Errors still build up slowly, most on the side of the pitch nearest the camera, where the
grass has few features. A camera cut, or any frame that does not match, ends tracking: that
frame and every later one are reported as lost, never guessed.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CameraTrackingConfig:
    """Tuning for camera tracking. Pixel values are in the downscaled working image."""

    max_width: int = 960
    orb_features: int = 3000
    min_inliers: int = 40
    min_inlier_ratio: float = 0.5
    # Fewer keyframe matches than this means little overlap is left: move the keyframe on.
    rekey_below_inliers: int = 150
    ransac_threshold_px: float = 3.0
    player_margin_px: int = 6


@dataclass(frozen=True, slots=True)
class FrameCalibration:
    """Calibration of one frame. ``image_to_pitch`` maps full-size pixels to metres."""

    frame_index: int
    status: Literal["calibrated", "lost"]
    image_to_pitch: np.ndarray | None
    motion_inliers: int
    reason: str = ""


def _is_usable(matrix: np.ndarray | None) -> bool:
    if matrix is None or matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        return False
    return abs(float(np.linalg.det(matrix))) > 1e-12


def _box_mask(shape: tuple[int, int], boxes: Sequence[Sequence[float]], scale: float, margin: int):
    mask = np.full(shape, 255, dtype=np.uint8)
    height, width = shape
    for x1, y1, x2, y2 in boxes:
        left = max(0, int(x1 * scale) - margin)
        top = max(0, int(y1 * scale) - margin)
        right = min(width, int(np.ceil(x2 * scale)) + margin)
        bottom = min(height, int(np.ceil(y2 * scale)) + margin)
        mask[top:bottom, left:right] = 0
    return mask


def _pitch_mask(image: np.ndarray) -> np.ndarray:
    """Grass plus the lines painted on it."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    grass = cv2.inRange(hsv, (30, 40, 30), (90, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    return cv2.morphologyEx(grass, cv2.MORPH_CLOSE, kernel)


def _features(orb, gray: np.ndarray, mask: np.ndarray):
    keypoints, descriptors = orb.detectAndCompute(gray, mask)
    return keypoints, descriptors


def _estimate_motion(previous, current, config: CameraTrackingConfig):
    """Homography taking current working-image pixels to previous ones, or a reason."""
    prev_kp, prev_desc = previous
    cur_kp, cur_desc = current
    if prev_desc is None or cur_desc is None or len(prev_kp) < 8 or len(cur_kp) < 8:
        return None, 0, "too little pitch texture"
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(cur_desc, prev_desc, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < config.min_inliers:
        return None, len(good), "camera cut or too few matching features"
    source = np.array([cur_kp[m.queryIdx].pt for m in good], dtype=np.float32)
    target = np.array([prev_kp[m.trainIdx].pt for m in good], dtype=np.float32)
    matrix, inliers = cv2.findHomography(source, target, cv2.RANSAC, config.ransac_threshold_px)
    if matrix is None:
        return None, 0, "camera motion could not be fitted"
    count = int(inliers.sum())
    if count < config.min_inliers or count / len(good) < config.min_inlier_ratio:
        return None, count, "camera cut or too few matching features"
    return matrix, count, ""


def track_camera(
    frame_paths: Sequence[Path],
    first_image_to_pitch: np.ndarray,
    boxes_by_frame: Mapping[int, Sequence[Sequence[float]]] | None = None,
    config: CameraTrackingConfig | None = None,
) -> list[FrameCalibration]:
    """Calibrate every frame from a trusted calibration of the first one.

    Pass the detected player boxes: players move against the pitch, and without the boxes
    their features pull the camera motion off.
    """
    config = config or CameraTrackingConfig()
    boxes_by_frame = boxes_by_frame or {}
    if not _is_usable(first_image_to_pitch):
        raise ValueError("First-frame calibration must be a finite, invertible 3x3 matrix")
    orb = cv2.ORB.create(nfeatures=config.orb_features)

    results: list[FrameCalibration] = []
    # Each frame is matched to a keyframe, so errors do not add up frame after frame.
    # The keyframe moves on only when the camera has moved too far to match it.
    keyframe: tuple[object, np.ndarray] | None = None
    previous: tuple[object, np.ndarray] | None = None
    full_shape: tuple[int, int] | None = None
    scale_to_work: np.ndarray | None = None
    lost_reason = ""

    for index, path in enumerate(frame_paths):
        if lost_reason:
            results.append(FrameCalibration(index, "lost", None, 0, lost_reason))
            continue
        image = cv2.imread(Path(path).as_posix())
        if image is None:
            lost_reason = f"frame {index} could not be read"
            results.append(FrameCalibration(index, "lost", None, 0, lost_reason))
            continue
        if full_shape is None:
            full_shape = image.shape[:2]
            scale = min(1.0, config.max_width / full_shape[1])
            scale_to_work = np.diag([scale, scale, 1.0])
        elif image.shape[:2] != full_shape:
            lost_reason = f"frame {index} has a different size"
            results.append(FrameCalibration(index, "lost", None, 0, lost_reason))
            continue
        if scale_to_work is None:  # pragma: no cover - set with full_shape above
            raise RuntimeError("working scale was not initialised")
        scale = float(scale_to_work[0, 0])
        work = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        work_shape = work.shape[:2]
        players = _box_mask(
            work_shape, boxes_by_frame.get(index, ()), scale, config.player_margin_px
        )
        valid = cv2.bitwise_and(_pitch_mask(work), players)
        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        current = _features(orb, gray, valid)

        motion_inliers = 0
        if keyframe is None or previous is None:
            work_matrix = first_image_to_pitch @ np.linalg.inv(scale_to_work)
            keyframe = (current, work_matrix)
        else:
            new_keyframe = False
            motion, motion_inliers, reason = _estimate_motion(keyframe[0], current, config)
            base = keyframe[1]
            if motion_inliers < config.rekey_below_inliers and previous is not keyframe:
                step, step_inliers, step_reason = _estimate_motion(previous[0], current, config)
                if step is not None and (motion is None or step_inliers > motion_inliers):
                    motion, motion_inliers, base = step, step_inliers, previous[1]
                    new_keyframe = True
                elif motion is None:
                    reason = step_reason
            if motion is None:
                lost_reason = f"frame {index}: {reason}"
                LOGGER.info("Camera tracking stopped at %s", lost_reason)
                results.append(FrameCalibration(index, "lost", None, motion_inliers, lost_reason))
                continue
            work_matrix = base @ motion
            if new_keyframe:
                keyframe = (current, work_matrix)

        full_matrix = work_matrix @ scale_to_work
        if not _is_usable(full_matrix):
            lost_reason = f"frame {index}: calibration became degenerate"
            results.append(FrameCalibration(index, "lost", None, motion_inliers, lost_reason))
            continue
        results.append(FrameCalibration(index, "calibrated", full_matrix, motion_inliers))
        previous = keyframe if keyframe[0] is current else (current, work_matrix)
    return results
