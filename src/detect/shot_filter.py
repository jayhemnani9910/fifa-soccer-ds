"""Tell wide (tactical) camera shots from close-ups, replays and crowd shots."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]

# HSV range for pitch grass, the same one camera tracking uses.
GRASS_HSV_LOW = (30, 40, 30)
GRASS_HSV_HIGH = (90, 255, 255)


@dataclass(frozen=True, slots=True)
class ShotCheck:
    """Why a frame was or was not taken as a wide shot."""

    is_wide: bool
    grass_ratio: float
    median_player_height_ratio: float | None
    reason: str


@dataclass(frozen=True, slots=True)
class WideShotFilter:
    """A frame is wide when most of it is grass and the players in it look small."""

    min_grass_ratio: float = 0.5
    max_player_height_ratio: float = 0.12

    def __post_init__(self) -> None:
        for name, value in (
            ("min_grass_ratio", self.min_grass_ratio),
            ("max_player_height_ratio", self.max_player_height_ratio),
        ):
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be a finite value in (0, 1]")

    def check(self, frame: np.ndarray, player_boxes: Iterable[Sequence[float]]) -> ShotCheck:
        grass = grass_ratio(frame)
        heights = [float(box[3]) - float(box[1]) for box in player_boxes if len(box) >= 4]
        heights = [height for height in heights if height > 0]
        median_height = statistics.median(heights) / frame.shape[0] if heights else None

        if grass < self.min_grass_ratio:
            reason = "too little grass"
        elif median_height is None:
            reason = "no players detected"
        elif median_height > self.max_player_height_ratio:
            reason = "players too large"
        else:
            reason = "wide"
        return ShotCheck(
            is_wide=reason == "wide",
            grass_ratio=round(grass, 4),
            median_player_height_ratio=(None if median_height is None else round(median_height, 4)),
            reason=reason,
        )


def grass_ratio(frame: np.ndarray) -> float:
    """Fraction of the frame's pixels that are pitch green."""
    if cv2 is None:
        raise ImportError("OpenCV is required for the wide-shot filter")
    if frame.ndim != 3 or frame.shape[0] == 0 or frame.shape[1] == 0:
        raise ValueError("frame must be a non-empty BGR image")
    # A quarter-size copy gives the same ratio for a sixteenth of the work.
    small = cv2.resize(
        frame,
        (max(1, frame.shape[1] // 4), max(1, frame.shape[0] // 4)),
        interpolation=cv2.INTER_AREA,
    )
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, GRASS_HSV_LOW, GRASS_HSV_HIGH)
    return float(np.count_nonzero(mask)) / mask.size


__all__ = ["ShotCheck", "WideShotFilter", "grass_ratio"]
