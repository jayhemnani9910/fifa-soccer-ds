"""Single-object tracker for the match ball.

There is one ball, so a multi-object tracker is the wrong tool: it would give every false
positive (a head, a sock, a penalty spot) its own track. This keeps one ball position and,
each frame, takes the candidate closest to where the ball was, as long as it is within the
distance the ball could have travelled. Frames where no candidate fits have no ball. Nothing
is interpolated: a frame without a detected ball reports none.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

BALL_CLASS_NAMES = frozenset({"sports ball", "ball"})


@dataclass(frozen=True, slots=True)
class BallObservation:
    frame_id: int
    bbox: list[float] | None
    score: float | None

    @property
    def centre(self) -> tuple[float, float] | None:
        if self.bbox is None:
            return None
        return (self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2


class BallTracker:
    """Keep the most plausible ball per frame.

    Distances are fractions of the frame height, so the same settings work at any
    resolution. ``max_step`` is how far the ball may move per frame elapsed; after
    ``max_missing`` frames without a fit the old position is forgotten and the most
    confident candidate starts a new track.
    """

    def __init__(
        self,
        min_score: float = 0.2,
        max_step: float = 0.06,
        max_missing: int = 10,
        trail_length: int = 30,
    ) -> None:
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be within [0, 1]")
        if not math.isfinite(max_step) or max_step <= 0:
            raise ValueError("max_step must be a positive finite value")
        if max_missing < 0 or trail_length < 1:
            raise ValueError("max_missing must be non-negative and trail_length positive")
        self.min_score = min_score
        self.max_step = max_step
        self.max_missing = max_missing
        self._last: BallObservation | None = None
        self.trail: deque[tuple[float, float]] = deque(maxlen=trail_length)

    def reset(self) -> None:
        """Forget the ball, for example after a camera cut."""
        self._last = None
        self.trail.clear()

    def update(
        self, frame_id: int, candidates: Iterable[dict[str, Any]], frame_height: int
    ) -> BallObservation:
        if frame_height <= 0:
            raise ValueError("frame_height must be positive")
        boxes = [
            (list(map(float, c["bbox"][:4])), _score(c))
            for c in candidates
            if len(c.get("bbox", [])) >= 4 and _score(c) >= self.min_score
        ]

        last = self._last
        if last is not None and frame_id - last.frame_id > self.max_missing:
            self.reset()
            last = None

        chosen: tuple[list[float], float] | None = None
        if last is not None and last.centre is not None:
            reach = self.max_step * frame_height * max(1, frame_id - last.frame_id)
            in_reach = [
                (math.dist(_centre(box), last.centre), box, score)
                for box, score in boxes
                if math.dist(_centre(box), last.centre) <= reach
            ]
            if in_reach:
                _, box, score = min(in_reach, key=lambda item: item[0])
                chosen = (box, score)
        elif boxes:
            chosen = max(boxes, key=lambda item: item[1])

        if chosen is None:
            return BallObservation(frame_id=frame_id, bbox=None, score=None)
        observation = BallObservation(frame_id=frame_id, bbox=chosen[0], score=chosen[1])
        self._last = observation
        self.trail.append(_centre(chosen[0]))
        return observation


def ball_candidates(
    detections: Iterable[dict[str, Any]], class_names: frozenset[str] = BALL_CLASS_NAMES
) -> list[dict[str, Any]]:
    """The ball detections out of a mixed detection list."""
    return [d for d in detections if d.get("class_name") in class_names]


def ball_class_names(model: Any) -> frozenset[str]:
    """Class names that mean "ball" for a model.

    A one-class model is a dedicated ball detector whatever its class is called (Ultralytics
    names it "item" when trained with single_cls); a multi-class model must have a ball class.
    """
    names = {str(name) for name in dict(getattr(model, "names", {}) or {}).values()}
    if len(names) == 1:
        return frozenset(names)
    if not names & BALL_CLASS_NAMES:
        raise ValueError(f"Ball model has no ball class: {sorted(names)}")
    return BALL_CLASS_NAMES


def _score(detection: dict[str, Any]) -> float:
    # Raw detector output says "confidence"; filtered detections say "score".
    value = detection.get("confidence", detection.get("score"))
    return float(value) if value is not None else 0.0


def _centre(box: list[float]) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


__all__ = [
    "BALL_CLASS_NAMES",
    "BallObservation",
    "BallTracker",
    "ball_candidates",
    "ball_class_names",
]
