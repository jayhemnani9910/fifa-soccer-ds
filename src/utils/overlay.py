"""Overlay and annotation helpers for live pipelines."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore[assignment]


def draw_boxes(
    frame: np.ndarray,
    boxes: Iterable[Sequence[float]],
    colors: Iterable[tuple[int, int, int]] | None = None,
    labels: Iterable[str] | None = None,
    thickness: int = 2,
) -> np.ndarray:
    if cv2 is None:
        raise ImportError("OpenCV is required for overlay drawing.")

    output = frame.copy()
    colors = list(colors) if colors is not None else []
    labels = list(labels) if labels is not None else []

    for idx, box in enumerate(boxes):
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = map(int, box[:4])
        color = colors[idx % len(colors)] if colors else (0, 255, 0)
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
        if labels and idx < len(labels):
            cv2.putText(
                output,
                labels[idx],
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
    return output


def draw_track_ids(
    frame: np.ndarray, boxes: Iterable[Sequence[float]], track_ids: Iterable[int]
) -> np.ndarray:
    if cv2 is None:
        raise ImportError("OpenCV is required for overlay drawing.")

    output = frame.copy()
    for box, track_id in zip(boxes, track_ids, strict=False):
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = map(int, box[:4])
        label = f"ID {track_id}"
        (_, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y = y1 - 5 - text_height - baseline - 4
        if y - text_height < 0:
            y = y1 + text_height + baseline + 4
        cv2.putText(
            output,
            label,
            (x1, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return output


def draw_ball(
    frame: np.ndarray,
    trail: Sequence[tuple[float, float]],
    ball_bbox: Sequence[float] | None,
    color: tuple[int, int, int] = (0, 215, 255),
) -> np.ndarray:
    """Draw the ball's recent path, fading with age, and a ring on the current ball."""
    if cv2 is None:
        raise ImportError("OpenCV is required for overlay drawing.")

    output = frame.copy()
    points = [(int(x), int(y)) for x, y in trail]
    for idx in range(1, len(points)):
        weight = idx / len(points)
        faded = tuple(int(c * weight) for c in color)
        cv2.line(output, points[idx - 1], points[idx], faded, 2, cv2.LINE_AA)
    if ball_bbox is not None and len(ball_bbox) >= 4:
        x1, y1, x2, y2 = (float(v) for v in ball_bbox[:4])
        radius = max(6, int(max(x2 - x1, y2 - y1)))
        cv2.circle(output, (int((x1 + x2) / 2), int((y1 + y2) / 2)), radius, color, 2, cv2.LINE_AA)
    return output


def draw_possession_board(
    frame: np.ndarray,
    shares: dict[int, float] | None,
    current_team: int | None,
    team_colors: dict[int, tuple[int, int, int]],
) -> np.ndarray:
    """Draw a possession panel: each team's share so far and who has the ball now.

    ``shares`` is None until possession has been known for at least one frame; the board
    then says so instead of showing 50/50.
    """
    if cv2 is None:
        raise ImportError("OpenCV is required for overlay drawing.")

    output = frame.copy()
    x, y, width, height = 12, output.shape[0] - 92, 260, 80
    panel = output[y : y + height, x : x + width]
    output[y : y + height, x : x + width] = (panel * 0.35).astype(output.dtype)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(output, "POSSESSION", (x + 10, y + 22), font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if shares is None:
        cv2.putText(output, "not known yet", (x + 10, y + 52), font, 0.5, (200, 200, 200), 1)
        return output

    bar_x, bar_y, bar_w, bar_h = x + 10, y + 34, width - 20, 16
    split = bar_x + int(bar_w * shares.get(0, 0.0) / 100)
    cv2.rectangle(
        output, (bar_x, bar_y), (split, bar_y + bar_h), team_colors.get(0, (255, 0, 0)), -1
    )
    cv2.rectangle(
        output, (split, bar_y), (bar_x + bar_w, bar_y + bar_h), team_colors.get(1, (0, 0, 255)), -1
    )
    for team, text_x in ((0, bar_x), (1, bar_x + bar_w - 82)):
        label = f"T{team} {shares.get(team, 0.0):.0f}%"
        if team == current_team:
            label = f"> {label}" if team == 0 else f"{label} <"
        cv2.putText(output, label, (text_x, y + 70), font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return output
