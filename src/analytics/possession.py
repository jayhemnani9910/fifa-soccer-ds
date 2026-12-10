"""Ball possession from player boxes, team assignments and the tracked ball.

The player nearest the ball, within a radius, is on the ball. A team gains possession after
its players have been on the ball for ``hold_frames`` frames without the other side (or a
referee) touching it in between, so a ball rolling past an opponent does not flip it. Frames
with nobody near the ball (a pass in flight, a dribble a step ahead) neither add to nor break
that count, and the team that had it keeps it. A frame where the ball was not detected, or
before any team has held it, has no possession: it is counted as unknown, never guessed.

Why not consecutive frames: on real 30 fps broadcast footage the ball is within the radius of
the player who has it in only about a third of the frames, so a run of 40 in a row (the
figure this follows) never happened in 10 seconds of a team keeping the ball.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

TEAMS = (0, 1)
# The reel this follows used 45 px on 720p broadcast frames.
DEFAULT_RADIUS = 45 / 720
# About a third of a second of on-ball frames at 30 fps.
DEFAULT_HOLD_FRAMES = 10


@dataclass(frozen=True, slots=True)
class PossessionConfig:
    """``radius`` is a fraction of the frame height; ``hold_frames`` is in frames."""

    radius: float = DEFAULT_RADIUS
    hold_frames: int = DEFAULT_HOLD_FRAMES

    def __post_init__(self) -> None:
        if not math.isfinite(self.radius) or not 0 < self.radius <= 1:
            raise ValueError("radius must be a finite fraction of the frame height in (0, 1]")
        if self.hold_frames < 1:
            raise ValueError("hold_frames must be at least 1")


@dataclass(frozen=True, slots=True)
class PlayerBox:
    track_id: int
    team_id: int  # 0 or 1; anything else (referee, unknown) can block but never own the ball
    bbox: Sequence[float]


@dataclass(frozen=True, slots=True)
class PossessionFrame:
    frame_id: int
    ball_seen: bool
    team_id: int | None
    player_id: int | None  # The player on the ball this frame, when one is within the radius


class PossessionTracker:
    def __init__(self, config: PossessionConfig | None = None) -> None:
        self.config = config or PossessionConfig()
        self.frames: list[PossessionFrame] = []
        self.changes = 0
        self._owner: int | None = None
        self._streak_team: int | None = None
        self._streak = 0

    @property
    def owner(self) -> int | None:
        return self._owner

    def reset(self) -> None:
        """Forget who had the ball, for example after a camera cut."""
        self._owner = None
        self._streak_team = None
        self._streak = 0

    def update(
        self,
        frame_id: int,
        ball_bbox: Sequence[float] | None,
        players: Iterable[PlayerBox],
        frame_height: int,
    ) -> PossessionFrame:
        if frame_height <= 0:
            raise ValueError("frame_height must be positive")
        if ball_bbox is None:
            # No ball, no evidence: this frame is unknown, but nobody else touched it either.
            return self._record(PossessionFrame(frame_id, False, None, None))

        ball = ((ball_bbox[0] + ball_bbox[2]) / 2, (ball_bbox[1] + ball_bbox[3]) / 2)
        radius = self.config.radius * frame_height
        nearest: PlayerBox | None = None
        nearest_distance = math.inf
        for player in players:
            distance = _distance_to_box(ball, player.bbox)
            if distance < nearest_distance:
                nearest, nearest_distance = player, distance

        on_ball = nearest if nearest is not None and nearest_distance <= radius else None
        if on_ball is not None:
            team = on_ball.team_id if on_ball.team_id in TEAMS else None
            if team is not None and team == self._streak_team:
                self._streak += 1
            else:
                self._streak_team = team
                self._streak = 1 if team is not None else 0
            if team is not None and self._streak >= self.config.hold_frames:
                if self._owner is not None and self._owner != team:
                    self.changes += 1
                self._owner = team

        player_id = (
            on_ball.track_id
            if on_ball is not None and self._owner is not None and on_ball.team_id == self._owner
            else None
        )
        return self._record(PossessionFrame(frame_id, True, self._owner, player_id))

    def summary(self) -> dict[str, Any]:
        counts = Counter(frame.team_id for frame in self.frames)
        decided = counts[0] + counts[1]
        return {
            "frames": len(self.frames),
            "frames_with_ball": sum(frame.ball_seen for frame in self.frames),
            "frames_by_team": {str(team): counts[team] for team in TEAMS},
            "frames_unknown": counts[None],
            # Shares of the frames where possession is known; unknown frames are not split.
            "share_pct": (
                {str(team): round(100 * counts[team] / decided, 2) for team in TEAMS}
                if decided
                else None
            ),
            "changes": self.changes,
            "radius_fraction_of_height": self.config.radius,
            "hold_frames": self.config.hold_frames,
        }

    def _record(self, frame: PossessionFrame) -> PossessionFrame:
        self.frames.append(frame)
        return frame


def _distance_to_box(point: tuple[float, float], bbox: Sequence[float]) -> float:
    """Distance from a point to a box; zero inside it."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    dx = max(x1 - point[0], 0.0, point[0] - x2)
    dy = max(y1 - point[1], 0.0, point[1] - y2)
    return math.hypot(dx, dy)


__all__ = [
    "DEFAULT_HOLD_FRAMES",
    "DEFAULT_RADIUS",
    "PlayerBox",
    "PossessionConfig",
    "PossessionFrame",
    "PossessionTracker",
]
