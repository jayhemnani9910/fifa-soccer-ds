"""Possession on a live stream, one frame at a time.

The batch pipeline sees the whole clip before it clusters jersey colours. A stream cannot, so
this collects colours over the first ``warmup_frames`` frames, fits the two-team classifier
once, and classifies each track from a few samples of its own. Until then no track has a team
and possession is unknown: the board says so rather than showing a split.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from src.analytics.possession import (
    PlayerBox,
    PossessionConfig,
    PossessionFrame,
    PossessionTracker,
)
from src.analytics.team_classifier import JerseyColorClassifier
from src.detect.shot_filter import WideShotFilter
from src.track.ball import BallObservation, BallTracker
from src.utils.overlay import draw_ball, draw_boxes, draw_possession_board, draw_track_ids


class LivePossession:
    def __init__(
        self,
        config: PossessionConfig | None = None,
        warmup_frames: int = 50,
        samples_per_track: int = 5,
        shot_filter: WideShotFilter | None = None,
    ) -> None:
        if warmup_frames < 1 or samples_per_track < 1:
            raise ValueError("warmup_frames and samples_per_track must be positive")
        self.warmup_frames = warmup_frames
        self.samples_per_track = samples_per_track
        self.shot_filter = shot_filter
        self.ball = BallTracker()
        self.possession = PossessionTracker(config)
        self._classifier = JerseyColorClassifier()
        self._fitted = False
        self._colors: dict[int, list[np.ndarray]] = {}
        self._teams: dict[int, int] = {}
        self._team_colors: dict[int, tuple[int, int, int]] = {}
        self._frames_seen = 0
        self._frames_not_wide = 0
        self._counts: Counter[int | None] = Counter()
        self._last: PossessionFrame | None = None
        self._last_ball: BallObservation | None = None
        self._last_players: list[PlayerBox] = []

    @property
    def teams_ready(self) -> bool:
        return self._fitted

    def update(
        self,
        frame_id: int,
        frame: np.ndarray,
        tracks: Iterable[Any],
        ball_candidates: Iterable[dict[str, Any]],
    ) -> PossessionFrame | None:
        """Process one frame; returns None when the frame is not a wide shot."""
        people = [t for t in tracks if t.extras.get("class_name") == "person"]
        if self.shot_filter is not None:
            check = self.shot_filter.check(frame, [t.bbox for t in people])
            if not check.is_wide:
                # A cut: what happened off screen is unknown, so nothing carries over.
                self._frames_not_wide += 1
                self.ball.reset()
                self.possession.reset()
                self._last, self._last_ball, self._last_players = None, None, []
                return None

        self._frames_seen += 1
        self._learn_teams(frame, people)
        players = [PlayerBox(t.track_id, self._teams.get(t.track_id, -1), t.bbox) for t in people]
        height = frame.shape[0]
        ball = self.ball.update(frame_id, ball_candidates, height)
        result = self.possession.update(frame_id, ball.bbox, players, height)
        self._counts[result.team_id] += 1
        self._last, self._last_ball, self._last_players = result, ball, players
        return result

    def shares(self) -> dict[int, float] | None:
        decided = self._counts[0] + self._counts[1]
        if not decided:
            return None
        return {team: 100 * self._counts[team] / decided for team in (0, 1)}

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Team-coloured boxes, the ball's path and the possession board for the last frame."""
        players = self._last_players
        boxes: list[Sequence[float]] = [p.bbox for p in players]
        overlay = draw_boxes(
            frame,
            boxes=boxes,
            colors=[self._team_colors.get(p.team_id, (160, 160, 160)) for p in players],
        )
        overlay = draw_track_ids(overlay, boxes=boxes, track_ids=[p.track_id for p in players])
        ball_bbox = self._last_ball.bbox if self._last_ball is not None else None
        overlay = draw_ball(overlay, list(self.ball.trail), ball_bbox)
        current = self._last.team_id if self._last is not None else None
        return draw_possession_board(overlay, self.shares(), current, self._team_colors)

    def snapshot(self) -> dict[str, Any]:
        """JSON-ready state: running totals and who has the ball now."""
        return {
            **self.possession.summary(),
            "teams_ready": self._fitted,
            "frames_analysed": self._frames_seen,
            "frames_not_wide": self._frames_not_wide,
            "current_team": self._last.team_id if self._last is not None else None,
            "current_player": self._last.player_id if self._last is not None else None,
            "team_colors_bgr": {str(t): list(c) for t, c in sorted(self._team_colors.items())},
        }

    def _learn_teams(self, frame: np.ndarray, people: list[Any]) -> None:
        for track in people:
            samples = self._colors.setdefault(track.track_id, [])
            if len(samples) >= self.samples_per_track:
                continue
            color = self._classifier.extract_jersey_color(frame, list(track.bbox))
            if color is not None:
                samples.append(color)

        if not self._fitted and self._frames_seen >= self.warmup_frames:
            all_samples = [(tid, c) for tid, colors in self._colors.items() for c in colors]
            self._classifier.fit(all_samples)
            # fit() leaves the model unset when there are too few samples; try again later.
            self._fitted = self._classifier.kmeans is not None
            if self._fitted:
                self._team_colors = _bgr_team_colors(self._classifier)

        if self._fitted:
            for track_id, colors in self._colors.items():
                if track_id not in self._teams and len(colors) >= self.samples_per_track:
                    team, _ = self._classifier.predict(np.median(colors, axis=0))
                    self._teams[track_id] = team


def _bgr_team_colors(classifier: JerseyColorClassifier) -> dict[int, tuple[int, int, int]]:
    return {
        team: classifier.cluster_colors[cluster]
        for cluster, team in classifier.cluster_to_team.items()
        if team in (0, 1) and cluster in classifier.cluster_colors
    }


__all__ = ["LivePossession"]
