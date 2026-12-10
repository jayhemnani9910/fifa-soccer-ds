"""Possession attribution, the ball tracker and the wide-shot filter."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest

from src.analytics.possession import PlayerBox, PossessionConfig, PossessionTracker
from src.detect.shot_filter import WideShotFilter, grass_ratio
from src.track.ball import BALL_CLASS_NAMES, BallTracker, ball_candidates, ball_class_names

HEIGHT = 720
RED = PlayerBox(track_id=1, team_id=0, bbox=[100, 100, 130, 180])
BLUE = PlayerBox(track_id=2, team_id=1, bbox=[400, 100, 430, 180])
REFEREE = PlayerBox(track_id=3, team_id=-1, bbox=[700, 100, 730, 180])


def _ball_at(x: float, y: float) -> list[float]:
    return [x - 4, y - 4, x + 4, y + 4]


def _run(tracker: PossessionTracker, balls: Sequence[list[float] | None], players=None) -> list:
    players = players if players is not None else [RED, BLUE, REFEREE]
    return [tracker.update(i, ball, players, HEIGHT) for i, ball in enumerate(balls)]


# ------------------------------------------------------------------ possession


def test_team_gains_possession_only_after_hold_frames() -> None:
    tracker = PossessionTracker(PossessionConfig(hold_frames=3))
    frames = _run(tracker, [_ball_at(135, 170)] * 4)

    assert [f.team_id for f in frames] == [None, None, 0, 0]
    assert frames[3].player_id == RED.track_id


def test_brief_touch_by_opponent_does_not_flip_possession() -> None:
    tracker = PossessionTracker(PossessionConfig(hold_frames=3))
    near_red, near_blue = _ball_at(135, 170), _ball_at(435, 170)
    frames = _run(tracker, [near_red] * 3 + [near_blue] * 2 + [near_red])

    assert [f.team_id for f in frames] == [None, None, 0, 0, 0, 0]
    assert tracker.changes == 0


def test_possession_changes_after_opponent_holds_the_ball() -> None:
    tracker = PossessionTracker(PossessionConfig(hold_frames=2))
    frames = _run(tracker, [_ball_at(135, 170)] * 2 + [_ball_at(435, 170)] * 2)

    assert [f.team_id for f in frames] == [None, 0, 0, 1]
    assert tracker.changes == 1


def test_loose_ball_keeps_the_last_team_in_possession() -> None:
    tracker = PossessionTracker(PossessionConfig(hold_frames=2))
    frames = _run(tracker, [_ball_at(135, 170)] * 2 + [_ball_at(260, 400)] * 3)

    assert [f.team_id for f in frames] == [None, 0, 0, 0, 0]
    assert frames[-1].player_id is None


def test_frame_without_a_ball_is_unknown_but_keeps_the_count() -> None:
    tracker = PossessionTracker(PossessionConfig(hold_frames=2))
    near_red = _ball_at(135, 170)
    frames = _run(tracker, [near_red, None, near_red, None])

    assert [f.team_id for f in frames] == [None, None, 0, None]
    assert frames[1].ball_seen is False
    assert tracker.owner == 0


def test_loose_frames_between_touches_do_not_break_the_count() -> None:
    tracker = PossessionTracker(PossessionConfig(hold_frames=3))
    near_red, loose = _ball_at(135, 170), _ball_at(260, 400)
    frames = _run(tracker, [near_red, loose, loose, near_red, loose, near_red])

    assert [f.team_id for f in frames] == [None] * 5 + [0]


def test_referee_touch_resets_the_count() -> None:
    tracker = PossessionTracker(PossessionConfig(hold_frames=2))
    frames = _run(tracker, [_ball_at(135, 170), _ball_at(735, 170), _ball_at(135, 170)])

    assert all(f.team_id is None for f in frames)


def test_referee_nearest_the_ball_never_gets_possession() -> None:
    tracker = PossessionTracker(PossessionConfig(hold_frames=1))
    frames = _run(tracker, [_ball_at(735, 170)] * 3)

    assert all(f.team_id is None for f in frames)
    assert tracker.summary()["share_pct"] is None


def test_radius_scales_with_frame_height() -> None:
    config = PossessionConfig(radius=45 / 720, hold_frames=1)
    ball = _ball_at(130 + 60, 140)  # 60 px right of the red box

    at_720 = PossessionTracker(config).update(0, ball, [RED], 720)
    at_1080 = PossessionTracker(config).update(0, ball, [RED], 1080)

    assert at_720.team_id is None  # 45 px radius
    assert at_1080.team_id == 0  # 67.5 px radius


def test_summary_counts_unknown_frames_separately() -> None:
    tracker = PossessionTracker(PossessionConfig(hold_frames=1))
    _run(tracker, [None, _ball_at(135, 170), _ball_at(135, 170), _ball_at(435, 170)])
    summary = tracker.summary()

    assert summary["frames"] == 4
    assert summary["frames_with_ball"] == 3
    assert summary["frames_by_team"] == {"0": 2, "1": 1}
    assert summary["frames_unknown"] == 1
    assert summary["share_pct"] == {"0": 66.67, "1": 33.33}


def test_reset_forgets_the_owner() -> None:
    tracker = PossessionTracker(PossessionConfig(hold_frames=1))
    _run(tracker, [_ball_at(135, 170)])
    tracker.reset()

    assert tracker.owner is None


@pytest.mark.parametrize(
    "kwargs", [{"radius": 0}, {"radius": float("nan")}, {"radius": 2}, {"hold_frames": 0}]
)
def test_possession_config_rejects_bad_values(kwargs) -> None:
    with pytest.raises(ValueError):
        PossessionConfig(**kwargs)


# ----------------------------------------------------------------- ball tracker


def _ball(x: float, y: float, score: float = 0.9) -> dict:
    return {"bbox": _ball_at(x, y), "confidence": score, "class_name": "sports ball"}


def test_ball_tracker_starts_on_the_most_confident_candidate() -> None:
    tracker = BallTracker()
    seen = tracker.update(0, [_ball(100, 100, 0.3), _ball(500, 300, 0.8)], HEIGHT)

    assert seen.centre == (500, 300)


def test_ball_tracker_prefers_the_candidate_near_the_last_ball() -> None:
    tracker = BallTracker()
    tracker.update(0, [_ball(500, 300)], HEIGHT)
    seen = tracker.update(1, [_ball(520, 300, 0.4), _ball(100, 100, 0.95)], HEIGHT)

    assert seen.centre == (520, 300)


def test_ball_tracker_rejects_an_impossible_jump_and_does_not_interpolate() -> None:
    tracker = BallTracker(max_step=0.06)  # 43 px a frame at 720p
    tracker.update(0, [_ball(500, 300)], HEIGHT)
    seen = tracker.update(1, [_ball(900, 300)], HEIGHT)

    assert seen.bbox is None
    assert seen.score is None


def test_ball_tracker_allows_more_travel_after_missed_frames() -> None:
    tracker = BallTracker(max_step=0.06)
    tracker.update(0, [_ball(500, 300)], HEIGHT)
    seen = tracker.update(3, [_ball(600, 300)], HEIGHT)  # 100 px over 3 frames

    assert seen.centre == (600, 300)


def test_ball_tracker_reacquires_after_max_missing() -> None:
    tracker = BallTracker(max_missing=2)
    tracker.update(0, [_ball(500, 300)], HEIGHT)
    seen = tracker.update(5, [_ball(50, 50)], HEIGHT)

    assert seen.centre == (50, 50)


def test_ball_tracker_ignores_low_scores_and_accepts_score_key() -> None:
    tracker = BallTracker(min_score=0.5)
    low = tracker.update(0, [_ball(100, 100, 0.2)], HEIGHT)
    filtered = tracker.update(1, [{"bbox": _ball_at(10, 10), "score": 0.7}], HEIGHT)

    assert low.bbox is None
    assert filtered.centre == (10, 10)


def test_ball_tracker_reset_clears_the_trail() -> None:
    tracker = BallTracker()
    tracker.update(0, [_ball(500, 300)], HEIGHT)
    tracker.reset()

    assert not tracker.trail


def test_ball_candidates_keeps_only_balls() -> None:
    detections = [_ball(1, 1), {"bbox": [0, 0, 5, 5], "class_name": "person"}]

    assert ball_candidates(detections) == [detections[0]]


# ----------------------------------------------------------------- shot filter


def _pitch(height: int = 720, width: int = 1280, green: float = 1.0) -> np.ndarray:
    frame = np.full((height, width, 3), (128, 128, 128), dtype=np.uint8)
    frame[int(height * (1 - green)) :, :] = (40, 140, 40)  # BGR grass
    return frame


def test_wide_shot_passes() -> None:
    check = WideShotFilter().check(_pitch(), [[0, 0, 20, 60], [100, 100, 120, 170]])

    assert check.is_wide
    assert check.reason == "wide"


def test_close_up_with_big_players_is_rejected() -> None:
    check = WideShotFilter().check(_pitch(), [[0, 0, 200, 600]])

    assert not check.is_wide
    assert check.reason == "players too large"


def test_frame_with_little_grass_is_rejected() -> None:
    check = WideShotFilter().check(_pitch(green=0.3), [[0, 0, 20, 60]])

    assert not check.is_wide
    assert check.reason == "too little grass"
    assert check.grass_ratio == pytest.approx(0.3, abs=0.01)


def test_frame_without_players_is_not_taken_as_wide() -> None:
    assert WideShotFilter().check(_pitch(), []).reason == "no players detected"


def test_grass_ratio_rejects_an_empty_frame() -> None:
    with pytest.raises(ValueError):
        grass_ratio(np.zeros((0, 0, 3), dtype=np.uint8))


@pytest.mark.parametrize("value", [0, -0.1, 1.5, float("inf")])
def test_shot_filter_rejects_bad_thresholds(value: float) -> None:
    with pytest.raises(ValueError):
        WideShotFilter(min_grass_ratio=value)


class _Model:
    def __init__(self, names: dict[int, str]) -> None:
        self.names = names


def test_one_class_model_is_a_ball_model_whatever_its_class_is_called() -> None:
    names = ball_class_names(_Model({0: "item"}))  # Ultralytics' name under single_cls

    assert ball_candidates([{"bbox": [0, 0, 5, 5], "class_name": "item"}], names)


def test_multi_class_model_needs_a_ball_class() -> None:
    assert ball_class_names(_Model({0: "person", 32: "sports ball"})) == BALL_CLASS_NAMES
    with pytest.raises(ValueError, match="no ball class"):
        ball_class_names(_Model({0: "person", 1: "car"}))
