"""Possession and the wide-shot filter through process_frames_directory."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import src.detect.infer as detect_infer
from src.pipeline_full import PipelineConfig, process_frames_directory

GRASS = (40, 140, 40)
# Two red players, two blue players, one yellow referee: (bbox, BGR colour).
PLAYERS = [
    ([100, 100, 130, 180], (0, 0, 220)),
    ([300, 100, 330, 180], (0, 0, 220)),
    ([500, 100, 530, 180], (220, 0, 0)),
    ([700, 100, 730, 180], (220, 0, 0)),
    ([900, 100, 930, 180], (0, 220, 220)),
]
BALL_NEAR_FIRST_RED = [132, 172, 140, 180]


class _Tensor(list):
    def cpu(self):
        return self

    def detach(self):
        return self

    def numpy(self):
        return self

    def tolist(self):
        return list(self)


class _Boxes:
    def __init__(self, boxes: list[tuple[list[float], float, int]]):
        self.xyxy = _Tensor([b for b, _, _ in boxes])
        self.conf = _Tensor([c for _, c, _ in boxes])
        self.cls = _Tensor([k for _, _, k in boxes])


class _Result:
    names = {0: "person", 32: "sports ball"}

    def __init__(self, boxes):
        self.boxes = _Boxes(boxes)


class ScriptedYOLO:
    """Five players every frame, and the ball at the first red player's feet."""

    names = _Result.names

    def __init__(self, weights: str):
        self.weights = weights

    def to(self, device: str):
        return self

    def predict(self, source, conf: float = 0.25, verbose: bool = False, **_):
        boxes = [(list(map(float, bbox)), 0.9, 0) for bbox, _ in PLAYERS]
        boxes.append((list(map(float, BALL_NEAR_FIRST_RED)), 0.8, 32))
        return [_Result(boxes)]


def _write_frames(frames_dir: Path, count: int, grass: bool = True) -> None:
    frames_dir.mkdir()
    for index in range(count):
        frame = np.full((720, 1280, 3), GRASS if grass else (90, 90, 90), dtype=np.uint8)
        for (x1, y1, x2, y2), colour in PLAYERS:
            frame[y1:y2, x1:x2] = colour
        cv2.imwrite((frames_dir / f"frame_{index:06d}.jpg").as_posix(), frame)


@pytest.fixture(autouse=True)
def _scripted_detector(monkeypatch):
    monkeypatch.setattr(detect_infer, "YOLO", ScriptedYOLO)


def test_possession_goes_to_the_team_on_the_ball(tmp_path: Path) -> None:
    _write_frames(tmp_path / "frames", 6)
    config = PipelineConfig(max_frames=0, possession=True, possession_hold_frames=3)

    summary = process_frames_directory(tmp_path / "frames", tmp_path / "out", config)

    red_team = summary.team_assignments[str(summary.unique_track_ids[0])]["team_id"]
    assert red_team in (0, 1)
    possession = json.loads((tmp_path / "out" / "possession.json").read_text())
    assert [f["team_id"] for f in possession["frames"]] == [None, None] + [red_team] * 4
    assert possession["summary"]["share_pct"][str(red_team)] == 100.0
    assert possession["summary"]["frames_unknown"] == 2
    assert "sports ball class" in possession["summary"]["ball_source"]
    saved = json.loads((tmp_path / "out" / "pipeline_summary.json").read_text())
    assert saved["possession"]["share_pct"] == possession["summary"]["share_pct"]
    assert len(list((tmp_path / "out" / "overlays").glob("*.jpg"))) == 6


def test_dedicated_ball_model_is_used_when_given(tmp_path: Path) -> None:
    _write_frames(tmp_path / "frames", 3)
    config = PipelineConfig(
        max_frames=0, possession=True, possession_hold_frames=1, ball_weights="ball.pt"
    )

    summary = process_frames_directory(tmp_path / "frames", tmp_path / "out", config)

    assert summary.possession is not None
    assert summary.possession["ball_source"] == "ball.pt"
    assert summary.possession["frames_with_ball"] == 3


def test_wide_shot_filter_skips_frames_without_grass(tmp_path: Path) -> None:
    _write_frames(tmp_path / "frames", 2, grass=False)
    config = PipelineConfig(max_frames=0, wide_shots_only=True)

    with pytest.raises(RuntimeError, match="No wide shots"):
        process_frames_directory(tmp_path / "frames", tmp_path / "out", config)


def test_wide_shot_filter_reports_skipped_frames(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 3)
    grey = np.full((720, 1280, 3), (90, 90, 90), dtype=np.uint8)
    cv2.imwrite((frames_dir / "frame_000001.jpg").as_posix(), grey)
    config = PipelineConfig(max_frames=0, wide_shots_only=True)

    summary = process_frames_directory(frames_dir, tmp_path / "out", config)

    assert summary.skipped_not_wide == 1
    saved = json.loads((tmp_path / "out" / "pipeline_summary.json").read_text())
    assert saved["skipped_not_wide"] == 1


def test_possession_forgets_the_owner_across_a_skipped_frame(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    _write_frames(frames_dir, 5)
    grey = np.full((720, 1280, 3), (90, 90, 90), dtype=np.uint8)
    cv2.imwrite((frames_dir / "frame_000002.jpg").as_posix(), grey)
    config = PipelineConfig(
        max_frames=0, wide_shots_only=True, possession=True, possession_hold_frames=2
    )

    summary = process_frames_directory(frames_dir, tmp_path / "out", config)

    possession = json.loads((tmp_path / "out" / "possession.json").read_text())
    teams = [f["team_id"] for f in possession["frames"]]
    assert [f["frame_id"] for f in possession["frames"]] == [0, 1, 3, 4]
    assert teams[0] is None and teams[2] is None  # a streak restarts after the gap
    assert summary.possession is not None
    assert summary.possession["frames_not_analysed"] == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"possession": True, "enable_team_classification": False}, "team_classification"),
        ({"ball_weights": "ball.pt"}, "only used with possession"),
        ({"possession": True, "possession_hold_frames": 0}, "hold_frames"),
        ({"possession": True, "possession_radius": 0}, "radius"),
    ],
)
def test_possession_config_is_validated(kwargs, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PipelineConfig(**kwargs)
