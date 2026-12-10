"""Possession on a stream: LivePossession, fifa-live config and the live API endpoint."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import httpx
import numpy as np
import pytest

from src.analytics.possession import PossessionConfig
from src.detect.shot_filter import WideShotFilter
from src.live.barca_api import BarcaAPIServer, _default_ball_detector_factory
from src.live.possession_live import LivePossession
from src.live.run_live import LivePossessionConfig
from src.pipeline_orchestrator import WeightsNotConfiguredError

# Two red players, two blue players and a yellow referee on grass: (bbox, BGR colour).
PLAYERS = [
    ([100, 100, 130, 180], (0, 0, 220)),
    ([300, 100, 330, 180], (0, 0, 220)),
    ([500, 100, 530, 180], (220, 0, 0)),
    ([700, 100, 730, 180], (220, 0, 0)),
    ([900, 100, 930, 180], (0, 220, 220)),
]
BALL = {"bbox": [132, 172, 140, 180], "confidence": 0.8, "class_name": "sports ball"}


@dataclass
class Track:
    track_id: int
    bbox: list[float]
    extras: dict[str, Any] = field(default_factory=lambda: {"class_name": "person"})


def _frame(grass: bool = True) -> np.ndarray:
    frame = np.full((720, 1280, 3), (40, 140, 40) if grass else (90, 90, 90), dtype=np.uint8)
    for (x1, y1, x2, y2), colour in PLAYERS:
        frame[y1:y2, x1:x2] = colour
    return frame


TRACKS = [Track(index, list(map(float, bbox))) for index, (bbox, _) in enumerate(PLAYERS)]


def _live(**kwargs) -> LivePossession:
    return LivePossession(
        PossessionConfig(hold_frames=2), warmup_frames=2, samples_per_track=1, **kwargs
    )


def test_possession_is_unknown_until_teams_are_learned() -> None:
    live = _live()
    first = live.update(0, _frame(), TRACKS, [BALL])

    assert first is not None and first.team_id is None
    assert live.snapshot()["teams_ready"] is False
    assert live.shares() is None


def test_team_on_the_ball_gets_possession_after_warmup() -> None:
    live = _live()
    results = [live.update(i, _frame(), TRACKS, [BALL]) for i in range(5)]

    red_team = live._teams[0]
    assert red_team in (0, 1)
    assert live._teams[1] == red_team
    assert live._teams[2] != red_team
    assert results[-1] is not None and results[-1].team_id == red_team
    snapshot = live.snapshot()
    assert snapshot["teams_ready"] is True
    assert snapshot["current_team"] == red_team
    assert snapshot["share_pct"][str(red_team)] == 100.0
    assert live.draw(_frame()).shape == (720, 1280, 3)


def test_cutaway_resets_possession_and_is_counted() -> None:
    live = _live(shot_filter=WideShotFilter())
    for i in range(4):
        live.update(i, _frame(), TRACKS, [BALL])

    skipped = live.update(4, _frame(grass=False), TRACKS, [BALL])

    assert skipped is None
    assert live.possession.owner is None
    assert live.snapshot()["frames_not_wide"] == 1
    assert live.snapshot()["current_team"] is None


def test_live_possession_rejects_bad_settings() -> None:
    with pytest.raises(ValueError):
        LivePossession(warmup_frames=0)


@pytest.mark.parametrize(
    "kwargs",
    [{"ball_weights": "ball.pt"}, {"wide_shots_only": True}, {"enabled": True, "hold_frames": 0}],
)
def test_fifa_live_possession_config_is_validated(kwargs) -> None:
    with pytest.raises(ValueError):
        LivePossessionConfig(**kwargs)


# ---------------------------------------------------------------------- live API


@pytest.fixture(autouse=True)
def _run_thread_offloads_inline(monkeypatch: pytest.MonkeyPatch) -> None:
    async def run_inline(function, /, *args, **kwargs):  # type: ignore[no-untyped-def]
        return function(*args, **kwargs)

    monkeypatch.setattr("src.live.barca_api.asyncio.to_thread", run_inline)


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"


class _Boxes:
    def __init__(self) -> None:
        self.xyxy = np.array([bbox for bbox, _ in PLAYERS] + [BALL["bbox"]], dtype=float)
        self.conf = np.array([0.9] * len(PLAYERS) + [0.8])
        self.cls = np.array([0] * len(PLAYERS) + [32])


class _Result:
    names = {0: "person", 32: "sports ball"}

    def __init__(self) -> None:
        self.boxes = _Boxes()


class _Detector:
    def predict(self, frame, conf: float = 0.5, verbose: bool = False):
        return [_Result()]


class _Capture:
    def __init__(self, url: str) -> None:
        self.url = url
        self.stopped = False

    def start(self) -> bool:
        return True

    def iter_frames(self):
        for _ in range(6):
            if self.stopped:
                return
            yield _frame()

    def stop(self) -> None:
        self.stopped = True


def _server() -> BarcaAPIServer:
    return BarcaAPIServer(
        detector_factory=_Detector,
        ball_detector_factory=lambda: None,
        capture_factory=_Capture,  # type: ignore[arg-type]
        target_validator=lambda _url: None,
        batch_size=1,
        api_key=None,
    )


@pytest.mark.anyio
async def test_live_api_reports_possession() -> None:
    server = _server()
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        started = await client.post(
            "/stream/start",
            json={"rtsp_url": "rtsp://example", "possession": True, "possession_hold_frames": 2},
        )
        assert started.status_code == 200

        payload: dict[str, Any] = {}
        for _ in range(50):
            payload = (await client.get("/possession")).json()
            if payload.get("frames_analysed") == 6:
                break
            await asyncio.sleep(0.02)
        await client.post("/stream/stop")

    assert payload["frames_analysed"] == 6
    assert payload["frames_with_ball"] == 6
    assert payload["hold_frames"] == 2
    server.shutdown()


@pytest.mark.anyio
async def test_live_api_possession_needs_to_be_requested() -> None:
    server = _server()
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/possession")

    assert response.status_code == 409


def test_ball_detector_factory_is_optional_but_checked(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    monkeypatch.delenv("BALL_WEIGHTS", raising=False)
    assert _default_ball_detector_factory() is None

    monkeypatch.setenv("BALL_WEIGHTS", str(tmp_path / "missing.pt"))
    with pytest.raises(WeightsNotConfiguredError, match="BALL_WEIGHTS"):
        _default_ball_detector_factory()
