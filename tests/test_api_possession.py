"""Possession through the batch API request, the orchestrator and the response schema."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from src.api import main as api
from src.pipeline_orchestrator import PipelineOrchestrator, WeightsNotConfiguredError
from src.schemas import YouTubeAnalysisRequest

URL = "https://www.youtube.com/watch?v=test123abcd"


@pytest.fixture()
def weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("ANALYSIS_OUTPUT_ROOT", str(tmp_path))
    monkeypatch.delenv("BALL_WEIGHTS", raising=False)
    path = tmp_path / "detector.pt"
    path.write_bytes(b"dummy-checkpoint-bytes")
    monkeypatch.setenv("YOLO_WEIGHTS", str(path))
    return path


def test_possession_needs_a_real_frame_rate() -> None:
    with pytest.raises(ValidationError, match="frame_rate of at least 5"):
        YouTubeAnalysisRequest(url=URL, possession=True, frame_rate=1.0)

    assert YouTubeAnalysisRequest(url=URL, possession=True, frame_rate=5.0).possession


def test_orchestrator_scales_hold_frames_with_frame_rate(weights: Path) -> None:
    request = YouTubeAnalysisRequest(url=URL, possession=True, wide_shots_only=True, frame_rate=30)

    config = PipelineOrchestrator()._pipeline_config(request)

    assert config.possession and config.wide_shots_only
    assert config.possession_hold_frames == 10
    assert config.ball_weights == ""


def test_orchestrator_uses_ball_weights_only_with_possession(
    weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("BALL_WEIGHTS", str(weights))
    orchestrator = PipelineOrchestrator()

    with_possession = orchestrator._pipeline_config(
        YouTubeAnalysisRequest(url=URL, possession=True, frame_rate=10)
    )
    without = orchestrator._pipeline_config(YouTubeAnalysisRequest(url=URL))

    assert with_possession.ball_weights == str(weights)
    assert without.ball_weights == ""


def test_missing_ball_weights_file_is_refused(
    weights: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("BALL_WEIGHTS", str(tmp_path / "missing.pt"))

    with pytest.raises(WeightsNotConfiguredError, match="BALL_WEIGHTS"):
        PipelineOrchestrator()._pipeline_config(
            YouTubeAnalysisRequest(url=URL, possession=True, frame_rate=10)
        )


def test_possession_reaches_the_pipeline_output(weights: Path) -> None:
    possession = {"share_pct": {"0": 60.0, "1": 40.0}, "frames_unknown": 3}

    def processor(_url, output_dir, *_args, **_kwargs):
        return {
            "classification": {"is_soccer": True, "confidence": 0.9, "processing_info": {}},
            "pipeline_summary": {"unique_track_ids": [1], "processing_success_rate": 1.0},
            "possession": possession,
        }

    async def inline(function, *args, **kwargs):
        return function(*args, **kwargs)

    request = YouTubeAnalysisRequest(url=URL, possession=True, frame_rate=10)
    with patch("src.pipeline_orchestrator.asyncio.to_thread", side_effect=inline):
        result = asyncio.run(
            PipelineOrchestrator(processor=processor).process_youtube_video(request)
        )

    assert result.possession == possession


@pytest.mark.anyio
async def test_api_rejects_possession_at_a_low_frame_rate(
    weights: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api, "orchestrator", PipelineOrchestrator())
    monkeypatch.setattr(api, "API_KEY", None)
    transport = httpx.ASGITransport(app=api.app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/analyze", json={"youtube_url": URL, "possession": True, "frame_rate": 1.0}
        )

    assert response.status_code == 400
    assert "frame_rate" in response.json()["error"]["message"]
    api.task_storage.clear()


@pytest.fixture()
def anyio_backend() -> str:
    return "asyncio"
