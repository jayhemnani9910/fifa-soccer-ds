"""Tests for following a pitch calibration through camera motion."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.calib.camera_tracking import track_camera

LENGTH, WIDTH = 105.0, 68.0
PX_PER_M = 10
MARGIN_M = 10
FRAME_SIZE = (960, 540)


def _pitch_texture(seed: int = 0) -> np.ndarray:
    """Top-down grass with blotches (for features) and white lines, 10 px per metre."""
    rng = np.random.default_rng(seed)
    height = int((WIDTH + 2 * MARGIN_M) * PX_PER_M)
    width = int((LENGTH + 2 * MARGIN_M) * PX_PER_M)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 3)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    texture = np.zeros((height, width, 3), dtype=np.uint8)
    texture[:, :, 0] = (30 + 40 * noise).astype(np.uint8)
    texture[:, :, 1] = (90 + 80 * noise).astype(np.uint8)
    texture[:, :, 2] = (30 + 40 * noise).astype(np.uint8)

    def px(x: float, y: float) -> tuple[int, int]:
        return int((x + MARGIN_M) * PX_PER_M), int((y + MARGIN_M) * PX_PER_M)

    white = (245, 245, 245)
    cv2.rectangle(texture, px(0, 0), px(LENGTH, WIDTH), white, 3)
    cv2.line(texture, px(LENGTH / 2, 0), px(LENGTH / 2, WIDTH), white, 3)
    cv2.circle(texture, px(LENGTH / 2, WIDTH / 2), int(9.15 * PX_PER_M), white, 3)
    for depth, box_width in ((16.5, 40.32), (5.5, 18.32)):
        top, bottom = (WIDTH - box_width) / 2, (WIDTH + box_width) / 2
        cv2.rectangle(texture, px(0, top), px(depth, bottom), white, 3)
        cv2.rectangle(texture, px(LENGTH - depth, top), px(LENGTH, bottom), white, 3)
    return texture


def _texture_to_pitch() -> np.ndarray:
    return np.array(
        [[1 / PX_PER_M, 0, -MARGIN_M], [0, 1 / PX_PER_M, -MARGIN_M], [0, 0, 1]], dtype=np.float64
    )


def _camera(step: int, pan_px: float = 6.0, zoom: float = 1.004) -> np.ndarray:
    """Pitch-to-image homography of a broadcast-like view that pans and zooms."""
    world = np.float32([[30, 10], [75, 10], [80, 60], [25, 60]])
    image = np.float32([[180, 120], [780, 120], [950, 520], [10, 520]])
    base = cv2.getPerspectiveTransform(world, image).astype(np.float64)
    centre = np.array(FRAME_SIZE) / 2
    s = zoom**step
    motion = np.array(
        [
            [s, 0, (1 - s) * centre[0] - pan_px * step],
            [0, s, (1 - s) * centre[1]],
            [0, 0, 1],
        ]
    )
    return motion @ base


def _render(pitch_to_image: np.ndarray, texture: np.ndarray) -> np.ndarray:
    return cv2.warpPerspective(texture, pitch_to_image @ _texture_to_pitch(), FRAME_SIZE)


def _error_m(image_to_pitch: np.ndarray, true_pitch_to_image: np.ndarray) -> float:
    """Mean pitch error over a grid of visible pitch points, in metres."""
    xs, ys = np.meshgrid(np.linspace(30, 75, 10), np.linspace(15, 55, 8))
    world = np.column_stack([xs.ravel(), ys.ravel()])
    pixels = cv2.perspectiveTransform(world[None], true_pitch_to_image)[0]
    visible = (
        (pixels[:, 0] >= 0)
        & (pixels[:, 0] < FRAME_SIZE[0])
        & (pixels[:, 1] >= 0)
        & (pixels[:, 1] < FRAME_SIZE[1])
    )
    back = cv2.perspectiveTransform(pixels[visible][None], image_to_pitch)[0]
    return float(np.linalg.norm(back - world[visible], axis=1).mean())


def _write_frames(tmp_path: Path, frames: list[np.ndarray]) -> list[Path]:
    paths = []
    for index, frame in enumerate(frames):
        path = tmp_path / f"frame_{index:06d}.png"
        cv2.imwrite(path.as_posix(), frame)
        paths.append(path)
    return paths


def test_calibration_follows_a_panning_zooming_camera(tmp_path: Path) -> None:
    texture = _pitch_texture()
    cameras = [_camera(step) for step in range(30)]
    paths = _write_frames(tmp_path, [_render(camera, texture) for camera in cameras])

    results = track_camera(paths, np.linalg.inv(cameras[0]))

    assert [r.status for r in results] == ["calibrated"] * 30
    errors = [_error_m(r.image_to_pitch, cameras[i]) for i, r in enumerate(results)]
    assert max(errors) < 0.5, errors
    # The camera moved 174 px; a calibration left at frame 0 would be metres off.
    assert _error_m(np.linalg.inv(cameras[0]), cameras[-1]) > 5.0


def test_a_camera_cut_marks_that_frame_and_all_later_frames_lost(tmp_path: Path) -> None:
    texture = _pitch_texture()
    other_view = _pitch_texture(seed=7)
    frames = [_render(_camera(step), texture) for step in range(6)]
    frames[3] = cv2.flip(_render(_camera(0), other_view), 1)
    paths = _write_frames(tmp_path, frames)

    results = track_camera(paths, np.linalg.inv(_camera(0)))

    assert [r.status for r in results] == ["calibrated"] * 3 + ["lost"] * 3
    assert all(r.image_to_pitch is None for r in results[3:])
    assert "frame 3" in results[5].reason


def test_bad_first_calibration_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="First-frame calibration"):
        track_camera([tmp_path / "frame_000000.png"], np.zeros((3, 3)))


def test_pipeline_skips_frames_the_camera_could_not_be_followed(tmp_path: Path) -> None:
    from src.calib.pitch_transform import PitchCoordinateTransformer
    from src.pipeline_full import _per_frame_transformers
    from src.track.bytetrack_runtime import Tracklets

    texture = _pitch_texture()
    frames = [_render(_camera(step), texture) for step in range(5)]
    frames[3] = cv2.flip(_render(_camera(0), _pitch_texture(seed=7)), 1)
    paths = _write_frames(tmp_path, frames)
    first = PitchCoordinateTransformer.from_homography_matrix(
        np.linalg.inv(_camera(0)), (FRAME_SIZE[1], FRAME_SIZE[0]), LENGTH, WIDTH
    )
    history = [Tracklets(frame_id=index, items=[]) for index in range(5)]

    static, no_report = _per_frame_transformers(first, paths, history, "static")
    tracked, report = _per_frame_transformers(first, paths, history, "track")

    assert set(static) == {0, 1, 2, 3, 4}
    assert all(transformer is first for transformer in static.values())
    assert no_report is None
    assert set(tracked) == {0, 1, 2}
    assert report is not None
    assert (report["calibrated_frames"], report["lost_frames"]) == (3, 2)
    assert "frame 3" in report["lost_reason"]
    # Frame 2 is followed, not copied from frame 0.
    pixel = cv2.perspectiveTransform(np.array([[[52.5, 34.0]]]), _camera(2))[0, 0]
    point = tracked[2].pixel_to_pitch((float(pixel[0]), float(pixel[1])))
    assert abs(point.x_meters - 52.5) < 0.5
    assert abs(point.y_meters - 34.0) < 0.5


def test_unknown_calibration_mode_is_rejected() -> None:
    from src.pipeline_full import PipelineConfig

    with pytest.raises(ValueError, match="calibration_mode"):
        PipelineConfig(enable_tactical_analytics=False, calibration_mode="guess")
