"""Ball training set construction and centre-distance matching."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.detect.train_ball import build_dataset, confident_labels, grass_around, match_balls

BALL = [636, 356, 644, 364]


def _image(grass: bool = True) -> np.ndarray:
    image = np.full((720, 1280, 3), (40, 140, 40) if grass else (60, 200, 230), dtype=np.uint8)
    image[356:364, 636:644] = 255
    return image


def _records(
    tmp_path: Path, scores: list[float | None], wide: bool = True, grass: bool = True
) -> list[dict]:
    frames = tmp_path / "frames"
    frames.mkdir(exist_ok=True)
    records = []
    for index, score in enumerate(scores):
        path = frames / f"frame_{index:06d}.jpg"
        cv2.imwrite(path.as_posix(), _image(grass))
        records.append(
            {
                "path": path.as_posix(),
                "width": 1280,
                "height": 720,
                "wide": wide,
                "balls": [] if score is None else [{"bbox": BALL, "score": score}],
            }
        )
    return records


def test_dataset_keeps_confident_balls_and_splits_by_order(tmp_path: Path) -> None:
    records = _records(tmp_path, [0.9] * 8 + [0.1, None] + [0.9] * 2)
    out = tmp_path / "dataset"

    counts = build_dataset(records, out, min_score=0.4, min_grass=0.6, val_fraction=0.2)

    assert counts == {"train": 8, "val": 2}
    val_images = sorted(p.name for p in (out / "images" / "val").iterdir())
    # The last frames in order go to validation, not a random sample.
    assert val_images == ["frames__frame_000010.jpg", "frames__frame_000011.jpg"]
    label = (out / "labels" / "train" / "frames__frame_000000.txt").read_text().split()
    assert label == ["0", "0.500000", "0.500000", "0.006250", "0.011111"]
    assert (out / "images" / "train" / "frames__frame_000000.jpg").is_symlink()
    assert "names:\n  0: ball" in (out / "data.yaml").read_text()


def test_dataset_ignores_frames_that_are_not_wide(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="confident ball"):
        build_dataset(_records(tmp_path, [0.9] * 12, wide=False), tmp_path / "dataset")


def test_ball_off_the_pitch_is_not_a_label(tmp_path: Path) -> None:
    (tmp_path / "pitch").mkdir()
    (tmp_path / "crowd").mkdir()
    on_pitch = _records(tmp_path / "pitch", [0.9], grass=True)
    in_crowd = _records(tmp_path / "crowd", [0.9], grass=False)

    assert grass_around(_image(True), BALL) == pytest.approx(1.0)
    assert grass_around(_image(False), BALL) == 0.0
    assert confident_labels(on_pitch + in_crowd) == on_pitch


def test_dataset_refuses_a_non_empty_directory(tmp_path: Path) -> None:
    out = tmp_path / "dataset"
    out.mkdir()
    (out / "old.txt").write_text("x")

    with pytest.raises(FileExistsError):
        build_dataset(_records(tmp_path, [0.9] * 12), out)


@pytest.mark.parametrize(
    "kwargs", [{"val_fraction": 0}, {"val_fraction": 1}, {"min_score": 0}, {"min_grass": 2}]
)
def test_dataset_rejects_bad_settings(tmp_path: Path, kwargs) -> None:
    with pytest.raises(ValueError):
        build_dataset(_records(tmp_path, [0.9] * 12), tmp_path / "dataset", **kwargs)


def test_match_balls_by_centre_distance() -> None:
    expected = [[100, 100, 108, 108]]

    assert match_balls([[104, 102, 112, 110]], expected).true_positives == 1
    far = match_balls([[200, 200, 208, 208]], expected)
    assert (far.true_positives, far.false_positives, far.false_negatives) == (0, 1, 1)
    missed = match_balls([], expected)
    assert missed.recall == 0.0
    assert missed.precision is None


def test_match_balls_is_one_to_one() -> None:
    match = match_balls([[100, 100, 108, 108], [101, 101, 109, 109]], [[100, 100, 108, 108]])

    assert (match.true_positives, match.false_positives) == (1, 1)
