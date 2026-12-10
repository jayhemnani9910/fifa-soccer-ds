from __future__ import annotations

import numpy as np
import pytest

from src.analytics.team_classifier import JerseyColorClassifier


def test_insufficient_color_evidence_does_not_invent_team() -> None:
    classifier = JerseyColorClassifier(min_samples=5)

    assignments = classifier.classify_tracks(
        frames={},
        tracklets=[{"track_id": 7, "frame_id": 0, "bbox": [0, 0, 10, 10]}],
    )

    assert assignments[7].team_id == -1
    assert assignments[7].confidence == 0.0


@pytest.mark.parametrize("argument", ["n_teams", "min_samples"])
def test_classifier_rejects_non_positive_configuration(argument: str) -> None:
    kwargs = {argument: 0}
    with pytest.raises(ValueError, match="must be positive"):
        JerseyColorClassifier(**kwargs)


def _pitch_with_players(kits: list[tuple[int, int, int] | str]) -> tuple[dict, list[dict]]:
    """One frame of grass with a 30x80 player per kit; "stripes" is a blue/garnet shirt."""
    frame = np.full((300, 60 * len(kits) + 60, 3), (40, 140, 40), dtype=np.uint8)
    tracklets = []
    for index, kit in enumerate(kits):
        x = 30 + index * 60
        if kit == "stripes":
            for column in range(30):
                frame[100:180, x + column] = (160, 40, 20) if column // 5 % 2 else (60, 20, 140)
        else:
            frame[100:180, x : x + 30] = kit
        tracklets.append({"track_id": index, "frame_id": 0, "bbox": [x, 100, x + 30, 180]})
    return {0: frame}, tracklets


def test_referee_far_from_both_kits_gets_no_team() -> None:
    white, stripes, yellow = (230, 230, 230), "stripes", (0, 230, 230)
    frames, tracklets = _pitch_with_players([white] * 6 + [stripes] * 6 + [yellow])

    assignments = JerseyColorClassifier().classify_tracks(frames, tracklets)

    whites = {assignments[i].team_id for i in range(6)}
    striped = {assignments[i].team_id for i in range(6, 12)}
    assert len(whites) == 1 and len(striped) == 1  # a striped kit is still one team
    assert whites | striped == {0, 1}
    assert assignments[12].team_id == -1


def test_unfitted_classifier_does_not_default_to_a_team() -> None:
    assert JerseyColorClassifier().predict(np.array([50.0, 128.0, 128.0])) == (-1, 0.0)


def test_team_colours_are_bgr() -> None:
    frames, tracklets = _pitch_with_players([(0, 0, 220)] * 3 + [(220, 0, 0)] * 3)

    assignments = JerseyColorClassifier().classify_tracks(frames, tracklets)

    red = assignments[0].dominant_color
    assert red[2] > 150 and red[0] < 80  # BGR: red channel last
