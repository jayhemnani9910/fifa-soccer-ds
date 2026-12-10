"""Tests for overlay label placement."""

import numpy as np
from numpy.typing import NDArray

from src.utils.overlay import draw_boxes, draw_track_ids


def _color_mask(frame: NDArray[np.uint8], color: tuple[int, int, int]) -> NDArray[np.bool_]:
    b, g, r = color
    return (frame[:, :, 0] == b) & (frame[:, :, 1] == g) & (frame[:, :, 2] == r)


def test_track_id_is_drawn_above_class_label():
    frame = np.zeros((120, 120, 3), dtype=np.uint8)
    boxes = [[20, 80, 100, 110]]

    output = draw_boxes(frame, boxes, labels=["person"])
    output = draw_track_ids(output, boxes, track_ids=[14])

    class_rows = np.where(_color_mask(output, (0, 255, 0)))[0]
    id_rows = np.where(_color_mask(output, (255, 255, 0)))[0]

    assert id_rows.size > 0
    assert class_rows.size > 0
    assert id_rows.max() < class_rows.min()


def test_track_id_remains_visible_for_box_at_top_edge():
    frame = np.zeros((80, 120, 3), dtype=np.uint8)
    boxes = [[20, 1, 100, 50]]

    output = draw_track_ids(frame, boxes, track_ids=[14])

    id_rows, id_cols = np.where(_color_mask(output, (255, 255, 0)))

    assert id_rows.size > 0
    assert id_rows.min() > 0
    assert id_rows.max() < output.shape[0]
    assert id_cols.min() >= 20
    assert id_cols.max() < output.shape[1]
