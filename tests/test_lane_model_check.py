"""The lane-model check's helpers (no model weights): frame picking, distance bands in image rows, CULane padding,
coverage counts and the UFLD v2 decoding."""
import sys
from pathlib import Path

import numpy as np
import pytest

from ocgf.datasets.lane_inputs import LANE_GRID

from geometry_fixtures import camera

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import lane_model_check as lmc  # noqa: E402


def test_frames_are_spread_over_the_drive():
    assert lmc.pick_frames(range(100), 5) == [0, 25, 50, 74, 99]
    assert lmc.pick_frames([3, 1, 2], 10) == [1, 2, 3]


def test_far_bands_lie_higher_in_the_image():
    cam = camera()
    rows = lmc.band_rows(cam, cam.height)
    assert all(top <= bottom for top, bottom in rows)
    tops = [top for top, _ in rows]
    assert tops == sorted(tops, reverse=True)                     # farther bands sit closer to the horizon
    assert rows[0][1] - rows[0][0] > rows[-1][1] - rows[-1][0]    # and cover fewer rows


def test_padding_gives_culane_aspect():
    assert lmc.pad_for_culane(375, 1242) == round(1242 * 590 / 1640) - 375
    assert lmc.pad_for_culane(800, 1000) == 0


def test_teacher_coverage_counts_paint_no_paint_and_ignored_by_band():
    xs, _ = LANE_GRID.center_grid()
    paint = np.full(LANE_GRID.shape, np.nan, np.float32)
    paint[(xs >= 5) & (xs < 10)] = 0.0
    paint[(xs >= 5) & (xs < 10) & (np.arange(LANE_GRID.shape[1]) < 32)[None, :]] = 1.0
    cov = lmc.teacher_coverage(paint)
    assert cov["5-10m"]["paint"] == pytest.approx(0.1) and cov["5-10m"]["no_paint"] == pytest.approx(0.9)
    assert cov["30-50m"] == {"paint": 0.0, "no_paint": 0.0, "ignored": 1.0}


def test_row_coverage_and_lane_points():
    rows = [(80, 100), (60, 80), (50, 60), (40, 50)]
    mask = lmc.lanes_mask([[(10.0, 90.0), (12.0, 70.0)], [(400.0, 95.0)]], (120, 300))
    cov = lmc.row_coverage(mask, rows)
    assert cov["5-10m"] == pytest.approx(0.05) and cov["10-20m"] == pytest.approx(0.05) and cov["30-50m"] == 0.0


def test_ufld_decoding_puts_points_where_the_anchors_say():
    torch = pytest.importorskip("torch")
    grid_row, cls_row, grid_col, cls_col, lanes = 100, 10, 50, 8, 4
    pred = {"loc_row": torch.full((1, grid_row, cls_row, lanes), -10.0),
            "exist_row": torch.zeros((1, 2, cls_row, lanes)),
            "loc_col": torch.full((1, grid_col, cls_col, lanes), -10.0),
            "exist_col": torch.zeros((1, 2, cls_col, lanes))}
    pred["loc_row"][0, 40, :, 1] = 10.0                           # lane 1 at grid cell 40 on every row anchor
    pred["exist_row"][0, 1, :, 1] = 1.0                           # ... and present on all of them
    pred["exist_row"][0, 0, :, [0, 2, 3]] = 1.0                   # the others absent
    pred["exist_col"][0, 0] = 1.0
    row_anchor = np.linspace(0.42, 1, cls_row)
    lanes_out = lmc.pred2coords(pred, row_anchor, np.linspace(0, 1, cls_col), width=990, height=500)
    assert len(lanes_out) == 1 and len(lanes_out[0]) == cls_row
    xs = [p[0] for p in lanes_out[0]]
    assert all(abs(x - 40.5 / 99 * 990) < 1.0 for x in xs)
    assert [p[1] for p in lanes_out[0]] == pytest.approx(list(row_anchor * 500))
