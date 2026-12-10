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


def test_row_distance_grows_towards_the_horizon():
    cam = camera()
    d = lmc.row_distance(cam, cam.height)
    rows = np.flatnonzero(np.isfinite(d))
    assert len(rows) > 10 and np.all(np.diff(d[rows]) < 0)       # lower rows are nearer
    assert np.isnan(d[0])                                          # sky: no road distance


def test_one_line_of_the_expected_width_counts_as_one_line():
    cam = camera()
    d = lmc.row_distance(cam, cam.height)
    rows = lmc.band_rows(cam, cam.height)
    fx = float(cam.K[0, 0])
    mask = np.zeros((cam.height, cam.width), bool)
    for r in np.flatnonzero(np.isfinite(d)):
        width = max(int(round(fx * lmc.LINE_WIDTH_M / d[r])), 1)
        mask[r, 100:100 + width] = True
    eq = lmc.lines_equivalent(mask, d, fx, rows)
    assert all(v == pytest.approx(1.0, abs=0.35) for v in eq.values() if v is not None)
    mask[:, 300:900] = True                                        # a wide band reads as many lines
    assert lmc.lines_equivalent(mask, d, fx, rows)["10-20m"] > 5


def test_fusion_preview_sorts_cells_into_agree_gain_conflict_and_lidar_only():
    cam = camera()
    xs, ys = LANE_GRID.center_grid()
    z = np.full(LANE_GRID.shape, lmc.GROUND_Z)
    line = (np.abs(ys - 0.0625) < 0.07) & (xs >= 8) & (xs < 30)    # one cell-wide line straight ahead
    score = np.zeros((cam.height, cam.width), np.float32)
    uv, _, ok = lmc.project(np.column_stack([xs[line], ys[line], z[line]]), cam)
    score[np.round(uv[ok, 1]).astype(int), np.round(uv[ok, 0]).astype(int)] = 1.0
    paint = np.full(LANE_GRID.shape, np.nan, np.float32)
    paint[(xs >= 8) & (xs < 12)] = 0.0
    paint[line & (xs < 12)] = 1.0                                  # 8-12 m: LiDAR sees the same line
    paint[(xs >= 12) & (xs < 16)] = 0.0                            # 12-16 m: LiDAR says clear asphalt
    side = (np.abs(ys - 3.0) < 0.07) & (xs >= 8) & (xs < 12)
    paint[side] = 1.0                                              # a line only the LiDAR has
    out, stats = lmc.fusion_preview(score, paint, z, cam, 0.5, tol_cells=1)
    assert (out[line & (xs < 12)] == 0).all()                      # agree
    assert (out[line & (xs >= 12.2) & (xs < 16)] == 2).all()       # conflict (12.06 m is within the 1-cell tolerance)
    assert (out[line & (xs >= 16) & (xs < 30)] == 1).all()         # camera only: LiDAR ignored there
    assert (out[side] == 3).all()                                  # LiDAR only
    assert stats["10-20m"]["conflict"] > 0 and stats["20-30m"]["camera_only"] == 1.0
