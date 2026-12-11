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


def test_padding_gives_the_training_aspect():
    assert lmc.pad_to_aspect(375, 1242, 590 / 1640) == round(1242 * 590 / 1640) - 375          # CULane
    assert lmc.pad_to_aspect(375, 1242, 1440 / 2560) == round(1242 * 1440 / 2560) - 375        # CurveLanes
    assert lmc.pad_to_aspect(800, 1000, 590 / 1640) == 0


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


def _empty_pred(torch, grid_row, cls_row, grid_col, cls_col, lanes):
    pred = {"loc_row": torch.full((1, grid_row, cls_row, lanes), -10.0),
            "exist_row": torch.zeros((1, 2, cls_row, lanes)),
            "loc_col": torch.full((1, grid_col, cls_col, lanes), -10.0),
            "exist_col": torch.zeros((1, 2, cls_col, lanes))}
    pred["exist_row"][0, 0] = 1.0                                  # every lane absent ...
    pred["exist_col"][0, 0] = 1.0
    return pred


def test_curvelanes_decoding_joins_row_and_column_points_by_a_curve_fit():
    torch = pytest.importorskip("torch")
    grid_row, cls_row, grid_col, cls_col = 100, 12, 50, 8
    pred = _empty_pred(torch, grid_row, cls_row, grid_col, cls_col, 10)
    pred["loc_row"][0, 40, :, 3] = 10.0                            # lane 3: x at grid cell 40 on every row anchor
    pred["exist_row"][0, 1, :, 3] = 2.0
    pred["loc_col"][0, 20, :, 5] = 10.0                            # lane 5: y at grid cell 20 on every column anchor
    pred["exist_col"][0, 1, :, 5] = 2.0
    row_anchor, col_anchor = np.linspace(0.4, 1, cls_row), np.linspace(0, 1, cls_col)
    lanes = lmc.pred2coords_curvelanes(pred, row_anchor, col_anchor, width=990, height=500)
    assert len(lanes) == 2
    xs, ys = np.array(lanes[0]).T                                  # a vertical line: x(y), 41 points
    assert len(xs) == 41 and np.allclose(xs, 40.5 / 99 * 990, atol=0.5)
    assert ys.min() == pytest.approx(0.4 * 500) and ys.max() == pytest.approx(500)
    xs, ys = np.array(lanes[1]).T                                  # a horizontal line: y(x), 36 points
    assert len(xs) == 36 and np.allclose(ys, 20.5 / 49 * 500, atol=0.5)


def test_fit_lane_follows_a_curve():
    x = np.linspace(100, 600, 30)
    y = 0.001 * (x - 350) ** 2 + 200
    px, py = np.array(lmc.fit_lane(list(zip(x, y)))).T
    assert len(px) == 36 and np.allclose(py, 0.001 * (px - 350) ** 2 + 200, atol=1e-6)


def test_lines_are_drawn_at_their_physical_width():
    cam = camera()
    d = lmc.row_distance(cam, cam.height)
    fx = float(cam.K[0, 0])
    rows = np.flatnonzero(np.isfinite(d))
    m = lmc.lines_score([[(700.0, float(rows[0])), (700.0, float(rows[-1]))]], (cam.height, cam.width), d, fx)
    for r in (rows[5], rows[-5]):                                  # far and near
        assert abs(m[r].sum() - max(fx * lmc.LINE_WIDTH_M / d[r], lmc.MIN_LINE_PX)) <= 1.5
    assert m[:rows[0]].sum() == 0 and m[:, :650].sum() == 0


def test_row_centres_thin_each_run_to_its_middle():
    m = np.zeros((3, 10), bool)
    m[0, 2:5], m[0, 7], m[2, 0:4] = True, True, True
    c = lmc.row_centres(m)
    assert np.flatnonzero(c[0]).tolist() == [3, 7] and not c[1].any()
    assert np.flatnonzero(c[2]).tolist() == [1, 2]                 # an even run keeps both middle cells


def test_alignment_measures_a_sideways_offset():
    xs, ys = LANE_GRID.center_grid()
    paint = np.zeros(LANE_GRID.shape, np.float32)
    paint[(np.abs(ys - 1.0625) < 0.07) & (xs >= 8) & (xs < 30)] = 1.0      # the LiDAR line, one cell wide
    cam = (np.abs(ys - 1.3125) < 0.07) & (xs >= 8) & (xs < 30)             # the camera's, 0.25 m to the left
    seen = np.ones(LANE_GRID.shape, bool)
    s = lmc.alignment_stats(*lmc.alignment(cam, seen, paint)["10-20m"])
    assert s["lidar_line_cells"] == 80 and s["missed"] == 0.0 and s["within_25cm"] == 1.0
    assert s["median_offset_m"] == pytest.approx(0.25) and s["best_shift_m"] == pytest.approx(0.25)
    assert s["lined_up_at_0"] == 0.0 and s["lined_up_at_best"] == 1.0
    same = lmc.alignment_stats(*lmc.alignment(np.roll(cam, -2, axis=1), seen, paint)["10-20m"])
    assert same["best_shift_m"] == 0.0 and same["lined_up_at_0"] == 1.0        # aligned: no shift, even with ties
    none = lmc.alignment_stats(*lmc.alignment(np.zeros_like(cam), seen, paint)["10-20m"])
    assert none["missed"] == 1.0 and none["median_offset_m"] is None
    assert lmc.alignment_stats(np.zeros(0), np.zeros(0)) is None


def test_ground_lookup_agrees_with_the_forward_projection():
    cam = camera()
    xs, ys = LANE_GRID.center_grid()
    z_lane = lmc.GROUND_Z + 0.01 * xs                              # a 1 % grade
    top = 260
    ix, iy, ok = lmc.ground_lookup(cam, top, z_lane)
    assert ok.sum() > 1000
    v, u = np.mgrid[top:cam.height, 0:cam.width]
    cx, cy, cz = xs[ix[ok], iy[ok]], ys[ix[ok], iy[ok]], z_lane[ix[ok], iy[ok]]
    half = LANE_GRID.res / 2
    corners = [lmc.project(np.column_stack([cx + sx * half, cy + sy * half, cz]), cam)[0]
               for sx in (-1, 1) for sy in (-1, 1)]
    lo, hi = np.min(corners, axis=0), np.max(corners, axis=0)      # the found cell's box in the image
    inside = ((u[ok] >= lo[:, 0] - 1) & (u[ok] <= hi[:, 0] + 1) & (v[ok] >= lo[:, 1] - 1) & (v[ok] <= hi[:, 1] + 1))
    assert inside.all()


def test_road_returns_are_normalised_per_ring():
    from ocgf.geometry.bev_grid import BEVGrid
    grid = BEVGrid()
    z_g = np.full(grid.shape, lmc.GROUND_Z, np.float32)
    rng = np.random.default_rng(0)
    xy = np.column_stack([rng.uniform(5, 40, 61), rng.uniform(-5, 5, 61)])
    road = np.column_stack([xy, np.full(61, lmc.GROUND_Z), np.r_[np.full(30, 0.2), np.full(30, 0.4), 0.8],
                            np.r_[np.zeros(30), np.ones(31)]])
    above = road[:5].copy()
    above[:, 2] += 1.0                                             # not road
    near = road[:2].copy()
    near[:, 0] = 2.0                                               # closer than 3 m
    xyz, ratio = lmc.road_returns(np.vstack([road, above, near]), z_g, grid)
    assert len(xyz) == 61
    assert np.allclose(ratio[:60], 1.0) and ratio[60] == pytest.approx(2.0)


LINES_Y = (5.3125, 1.8125, -1.6875, -5.1875)                      # lane lines 3.5 m apart, on lane-grid cell centres


def _turn(x, y, deg):
    a = np.radians(deg)
    return np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y


def _render(cam, deg=0.0, z=lmc.GROUND_Z):
    """Image score map of the four lines (6-50 m), turned by deg about the LiDAR origin, on a flat road at height z."""
    from scipy.ndimage import binary_dilation
    score = np.zeros((cam.height, cam.width), bool)
    for y0 in LINES_Y:
        x, y = _turn(np.arange(6.0, 50.0, 0.01), np.full(4400, y0), deg)
        uv, _, ok = lmc.project(np.column_stack([x, y, np.full_like(x, z)]), cam)
        score[np.round(uv[ok, 1]).astype(int), np.round(uv[ok, 0]).astype(int)] = True
    return binary_dilation(score, iterations=1).astype(np.float32)


def _lifted_y(cam, score, x_lo, x_hi, y_lo, y_hi, **kw):
    cells, _ = lmc.sample_cells(score, lmc.cell_pixels(np.full(LANE_GRID.shape, lmc.GROUND_Z), cam, **kw), 0.5)
    xs, ys = LANE_GRID.center_grid()
    c = lmc.row_centres(cells) & (xs >= x_lo) & (xs < x_hi) & (ys >= y_lo) & (ys < y_hi)
    return float(np.median(ys[c]))


def test_cell_pixels_turns_and_lifts_the_camera_map():
    cam = camera()
    score = _render(cam)
    assert _lifted_y(cam, score, 38, 42, -2.5, -1) == pytest.approx(-1.6875, abs=0.13)
    turned = _lifted_y(cam, score, 38, 42, -2.5, 0, yaw_deg=0.5)   # turned left: + 40 m * tan(0.5 deg)
    assert turned == pytest.approx(-1.6875 + 40 * np.tan(np.radians(0.5)), abs=0.13)
    h = -0.3 - lmc.GROUND_Z                                        # the test camera's height above the road
    lifted = _lifted_y(cam, score, 38, 42, -7, -4, dz=0.1)         # lifted 0.1 m: lines move towards the camera
    assert lifted == pytest.approx(0.05 + (h - 0.1) / h * (-5.1875 - 0.05), abs=0.13)


def test_scan_paint_keeps_this_scans_bright_road_returns():
    from ocgf.geometry.bev_grid import BEVGrid
    z_g = np.full(BEVGrid().shape, lmc.GROUND_Z, np.float32)
    rng = np.random.default_rng(1)
    dark = np.column_stack([rng.uniform(5, 30, 500), rng.uniform(-6, 6, 500), np.full(500, lmc.GROUND_Z),
                            np.full(500, 0.2), np.zeros(500)])
    bright = np.column_stack([np.arange(6.0, 30.0, 0.5), np.full(48, -1.75), np.full(48, lmc.GROUND_Z),
                              np.full(48, 0.5), np.zeros(48)])
    m = lmc.scan_paint(np.vstack([dark, bright]), z_g)
    xs, ys = LANE_GRID.center_grid()
    assert m.sum() == 38                                           # 6 ... 24.5 m: the scan reference stops at 25 m
    assert np.all(np.abs(ys[m] + 1.75) < 0.07) and xs[m].max() < 25


def _scene(cam, camera_deg=0.0, teacher_deg=0.0, ground=lmc.GROUND_Z):
    """One frame for the diagnosis: the camera sees the lines turned by camera_deg on a road at height `ground` (the
    lifting assumes GROUND_Z); the teacher's paint is turned by teacher_deg; this scan sees the true lines."""
    from ocgf.geometry.bev_grid import BEVGrid
    paint = np.zeros(LANE_GRID.shape, np.float32)
    for y0 in LINES_Y:
        x, y = _turn(np.arange(6.0, 50.0, 0.01), np.full(4400, y0), teacher_deg)
        ok = LANE_GRID.inside(x, y)
        paint[LANE_GRID.index(x[ok], y[ok])] = 1.0
    rng = np.random.default_rng(2)
    dark = np.column_stack([rng.uniform(5, 25, 3000), rng.uniform(-8, 8, 3000), np.full(3000, ground),
                            np.full(3000, 0.2), np.zeros(3000)])
    lines = [np.column_stack([np.arange(5.0, 25.0, 0.05), y0 + rng.uniform(-0.05, 0.05, 400), np.full(400, ground),
                              np.full(400, 0.6), np.zeros(400)]) for y0 in LINES_Y]
    scan = lmc.scan_paint(np.vstack([dark] + lines), np.full(BEVGrid().shape, ground, np.float32))
    z_lane = np.full(LANE_GRID.shape, lmc.GROUND_Z)
    seen = lmc.cell_pixels(z_lane, cam)[2].reshape(LANE_GRID.shape)
    diag = lmc.diagnose_frame({"ufld_curvelanes": _render(cam, camera_deg, ground)}, {"ufld_curvelanes": 0.5}, paint,
                              scan, z_lane, cam, seen)
    return lmc.diagnosis_summary([diag])


def test_diagnosis_blames_a_turned_camera():
    s = _scene(camera(), camera_deg=0.5)
    turn = s["yaw_search_deg"]["ufld_curvelanes"]
    assert turn["teacher"]["best"] == pytest.approx(-0.5, abs=0.15)       # turn the camera map back to the right
    assert turn["scan"]["best"] == pytest.approx(-0.5, abs=0.3)          # ... against the scan too
    assert turn["teacher"]["closeness_at_best"] > turn["teacher"]["closeness_at_0"] + 0.3
    assert s["teacher_vs_scan"]["10-20m"]["median_offset_m"] == 0.0       # the teacher sits on the scan's paint
    sides = s["sides_vs_teacher"]["ufld_curvelanes"]["30-50m"]
    assert sides["left"]["median_offset_m"] > 0 and sides["right"]["median_offset_m"] > 0   # same sign: a turn


def test_diagnosis_blames_a_turned_teacher():
    s = _scene(camera(), teacher_deg=-0.5)
    turn = s["yaw_search_deg"]["ufld_curvelanes"]
    assert turn["teacher"]["best"] == pytest.approx(-0.5, abs=0.15)       # the camera only matches the teacher turned
    assert turn["scan"]["best"] == pytest.approx(0.0, abs=0.15)          # ... but matches the scan as it is
    assert s["teacher_vs_scan"]["20-25m"]["median_offset_m"] < -0.1      # the teacher is off the scan's paint
    assert s["camera_vs_scan"]["ufld_curvelanes"]["20-25m"]["median_offset_m"] == 0.0   # the camera is on it


def test_diagnosis_finds_nothing_when_everything_lines_up():
    s = _scene(camera())
    for kind in ("yaw_search_deg", "height_search_m"):
        for ref in ("teacher", "scan"):
            assert s[kind]["ufld_curvelanes"][ref]["best"] == 0.0
    assert all(v["median_offset_m"] == 0.0 for v in s["teacher_vs_scan"].values())


def test_diagnosis_blames_the_lifting_height():
    s = _scene(camera(), ground=lmc.GROUND_Z - 0.1)                       # the road lies 0.1 m below the lifting height
    height = s["height_search_m"]["ufld_curvelanes"]
    assert height["teacher"]["best"] == pytest.approx(-0.1, abs=0.051)
    assert height["scan"]["best"] == pytest.approx(-0.1, abs=0.051)
    sides = s["sides_vs_teacher"]["ufld_curvelanes"]["30-50m"]
    assert sides["left"]["median_offset_m"] < 0 < sides["right"]["median_offset_m"]   # pulled towards the centre
    assert s["yaw_search_deg"]["ufld_curvelanes"]["teacher"]["best"] == pytest.approx(0.0, abs=0.15)


def test_tiles_cover_the_width_and_the_referee_starts_at_60_m():
    assert lmc.tile_starts(1242, 640) == [0, 301, 602]
    assert lmc.tile_starts(600, 640) == [0]
    starts = lmc.tile_starts(2000, 640)
    assert starts[0] == 0 and starts[-1] == 2000 - 640 and max(np.diff(starts)) <= 320
    cam = camera()
    d = lmc.row_distance(cam, cam.height)
    top = lmc.referee_top(d)
    assert d[top] <= lmc.REFEREE_RANGE_M and not d[top - 1] <= lmc.REFEREE_RANGE_M
