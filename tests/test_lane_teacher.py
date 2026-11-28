"""The lane teacher on a synthetic drive: a straight road with a solid line 1.75 m to the right and a dashed line 1.75 m
to the left (3 m paint, 6 m gap), rings with different laser gains, the car moving 1 m per scan. Paint is found where
the lines are, the direction runs along them, the ego lane spans them across the dash gaps, unobserved cells stay
unknown, and the drive's end has no ego lane. Noisy asphalt without markings gives no paint (a plain top-hat on the
cell means did, on drive 0000), and a faint line is paint or ignored, never confidently "no paint". A street with
only a centre line gets its ego lane from the kerb or the parked cars on the other side (not from passing traffic), and
an unmarked street with kerbs gets none."""
import numpy as np
import pytest

from ocgf.teachers.lane.config import LaneConfig
from ocgf.teachers.lane.ego_lane import KERB, OBSTACLE, PAINT
from ocgf.teachers.lane.label import LANE_GRID, LaneTeacher, frame_stats, load_result, save_result

N_FRAMES, STEP, HEIGHT = 140, 1.0, 1.73
LINE_Y, LINE_HALF_WIDTH = 1.75, 0.06


def is_paint(xw, yw):
    solid = np.abs(yw + LINE_Y) < LINE_HALF_WIDTH
    dashed = (np.abs(yw - LINE_Y) < LINE_HALF_WIDTH) & (np.mod(xw, 9.0) < 3.0)
    return solid | dashed


class FakeDrive:
    """A flat road along world +x; the LiDAR 1.73 m above it, heading +x, STEP metres further at every frame."""

    def __init__(self, n=N_FRAMES, paint=0.65, noise=0.01):
        self.n, self.paint, self.noise = n, paint, noise
        self.T_pose_lidar = np.eye(4)
        rng = np.random.default_rng(0)
        self.ranges = np.linspace(3.5, 15.0, 40)
        self.gain = rng.uniform(0.7, 1.3, len(self.ranges))         # each laser has its own intensity gain

    def posed_frames(self):
        return np.arange(self.n)

    def scan_frames(self):
        return list(range(self.n))

    def T_world_lidar(self, f):
        T = np.eye(4)
        T[:3, 3] = (f * STEP, 0.0, HEIGHT)
        return T

    def points(self, f):
        rng = np.random.default_rng(1000 + f)
        az = np.radians(np.arange(-180, 180, 0.25))
        rows = []
        for ring, (r, g) in enumerate(zip(self.ranges, self.gain)):
            rr = r + rng.uniform(-0.3, 0.3)                          # pitch and bumps move each ring a little
            x, y = rr * np.cos(az), rr * np.sin(az)
            inten = g * np.where(self.paint_at(x + f * STEP, y), self.paint, 0.3) + rng.normal(0, self.noise, len(az))
            z = -HEIGHT + self.ground_at(x + f * STEP, y) + rng.normal(0, 0.01, len(az))
            rows.append(np.column_stack([x, y, z, inten, np.full_like(x, ring)]))
        return np.concatenate(rows + self.objects(f))

    def paint_at(self, xw, yw):
        return is_paint(xw, yw)

    def ground_at(self, xw, yw):
        return np.zeros_like(xw)

    def objects(self, f) -> list:
        return []


def box_face(x0, x1, y0, y1, z0=0.3, z1=1.4, step=0.1):
    """Points [N, 5] on a vertical face from (x0, y0) to (x1, y1), z0 to z1 above the road (LiDAR frame, ring 0)."""
    n = max(2, int(np.hypot(x1 - x0, y1 - y0) / step))
    t, z = np.meshgrid(np.linspace(0, 1, n), np.arange(z0, z1, step))
    x, y = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    return np.column_stack([x.ravel(), y.ravel(), z.ravel() - HEIGHT, np.full(x.size, 0.3), np.zeros(x.size)])


class FakeStreet(FakeDrive):
    """A street with only the dashed line 1.75 m to the left (or none), kerbs (0.12 m up) at the given lateral
    positions, and with cars=True parked cars standing on the road from y = -1.9 m outward (4.5 m long, 3.5 m apart)
    plus a car driving 15 m ahead in the ego lane at the ego's speed."""

    def __init__(self, kerbs=(-1.75,), centre_line=True, cars=False, **kw):
        super().__init__(**kw)
        self.gain[:] = 1.0
        self.kerbs, self.centre_line, self.cars = kerbs, centre_line, cars

    def paint_at(self, xw, yw):
        if not self.centre_line:
            return np.zeros_like(xw, bool)
        return (np.abs(yw - LINE_Y) < LINE_HALF_WIDTH) & (np.mod(xw, 9.0) < 3.0)

    def ground_at(self, xw, yw):
        z = np.zeros_like(xw)
        for k in self.kerbs:                                  # outward of each kerb, the pavement is 0.12 m higher
            z = np.where((yw < k) if k < 0 else (yw > k), 0.12, z)
        return z

    def objects(self, f):
        if not self.cars:
            return []
        out = []
        for xw in np.arange(-20.0, self.n * STEP + 90.0, 8.0):  # parked: the face towards the road, at y = -1.9
            x0 = xw - f * STEP
            if -5 < x0 < 25:
                out.append(box_face(x0, x0 + 4.5, -1.9, -1.9))
        out.append(box_face(15.0, 15.0, -0.9, 0.9))            # the rear of a car driving ahead, moving with the ego
        return out


@pytest.fixture(scope="module")
def teacher():
    return LaneTeacher(FakeDrive(), LaneConfig())


@pytest.fixture(scope="module")
def result(teacher):
    return teacher.label_frame(30)


def lane_cells(y, grid=LANE_GRID):
    """Lane-grid column indices whose centres lie within half a cell of y."""
    _, ys = grid.centers()
    return np.flatnonzero(np.abs(ys - y) <= grid.res / 2 + 1e-9)


def rows(x0, x1, grid):
    xs, _ = grid.centers()
    return np.flatnonzero((xs >= x0) & (xs < x1))


def test_neighbours_cover_the_window_at_most_one_per_step(teacher):
    nbrs = teacher.neighbours(30)
    cfg = teacher.cfg
    assert 30 in nbrs and min(nbrs) == 30 - int(cfg.window_back) and max(nbrs) == 30 + int(cfg.window_ahead)
    assert np.all(np.diff(nbrs) * STEP >= cfg.neighbour_step)
    with pytest.raises(KeyError):
        teacher.neighbours(N_FRAMES + 5)


def test_paint_is_found_on_the_solid_line_and_not_between_the_lines(result):
    paint, x = result["paint"], rows(5, 40, LANE_GRID)
    assert result["status"] == "ok"
    solid = paint[np.ix_(x, lane_cells(-LINE_Y))].max(1)
    middle = paint[np.ix_(x, lane_cells(0.0))].max(1)
    assert np.median(solid) > 0.8 and np.nanmax(middle) < 0.05


def test_the_dashes_are_paint_and_their_gaps_are_not(result):
    paint, (xs, _) = result["paint"], LANE_GRID.centers()
    left = paint[:, lane_cells(LINE_Y)].max(1)
    world_x = xs + 30 * STEP
    on = (xs > 5) & (xs < 40) & (np.mod(world_x, 9.0) > 0.5) & (np.mod(world_x, 9.0) < 2.5)
    gap = (xs > 5) & (xs < 40) & (np.mod(world_x, 9.0) > 4.0) & (np.mod(world_x, 9.0) < 8.0)
    assert np.median(left[on]) > 0.8 and np.nanmax(left[gap]) < 0.05


def test_the_direction_runs_along_the_lines(result):
    d = result["direction"]
    on = np.isfinite(d[0])
    assert on.sum() > 500 and np.mean(d[0][on]) > 0.9 and np.abs(np.mean(d[1][on])) < 0.1


def test_the_ego_lane_spans_the_two_lines_across_the_dash_gaps(result, teacher):
    from ocgf.geometry.bev_grid import BEVGrid
    grid, ego = BEVGrid(), result["ego_lane"]
    x = rows(3, 40, grid)
    assert result["ego_status"] == "ok"
    assert np.nanmin(ego[np.ix_(x, lane_cells(0.0, grid))]) > 0.9            # continuous, dash gaps bridged
    assert np.nanmax(ego[np.ix_(x, lane_cells(2.625, grid))]) < 0.1          # beyond the left line
    assert np.nanmax(ego[np.ix_(x, lane_cells(-2.625, grid))]) < 0.1         # beyond the right line
    good = np.isfinite(result["slices"][:, 3:5]).all(1)
    width = result["slices"][good, 3:5].sum(1)
    assert good.mean() > 0.8 and np.all(np.abs(width - 2 * LINE_Y) < 0.2)


def test_cells_no_scan_reached_stay_unknown(result):
    paint = result["paint"]
    assert np.isnan(paint[:, lane_cells(18.0)]).all() and np.isnan(paint[:, lane_cells(-18.0)]).all()
    assert np.isfinite(paint[:, lane_cells(0.0)][rows(5, 40, LANE_GRID)]).all()


def test_the_drives_end_has_paint_but_no_ego_lane(teacher):
    r = teacher.label_frame(N_FRAMES - 10)
    assert r["status"] == "ok" and r["ego_status"] == "no_path" and np.isnan(r["ego_lane"]).all()
    assert (np.nan_to_num(r["paint"]) > 0.8).any()


def test_results_round_trip_through_the_file(result, tmp_path):
    save_result(tmp_path / "f.npz", result)
    back = load_result(tmp_path / "f.npz")
    assert back["status"] == "ok" and back["ego_status"] == "ok"
    assert back["paint"].shape == LANE_GRID.shape and back["ego_lane"].shape == (200, 160)
    assert np.array_equal(np.isnan(back["paint"]), np.isnan(result["paint"]))
    assert np.nanmax(np.abs(back["paint"].astype(np.float32) - result["paint"])) < 1e-3
    stats = frame_stats(result)
    assert stats["ego_cells"] > 100 and 0 < stats["paint"] < 0.2 and stats["slices_with_lane"] > 0.8


def test_noisy_asphalt_without_markings_gives_no_paint_and_no_lane():
    r = LaneTeacher(FakeDrive(paint=0.3, noise=0.05), LaneConfig()).label_frame(30)
    known = np.isfinite(r["paint"])
    assert known.mean() > 0.3 and (r["paint"][known] > 0.5).mean() < 0.001
    assert r["ego_status"] == "no_lines"


def test_a_faint_line_is_paint_or_ignored_never_plain_road():
    r = LaneTeacher(FakeDrive(paint=0.345, noise=0.03), LaneConfig()).label_frame(30)
    on_line = r["paint"][np.ix_(rows(5, 40, LANE_GRID), lane_cells(-LINE_Y))]
    middle = r["paint"][np.ix_(rows(5, 40, LANE_GRID), lane_cells(0.0))]
    assert ((on_line >= 0.5) | np.isnan(on_line)).all()                  # paint or ignored, never plain road
    assert np.isfinite(middle).mean() > 0.9 and np.nanmax(middle) < 0.5


def _lane_on_street(street, frame=30):
    r = LaneTeacher(street, LaneConfig()).label_frame(frame)
    s = r["slices"]
    on_grid = (s[:, 0] >= 0) & (s[:, 0] < 50)
    good = on_grid & np.isfinite(s[:, 3:5]).all(1)
    return r, s, on_grid, good


def test_a_centre_line_and_a_kerb_make_an_ego_lane():
    from ocgf.geometry.bev_grid import BEVGrid
    r, s, on_grid, good = _lane_on_street(FakeStreet(kerbs=(-1.75,)))
    assert r["ego_status"] == "ok" and good.sum() > 0.8 * on_grid.sum()
    assert (s[good, 5] == PAINT).mean() > 0.95 and (s[good, 6] == KERB).mean() > 0.8
    assert np.all(np.abs(s[good, 3:5].sum(1) - 3.5) < 0.35)
    ego = r["ego_lane"][np.ix_(rows(3, 40, BEVGrid()), lane_cells(0.0, BEVGrid()))]
    assert np.nanmin(ego) > 0.9


def test_parked_cars_bound_the_lane_and_passing_traffic_does_not():
    from ocgf.geometry.bev_grid import BEVGrid
    r, s, on_grid, good = _lane_on_street(FakeStreet(kerbs=(-3.9,), cars=True))
    assert r["ego_status"] == "ok" and good.sum() > 0.8 * on_grid.sum()
    assert (s[good, 6] == OBSTACLE).mean() > 0.5                      # the gaps between cars are bridged
    assert np.median(s[good, 4]) == pytest.approx(1.9, abs=0.15)
    ego = r["ego_lane"][np.ix_(rows(3, 40, BEVGrid()), lane_cells(0.0, BEVGrid()))]
    assert np.nanmin(ego) > 0.9                                       # the car ahead at x = 15 m is not an edge


def test_an_unmarked_street_with_kerbs_gets_no_lane():
    r, *_ = _lane_on_street(FakeStreet(kerbs=(1.75, -1.75), centre_line=False))
    assert r["ego_status"] == "no_lines" and np.isnan(r["ego_lane"]).all()


class ShortLines(FakeDrive):
    """Both lines painted only over `length` metres of road (world x from 40 m), like the two ends of a crossing
    marking: drive 0000, frame 7403, got a 1 m ego lane from such marks."""

    def __init__(self, length=1.2, **kw):
        super().__init__(**kw)
        self.length = length

    def paint_at(self, xw, yw):
        lines = (np.abs(yw + LINE_Y) < LINE_HALF_WIDTH) | (np.abs(yw - LINE_Y) < LINE_HALF_WIDTH)
        return lines & (xw >= 40.0) & (xw < 40.0 + self.length)


def test_a_stretch_of_lane_shorter_than_min_lane_length_is_dropped():
    from dataclasses import replace
    stub = LaneTeacher(ShortLines(), replace(LaneConfig(), min_lane_length=0.0)).label_frame(30)
    assert stub["ego_status"] == "ok"                                 # without the rule: a lane about 1 m long
    r = LaneTeacher(ShortLines(), LaneConfig()).label_frame(30)
    assert r["ego_status"] == "no_lines" and np.isnan(r["ego_lane"]).all()
    assert (np.nan_to_num(r["paint"]) > 0.8).any()                    # the marks themselves stay paint
    long = LaneTeacher(ShortLines(length=8.0), LaneConfig()).label_frame(30)
    assert long["ego_status"] == "ok"


def test_drop_short_runs_keeps_runs_of_at_least_min_len():
    from ocgf.teachers.lane.ego_lane import drop_short_runs
    m = np.array([1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1], bool)
    assert drop_short_runs(m, 3).astype(int).tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1]
    assert drop_short_runs(m, 1).tolist() == m.tolist() and not drop_short_runs(m, 5).any()
