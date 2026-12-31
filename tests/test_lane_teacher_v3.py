"""Lane teacher v3 (branch lanes/ego-lane-1): "no lane" ego targets where the LiDAR and the camera agree that there is
no marking along the car's path.

On the ego-lane step directly (a straight path along x): a marked road is labelled exactly as before; an unmarked road
that both sensors observe becomes not ego lane over its road span; one sensor's marking (a camera line, or LiDAR paint
or faint paint) keeps a slice unknown, and so do a stretch shorter than no_lane_min_length, road the camera cannot see,
and a car on the path; parked cars end the road span. Through the whole teacher: v3 without camera lines is v1, an
unmarked street with kerbs gets no_marked_lane (v2: no_lines), and run_lane_teacher.py records the teacher version."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ocgf.geometry.bev_grid import BEVGrid
from ocgf.teachers.lane.config import LaneConfig
from ocgf.teachers.lane.ego_lane import ego_lane
from ocgf.teachers.lane.label import LaneTeacher, ego_status, frame_stats

REPO = Path(__file__).resolve().parents[1]
FINE = BEVGrid(-10.0, 60.0, -20.0, 20.0, 0.05)
EDGE = BEVGrid(-10.0, 60.0, -20.0, 20.0, 0.1)
GRID = BEVGrid()
V3 = LaneConfig(no_lane_targets=True)
FX, FY = FINE.center_grid()
GX, GY = GRID.center_grid()
LINE = 1.75


def lines_at(*ys, x0=-10.0, x1=60.0, half=0.06, xs=FX, ysg=FY):
    return np.logical_or.reduce([(np.abs(ysg - y) < half) & (xs >= x0) & (xs < x1) for y in ys])


def run(boundary=None, lidar_paint=None, band=None, visible=None, seen=None, obstacle=None, no_lane=True,
        cfg: LaneConfig = V3):
    """ego, slices for a straight path along x through the fine raster."""
    path = np.column_stack([np.arange(-10.0, 60.0, 0.5), np.zeros(140), np.zeros(140)])
    empty = np.zeros(FINE.shape, bool)
    boundary = empty if boundary is None else boundary
    edges = () if obstacle is None else (np.zeros(EDGE.shape), obstacle, EDGE)
    nl = None if not no_lane else {
        "lidar_paint": boundary if lidar_paint is None else lidar_paint,
        "camera_band": empty if band is None else band,
        "camera_visible": (FX >= 0) if visible is None else visible}
    return ego_lane(path, boundary, np.zeros(FINE.shape), np.ones(FINE.shape, bool) if seen is None else seen,
                    FINE, GRID, cfg, *edges, no_lane=nl)


def at(ego, x, y):
    ix, iy = GRID.index(np.array([x]), np.array([y]))
    return float(ego[ix[0], iy[0]])


# ---- the ego-lane step ------------------------------------------------------------------------------------------------

def test_a_marked_road_is_labelled_as_before():
    marked = lines_at(LINE, -LINE)
    ego2, s2 = run(boundary=marked, no_lane=False)
    ego3, s3 = run(boundary=marked, band=marked)
    assert s2.shape[1] == 7 and s3.shape[1] == 8 and not s3[:, 7].any()
    assert np.array_equal(ego2, ego3, equal_nan=True) and np.array_equal(s2, s3[:, :7], equal_nan=True)
    assert at(ego3, 20, 0) == 1.0 and ego_status(ego3, s3, True) == "ok"


def test_an_unmarked_road_both_sensors_observe_is_not_ego_lane():
    ego, s = run()
    assert s[:, 7].any() and ego_status(ego, s, True) == "no_marked_lane"
    near = (np.abs(GY) <= V3.max_offset - 0.25)
    assert np.all(ego[near] == 0.0)                                   # the road span: 0, never 1
    assert np.isnan(ego[np.abs(GY) > V3.max_offset + 0.25]).all()     # beyond it: unknown
    ego2, s2 = run(no_lane=False)                                     # v2 on the same road: everything unknown
    assert np.isnan(ego2).all() and ego_status(ego2, s2, False) == "no_lines"


def test_one_sensors_marking_keeps_the_road_unknown():
    camera_line = lines_at(LINE)
    ego, _ = run(band=camera_line)                                    # the camera sees a line the LiDAR missed
    assert np.isnan(ego).all()
    faint = lines_at(LINE)                                            # the LiDAR sees faint paint, the camera nothing
    ego, _ = run(lidar_paint=faint)
    assert np.isnan(ego).all()


def test_worn_paint_on_a_stretch_keeps_that_stretch_unknown():
    worn = lines_at(LINE, x0=20.0, x1=30.0)
    ego, _ = run(lidar_paint=worn)
    assert np.isnan(at(ego, 25, 0)) and at(ego, 40, 0) == 0.0 and at(ego, 10, 0) == 0.0


def test_a_short_no_line_stretch_stays_unknown():
    band = lines_at(LINE, x0=-10.0, x1=20.0) | lines_at(LINE, x0=26.0, x1=60.0)   # 6 m without a camera line
    ego, s = run(band=band)
    assert np.isnan(ego).all() and not s[:, 7].any()


def test_road_the_camera_cannot_see_stays_unknown():
    ego, _ = run(visible=FX >= 30.0)
    assert np.isnan(at(ego, 20, 0)) and at(ego, 40, 0) == 0.0
    ego, _ = run(seen=~((np.abs(FY) < 2.0) & (FX > 15) & (FX < 25)))  # LiDAR gap across the road
    assert np.isnan(at(ego, 20, 0)) and at(ego, 40, 0) == 0.0


def test_parked_cars_end_the_road_span_and_a_car_on_the_path_stays_unknown():
    cars = (EDGE.center_grid()[1] >= 2.5) & (EDGE.center_grid()[1] <= 4.5)
    behind = FY > 2.5                                                 # the LiDAR sees no road behind the parked cars
    ego, _ = run(seen=~behind, obstacle=cars)
    assert at(ego, 20, 2.0) == 0.0 and np.isnan(at(ego, 20, 3.0)) and at(ego, 20, -3.0) == 0.0
    ex, ey = EDGE.center_grid()
    ahead = (ex >= 20.0) & (ex < 24.0) & (np.abs(ey) <= 1.0)          # a car standing on the path
    ego, _ = run(obstacle=ahead)
    assert np.isnan(at(ego, 22, 0)) and at(ego, 10, 0) == 0.0 and at(ego, 40, 0) == 0.0


# ---- the whole teacher ------------------------------------------------------------------------------------------------

def test_v3_without_camera_lines_is_v1():
    from test_lane_teacher import FakeDrive
    a = LaneTeacher(FakeDrive(), LaneConfig()).label_frame(30)
    b = LaneTeacher(FakeDrive(), V3).label_frame(30)
    for key in ("paint", "direction", "ego_lane", "slices"):
        assert np.array_equal(a[key], b[key], equal_nan=True), key
    assert a["ego_status"] == b["ego_status"] == "ok" and "no_line_slices" not in frame_stats(b)


@pytest.fixture(scope="module")
def raw_camera(tmp_path_factory):
    from test_kitti_raw import make_drive
    from ocgf.geometry.calib import kitti_raw_camera
    return kitti_raw_camera(make_drive(tmp_path_factory.mktemp("v3cam"), frames=(), scans=()).parent)


def test_an_unmarked_street_gets_no_marked_lane(raw_camera):
    from test_lane_teacher import FakeStreet

    class Street(FakeStreet):
        camera = raw_camera

    no_lines = {"lines": [], "scores": []}
    v3 = LaneTeacher(Street(kerbs=(-3.0, 3.0), centre_line=False), V3).label_frame(30, no_lines)
    v2 = LaneTeacher(Street(kerbs=(-3.0, 3.0), centre_line=False), LaneConfig()).label_frame(30, no_lines)
    assert v2["ego_status"] == "no_lines" and np.isnan(v2["ego_lane"]).all()
    assert v3["ego_status"] == "no_marked_lane" and v3["slices"][:, 7].any()
    assert at(v3["ego_lane"], 20, 0) == 0.0 and np.isnan(at(v3["ego_lane"], 20, 6.0))   # beyond the kerb: unknown
    st = frame_stats(v3)
    assert st["no_line_slices"] > 0 and st["not_ego_cells"] > 0
    marked = LaneTeacher(Street(kerbs=(-3.0, 3.0), centre_line=True), V3).label_frame(30, no_lines)
    assert not (marked["ego_lane"] == 0.0)[np.abs(GY) < 1.0].any()    # a centre line: never "no lane" on the path


def test_run_lane_teacher_records_v3(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    import run_lane_teacher
    from test_kitti_raw import DRIVE, lane_drive
    from ocgf.teachers.lane.label import load_result
    from ocgf.utils.provenance import write_manifest
    lane_drive(tmp_path / "input")
    lines_dir = tmp_path / "camera" / DRIVE
    lines_dir.mkdir(parents=True)
    for f in (30, 31):
        (lines_dir / f"{f:010d}.json").write_text(json.dumps({"lines": [], "scores": []}))
    write_manifest(lines_dir / "manifest.json", teacher="lane_camera", sequence=DRIVE, model="test", config="test")
    common = ["--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE, "--frames", "30-31", "--all-frames",
              "--qa", "1", "--track-yaw-deg", "0", "--camera-lines", str(tmp_path / "camera")]
    for v in ("v2", "v3"):
        run_lane_teacher.main(common + ["--out", str(tmp_path / v), "--config",
                                        str(REPO / "configs" / "teachers" / f"lane_{v}.yaml")])
    m2, m3 = (json.loads((tmp_path / v / DRIVE / "manifest.json").read_text()) for v in ("v2", "v3"))
    assert m2["teacher_version"] == "v2" and m3["teacher_version"] == "v3" and "no_line_slices" in m3
    assert "no_marked_lane" in m3["ego_statuses"] and m3["config"]["no_lane_targets"] is True
    a, b = (load_result(tmp_path / v / DRIVE / "0000000030.npz") for v in ("v2", "v3"))
    assert b["slices"].shape[1] == 8 and np.array_equal(a["paint"], b["paint"], equal_nan=True)
    assert (tmp_path / "v3" / DRIVE / "qa").is_dir()
    sys.path.insert(0, str(REPO / "scripts"))
    from train_student import lane_teacher_summary
    assert lane_teacher_summary(tmp_path / "v3" / DRIVE)["teacher"].startswith("v3")
    assert lane_teacher_summary(tmp_path / "v2" / DRIVE)["teacher"].startswith("v2")
