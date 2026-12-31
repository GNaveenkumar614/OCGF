"""Lane teacher v2: camera lane lines fused with the LiDAR paint (ocgf/teachers/lane/camera.py, ufld.py).

UFLD's decoding gives each line an existence score. A line lifted to the ground lands where it was drawn, on the
accumulated ground's height (on a raised road the plane alone would put it in the wrong place); points the camera
cannot see are dropped and split the line. A drawn line is camera_line_width wide. The fusion rules: LiDAR paint stays
paint, camera paint the LiDAR could not decide is paint with the camera's score, camera paint on clear asphalt is
ignored, everything else is v1's label. End to end on the synthetic raw drive, a camera line on the LiDAR's line
agrees, a false one on clear asphalt is ignored, a frame without a camera file is v1's, and the outputs say so."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ocgf.datasets.lane_inputs import LANE_GRID
from ocgf.geometry.bev_grid import BEVGrid
from ocgf.geometry.calib import kitti_raw_camera
from ocgf.geometry.projection import project
from ocgf.teachers.lane.camera import (ADDED, AGREE, CONFLICT, densify, draw_lines, fuse, lift_lines, outcome_map,
                                       read_lines)
from ocgf.teachers.lane.config import LaneConfig
from ocgf.teachers.lane.paint import on_grid, paint_heatmap

REPO = Path(__file__).resolve().parents[1]
FINE = BEVGrid(-10.0, 60.0, -20.0, 20.0, 0.05)                    # the teacher's fine raster (search_margin 10 m)
VIS = BEVGrid(0.0, 60.0, -20.0, 20.0, 0.25)
CFG = LaneConfig()


@pytest.fixture(scope="module")
def camera(tmp_path_factory):
    from test_kitti_raw import make_drive
    return kitti_raw_camera(make_drive(tmp_path_factory.mktemp("cam"), frames=(), scans=()).parent)


def image_line(camera, y, z, x0=6.0, x1=45.0):
    """A ground line at lateral offset y and height z (LiDAR frame) as image points, the way a line model gives it."""
    x = np.linspace(x0, x1, 40)
    uv, _, ok = project(np.column_stack([x, np.full_like(x, y), np.full_like(x, z)]), camera)
    return uv[ok]


def lift(camera, lines, z_map=None, visible=None, scores=None, plane=-1.73):
    z_grid = BEVGrid(-10.0, 60.0, -20.0, 20.0, 0.1)
    z_map = np.full(z_grid.shape, np.nan) if z_map is None else np.full(z_grid.shape, z_map)
    visible = np.ones(VIS.shape, bool) if visible is None else visible
    return lift_lines(lines, scores or [0.9] * len(lines), camera, z_map, z_grid, visible, VIS, FINE, CFG, plane)


# ---- UFLD scores and licence ----------------------------------------------------------------------------------------

def test_ufld_lines_carry_their_existence_score():
    torch = pytest.importorskip("torch")
    from test_lane_model_check import _empty_pred
    from ocgf.teachers.lane.ufld import decode_curvelanes
    pred = _empty_pred(torch, 100, 12, 50, 8, 10)
    pred["loc_row"][0, 40, :, 3] = 10.0
    pred["exist_row"][0, 1, :, 3] = 2.0                            # present: logit 2 against the absent logit 1
    decoded = decode_curvelanes(pred, np.linspace(0.4, 1, 12), np.linspace(0, 1, 8), width=990, height=500)
    assert len(decoded) == 1
    pts, score = decoded[0]
    assert len(pts) == 41 and score == pytest.approx(np.exp(2) / (np.exp(1) + np.exp(2)), abs=1e-6)


def test_the_adapted_ufld_code_keeps_its_mit_notice():
    folder = REPO / "ocgf" / "teachers" / "lane"
    head = (folder / "ufld.py").read_text(encoding="utf-8")[:600]
    assert "MIT" in head and "zequn qin" in head and "LICENSE-Ultra-Fast-Lane-Detection-v2" in head
    text = (folder / "LICENSE-Ultra-Fast-Lane-Detection-v2").read_text(encoding="utf-8")
    assert text.startswith("MIT License") and "Copyright (c) 2022 zequn qin" in text


# ---- lifting and drawing ----------------------------------------------------------------------------------------------

def test_densify_spaces_the_points_along_the_image_line():
    d = densify(np.array([[0.0, 0.0], [0.0, 10.0], [5.0, 10.0]]), 1.0)
    assert len(d) == 16 and np.allclose(d[0], 0) and np.allclose(d[-1], [5, 10])
    assert np.allclose(np.linalg.norm(np.diff(d, axis=0), axis=1), 1.0)


def test_a_lifted_line_lands_where_it_was_drawn_on_the_accumulated_ground(camera):
    (xy, score), = lift(camera, [image_line(camera, 1.8, -1.73)])
    assert score == 0.9 and xy[:, 0].min() < 7.5 and xy[:, 0].max() > 44.0      # nearer is below the image
    assert np.abs(xy[:, 1] - 1.8).max() < 0.01                     # the plane is the ground
    raised = image_line(camera, 5.4, -1.53)                        # a road 0.2 m above the plane, outer lane line
    (xy_plane, _), = lift(camera, [raised])
    (xy_acc, _), = lift(camera, [raised], z_map=-1.53)
    assert np.abs(xy_acc[:, 1] - 5.4).max() < 0.01                 # on the accumulated ground: where it was drawn
    assert np.abs(xy_plane[:, 1] - 5.4).max() > 0.5                # on the plane: pushed outward


def test_points_the_camera_cannot_see_are_dropped_and_split_the_line(camera):
    visible = np.ones(VIS.shape, bool)
    xs, _ = VIS.centers()
    visible[(xs >= 20) & (xs < 25)] = False                        # a car hides the ground 20-25 m ahead
    pieces = lift(camera, [image_line(camera, -1.8, -1.73)], visible=visible)
    assert len(pieces) == 2
    for xy, _ in pieces:
        assert not ((xy[:, 0] >= 20.25) & (xy[:, 0] < 24.75)).any()
    assert lift(camera, [image_line(camera, -1.8, -1.73)], scores=[0.4]) != []       # min_score 0: kept
    strict = LaneConfig(camera_min_score=0.5)
    z_grid = BEVGrid(-10.0, 60.0, -20.0, 20.0, 0.1)
    assert lift_lines([image_line(camera, -1.8, -1.73)], [0.4], camera, np.full(z_grid.shape, np.nan), z_grid,
                      np.ones(VIS.shape, bool), VIS, FINE, strict, -1.73) == []


def test_a_drawn_line_is_the_line_width_wide_and_carries_its_score():
    x = np.linspace(5.0, 30.0, 50)
    band, score = draw_lines([(np.column_stack([x, np.full_like(x, 1.8)]), 0.7)], FINE, 0.15)
    xs, ys = FINE.centers()
    col = band[FINE.index(np.array([15.02]), np.array([0.0]))[0][0]]
    assert col.sum() == 3 and np.allclose(ys[col], [1.75, 1.8, 1.85][: col.sum()], atol=0.03)
    assert np.allclose(score[band], 0.7) and (score[~band] == 0).all()
    assert not band[(xs < 4.9) | (xs > 30.1)].any()


# ---- fusion rules -------------------------------------------------------------------------------------------------------

def line_cells(y, x0, x1, half=0.06):
    xs, ys = FINE.center_grid()
    return (np.abs(ys - y) < half) & (xs >= x0) & (xs < x1)


def test_the_fusion_rules():
    xs, ys = FINE.center_grid()
    paint = line_cells(-1.75, 5, 45)                               # the LiDAR's line
    uncertain = line_cells(1.75, 5, 15)                            # a faint line the LiDAR cannot decide
    seen = (xs >= 0) & (xs < 30)                                   # beyond 30 m no scan saw the road
    segs = [(np.array([[5.0, -1.75], [45.0, -1.75]]), 0.8), (np.array([[5.0, 1.75], [45.0, 1.75]]), 0.8),
            (np.array([[5.0, 5.0], [20.0, 5.0]]), 0.8)]            # the last: a false line on clear asphalt
    band, score = draw_lines(segs, FINE, CFG.camera_line_width)
    fused = fuse(paint, uncertain, seen, band, FINE, CFG)
    assert fused["agree"][line_cells(-1.75, 5, 45)].all()
    assert fused["added"][line_cells(1.75, 5, 15, 0.03)].all() and fused["added"][line_cells(1.75, 30, 45, 0.03)].all()
    assert fused["conflict"][line_cells(1.75, 15.1, 30, 0.03)].all() and fused["conflict"][line_cells(5.0, 5, 20, 0.03)].all()
    assert not (fused["agree"] & fused["added"]).any() and not (fused["added"] & fused["conflict"]).any()
    out = outcome_map(fused)
    assert {AGREE, ADDED, CONFLICT} <= set(np.unique(out).tolist())

    known = on_grid(seen, FINE, LANE_GRID)
    heat = paint_heatmap(paint, uncertain & ~fused["added"], known, FINE, LANE_GRID, CFG, added=fused["added"],
                         added_score=score, conflict=fused["conflict"])
    at = lambda x, y: heat[LANE_GRID.index(np.array([x]), np.array([y]))][0]
    assert at(10.06, -1.75) > 0.9                                  # the LiDAR's line
    assert at(10.06, 1.81) == pytest.approx(0.8, abs=0.05)         # faint paint the camera confirms: its score
    assert at(40.06, 1.81) == pytest.approx(0.8, abs=0.05)         # unseen: the camera's line, now known
    assert np.isnan(at(40.06, 3.0))                                # unseen and no paint near: still unknown
    assert np.isnan(at(22.06, 1.81)) and np.isnan(at(12.06, 5.0))  # camera line on clear asphalt: ignored
    assert at(22.06, 1.0) == 0.0                                   # clear asphalt away from it: no paint
    v1 = paint_heatmap(paint, uncertain, known, FINE, LANE_GRID, CFG)
    none = np.zeros(FINE.shape, bool)
    same = paint_heatmap(paint, uncertain, known, FINE, LANE_GRID, CFG, added=none, added_score=np.zeros(FINE.shape),
                         conflict=none)
    assert np.array_equal(v1, same, equal_nan=True)                # no camera paint: v1's target


def test_read_lines(tmp_path):
    assert read_lines(tmp_path / "0000000001.json") is None
    (tmp_path / "0000000001.json").write_text(json.dumps({"lines": [[[1.0, 2.0], [3.0, 4.0]]], "scores": [0.7]}))
    d = read_lines(tmp_path / "0000000001.json")
    assert d["scores"] == [0.7] and d["lines"][0].shape == (2, 2)


# ---- end to end on the synthetic raw drive -----------------------------------------------------------------------------

def test_the_teacher_fuses_camera_lines_on_a_raw_drive(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    import run_lane_teacher
    from test_kitti_raw import DRIVE, lane_drive
    from test_lane_teacher import LINE_Y
    from ocgf.datasets.kitti_raw import KittiRawSequence
    from ocgf.teachers.lane.label import load_result
    from ocgf.utils.provenance import write_manifest

    lane_drive(tmp_path / "input")
    cam = KittiRawSequence(tmp_path / "input" / "2011_10_03" / DRIVE).camera
    lines_dir = tmp_path / "camera" / DRIVE
    lines = [image_line(cam, -LINE_Y, -1.73, 5.0, 40.0),          # on the solid line: agrees
             image_line(cam, 4.0, -1.73, 8.0, 30.0)]               # a false line on clear asphalt
    lines_dir.mkdir(parents=True)
    (lines_dir / "0000000030.json").write_text(json.dumps({"lines": [line.tolist() for line in lines],
                                                           "scores": [0.9, 0.8]}))
    write_manifest(lines_dir / "manifest.json", teacher="lane_camera", sequence=DRIVE, model="test", config="test")
    common = ["--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE, "--frames", "30-31", "--all-frames",
              "--qa", "1", "--track-yaw-deg", "0", "--config", str(REPO / "configs" / "teachers" / "lane_v2.yaml")]
    run_lane_teacher.main(common + ["--out", str(tmp_path / "v1")])
    run_lane_teacher.main(common + ["--out", str(tmp_path / "v2"), "--camera-lines", str(tmp_path / "camera")])

    a, b = (load_result(tmp_path / v / DRIVE / "0000000030.npz") for v in ("v1", "v2"))
    assert "camera_status" not in a and b["camera_status"] == "ok" and b["camera_outcome"].dtype == np.int8
    xs, ys = LANE_GRID.center_grid()
    far = (np.abs(ys - 4.0) > 0.6) & (np.abs(ys + LINE_Y) > 0.6)
    assert np.array_equal(np.isnan(a["paint"][far]), np.isnan(b["paint"][far]))    # away from the camera lines:
    assert np.allclose(a["paint"][far], b["paint"][far], atol=1e-3, equal_nan=True)  # v1's labels (up to the tails
                                                                                      # of paint the camera added)
    false_line = (np.abs(ys - 4.0) < 0.07) & (xs > 9) & (xs < 29)
    assert np.isfinite(a["paint"][false_line]).all() and np.isnan(b["paint"][false_line]).mean() > 0.9
    on_line = (np.abs(ys + LINE_Y) < 0.07) & (xs > 6) & (xs < 39)
    assert (b["camera_outcome"][on_line] == AGREE).mean() > 0.8
    c = load_result(tmp_path / "v2" / DRIVE / "0000000031.npz")              # no camera file: the LiDAR alone
    d = load_result(tmp_path / "v1" / DRIVE / "0000000031.npz")
    assert c["camera_status"] == "missing" and "camera_outcome" not in c
    assert np.array_equal(c["paint"], d["paint"], equal_nan=True)
    m = json.loads((tmp_path / "v2" / DRIVE / "manifest.json").read_text())
    cs = m["camera"]
    assert cs["statuses"] == {"ok": 1, "missing": 1} and cs["agree"] > 0.3 and cs["conflict"] > 0.3
    assert cs["added"] < 0.05 and m["camera_lines"]["model"] == "test"
    assert json.loads((tmp_path / "v1" / DRIVE / "manifest.json").read_text()).get("camera") is None
    rows = [json.loads(r) for r in (tmp_path / "v2" / DRIVE / "frames.jsonl").read_text().splitlines()]
    assert rows[0]["camera_lines"] == 2 and rows[0]["camera_cells"] > 0


# ---- the camera step on both sources (branch lanes/ego-lane-1) ---------------------------------------------------------

class _StubDetector:
    """Stands in for UFLD: one fixed line per image, and a record of the images it saw."""
    seen: list = []

    def __init__(self, repo, weights, config, device):
        self.dataset = "stub"

    def detect(self, image):
        _StubDetector.seen.append(image.shape)
        h, w = image.shape[:2]
        return [np.array([[w * 0.45, h * 0.95], [w * 0.5, h * 0.6]])], [0.9]


def _camera_args(tmp_path, *source):
    weights = tmp_path / "w.pth"
    weights.write_bytes(b"stub weights")
    return [*source, "--ufld-repo", str(tmp_path), "--weights", str(weights), "--out", str(tmp_path / "cam"),
            "--threads", "2", "--device", "cpu"]


@pytest.fixture(scope="module")
def kitti360_dev(tmp_path_factory):
    """A prepared KITTI-360 dev sample from fake data (as test_kitti360_loader)."""
    import zipfile
    from kitti360_fixtures import make_fake_kitti360, SEQ
    from ocgf.datasets.prepare_kitti360 import PrepConfig, run_all
    tmp = tmp_path_factory.mktemp("k360cam")
    paths = make_fake_kitti360(tmp, n_frames=40)
    cfg = PrepConfig(sequence=SEQ, input_root=paths["input_root"], out_dir=tmp / "out", scratch_dir=tmp / "scratch",
                     sources=paths["sources"], min_future_m=20.0, n_overlays=0, dev_frames=12)
    run_all(cfg, log=lambda msg: None)
    with zipfile.ZipFile(cfg.out_dir / "dev_sample.zip") as z:
        z.extractall(tmp)
    return tmp / "dev_sample" / "dataset_map.yaml", SEQ


def test_the_camera_step_runs_on_a_kitti360_drive_with_the_teachers_frames(tmp_path, monkeypatch, kitti360_dev):
    pytest.importorskip("torch")
    sys.path.insert(0, str(REPO / "scripts"))
    import run_lane_camera
    from ocgf.datasets.kitti360 import Kitti360Sequence
    monkeypatch.setattr("ocgf.teachers.lane.ufld.LaneDetector", _StubDetector)
    dmap, seq_name = kitti360_dev
    seq = Kitti360Sequence(dmap)
    _StubDetector.seen = []
    run_lane_camera.main(_camera_args(tmp_path, "--dataset-map", str(dmap)))
    out = tmp_path / "cam" / seq_name
    sampled = [int(f) for f in seq.usable_frames(sampled=True)]
    assert sampled and sorted(int(p.stem) for p in out.glob("0*.json")) == sampled     # the lane teacher's 5 m frames
    assert all(s == (seq.camera.height, seq.camera.width, 3) for s in _StubDetector.seen)   # RGB, full size
    m = json.loads((out / "manifest.json").read_text())
    assert m["dataset"] == "kitti360" and m["teacher"] == "lane_camera" and m["frames"] == len(sampled)
    assert m["image_size"] == [seq.camera.width, seq.camera.height]
    run_lane_camera.main(_camera_args(tmp_path, "--dataset-map", str(dmap), "--all-frames"))
    every = [int(f) for f in seq.usable_frames()]
    assert sorted(int(p.stem) for p in out.glob("0*.json")) == every and len(every) >= len(sampled)


def test_the_camera_step_on_a_raw_drive_is_unchanged(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    sys.path.insert(0, str(REPO / "scripts"))
    import run_lane_camera
    from test_kitti_raw import DRIVE, lane_drive
    monkeypatch.setattr("ocgf.teachers.lane.ufld.LaneDetector", _StubDetector)
    lane_drive(tmp_path / "input")
    run_lane_camera.main(_camera_args(tmp_path, "--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE,
                                      "--frames", "30-31"))
    out = tmp_path / "cam" / DRIVE
    assert sorted(p.name for p in out.glob("0*.json")) == ["0000000030.json", "0000000031.json"]
    assert json.loads((out / "manifest.json").read_text())["dataset"] == "kitti_raw"


def test_a_kitti360_drive_needs_its_sequence(tmp_path):
    sys.path.insert(0, str(REPO / "scripts"))
    import run_lane_camera
    with pytest.raises(SystemExit, match="needs --sequence"):
        run_lane_camera.main(_camera_args(tmp_path, "--input-root", str(tmp_path)))
    with pytest.raises(SystemExit):                                      # one source only
        run_lane_camera.main(_camera_args(tmp_path, "--input-root", str(tmp_path), "--kitti-raw", str(tmp_path)))


def test_the_lane_teacher_finds_kitti360_camera_lines(tmp_path, monkeypatch, kitti360_dev):
    pytest.importorskip("torch")
    sys.path.insert(0, str(REPO / "scripts"))
    import run_lane_camera
    import run_lane_teacher
    monkeypatch.setattr("ocgf.teachers.lane.ufld.LaneDetector", _StubDetector)
    dmap, seq_name = kitti360_dev
    run_lane_camera.main(_camera_args(tmp_path, "--dataset-map", str(dmap)))
    run_lane_teacher.main(["--dataset-map", str(dmap), "--out", str(tmp_path / "labels"), "--qa", "0",
                           "--config", str(REPO / "configs" / "teachers" / "lane_v2.yaml"),
                           "--camera-lines", str(tmp_path / "cam")])
    m = json.loads((tmp_path / "labels" / seq_name / "manifest.json").read_text())
    assert m["dataset"] == "kitti360" and m["poses"] == "slam" and m["camera_lines"]["model"].startswith("UFLD")
    assert m["frames"] > 0 and m["camera"]["statuses"]["ok"] == m["frames"]
