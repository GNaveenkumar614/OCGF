"""Lane 1 (branch lanes/ego-lane-1; ocgf/evaluation/lane1.py, predict.py --lane1): the lane the car drives in, picked
from the ego head. A straight lane ahead is found with its length, width and polygon; nothing at the threshold is
"no marked lane"; a region not ahead of the car, too short or too narrow is rejected with its reason; of two regions
the one ahead of the car is lane 1; a curve is measured across the lane, not along the rows; rule D decides lane 1
beyond the near zone the lane teacher cannot label "no lane" in (decide_from 5.3 m; 0 gives the earlier rule); road
points are the ground points in lane-1 cells; the image polygon lies in the image. predict.py --lane1 writes the figures, lane1.jsonl
and the maps' lane1 keys, and refuses a run without a lane path."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ocgf.evaluation.lane1 import Lane1Config, export_row, image_polygon, lane_shape, road_points, select_lane1
from ocgf.geometry.bev_grid import BEVGrid

REPO = Path(__file__).resolve().parents[1]
GRID = BEVGrid()
GX, GY = GRID.center_grid()
CFG = Lane1Config()


def lane(x0=2.0, x1=45.0, y_c=0.0, half=1.75, curve=0.0):
    """p_ego: 0.9 inside a lane of half-width `half` (across the lane) around y = y_c + curve * x^2 between x0 and x1,
    0.1 elsewhere. On a curve a row cuts the lane obliquely, so its half-width along y is half / cos(angle)."""
    centre = y_c + curve * GX ** 2
    along_rows = half * np.sqrt(1.0 + (2 * curve * GX) ** 2)
    return np.where((GX >= x0) & (GX < x1) & (np.abs(GY - centre) < along_rows), 0.9, 0.1)


def test_a_straight_lane_ahead_is_lane_1():
    out = select_lane1(lane())
    assert out["status"] == "ok" and out["reason"] is None
    assert out["width_m"] == pytest.approx(3.5, abs=0.26) and out["length_m"] == pytest.approx(43.0, abs=0.6)
    poly = np.array(out["polygon_bev"])
    assert poly[:, 1].max() == pytest.approx(1.75, abs=0.13) and poly[:, 1].min() == pytest.approx(-1.75, abs=0.13)
    assert poly[:, 0].min() == pytest.approx(2.125, abs=0.01) and poly[:, 0].max() > 44.0
    assert out["judged_length_m"] == pytest.approx(39.75, abs=0.01)   # cell rows 5.375-44.875 m: beyond 5.3 m
    lx, ly = out["label_xy"]
    assert abs(lx - CFG.label_x) <= 1.0 and abs(ly) < 0.2


def test_nothing_at_the_threshold_is_no_marked_lane():
    out = select_lane1(np.full(GRID.shape, 0.3))
    assert out["status"] == "no_marked_lane" and not out["mask"].any() and out["polygon_bev"] == []
    assert select_lane1(np.full(GRID.shape, np.nan))["status"] == "no_marked_lane"


@pytest.mark.parametrize("p_ego, reason, cfg", [
    (lane(y_c=8.0), "ahead of the car", CFG),             # the next lane over only
    (lane(x1=6.0), "shorter", Lane1Config(decide_from=0.0)),   # 4 m long (rule D off; with it: no marked lane)
    (lane(half=0.5), "width", CFG),                       # 1 m wide
    (lane(half=3.5), "width", CFG),                       # 7 m wide: a whole carriageway
])
def test_what_does_not_look_like_the_cars_lane_is_rejected(p_ego, reason, cfg):
    out = select_lane1(p_ego, cfg=cfg)
    assert out["status"] == "rejected" and reason in out["reason"] and not out["mask"].any()
    # the region a limit rejected is kept for display (what the width was measured on); none when nothing was ahead
    assert out["region"].any() == (reason != "ahead of the car")


def test_the_width_is_measured_on_the_ego_region_and_shown_when_rejected():
    sys.path.insert(0, str(REPO / "scripts"))
    import predict
    out = select_lane1(lane(half=3.5))                     # a whole carriageway: 7 m
    assert out["width_m"] == pytest.approx(7.0, abs=0.26)
    assert predict.lane1_caption(out, 0) == (f"no lane 1 (width outside 2.2-5 m; measured {out['width_m']:.1f} m "
                                             f"wide, {out['length_m']:.1f} m long)")
    ok = select_lane1(lane())
    assert ok["region"].sum() == ok["mask"].sum() and predict.lane1_caption(ok, 5).startswith("lane 1:")


def test_rule_d_decides_lane_1_beyond_the_near_zone_the_teacher_cannot_label():
    """Lane 1 exists only if its region reaches min_length (5 m) beyond decide_from (5.3 m): the teacher never labels
    "no lane" closer. A region only in the near zone, or one ending 8.8 m ahead (3.5 m beyond), is "no marked lane"
    with the reason, still measured and kept for display; one ending 10.5 m ahead is lane 1, drawn and measured from
    the car. decide_from = 0 gives the earlier rule: the 8.8 m region is lane 1, the 4 m one is rejected as short."""
    sys.path.insert(0, str(REPO / "scripts"))
    import predict
    near, stub, enough = lane(x0=0.0, x1=4.0), lane(x0=0.0, x1=8.8), lane(x0=0.0, x1=10.5)
    for p in (near, stub):
        out = select_lane1(p)
        assert out["status"] == "no_marked_lane" and out["reason"].endswith("5 m needed") and not out["mask"].any()
        assert out["region"].any() and out["judged_length_m"] < CFG.min_length
    out = select_lane1(stub)
    assert out["judged_length_m"] == pytest.approx(3.5, abs=0.01) and out["length_m"] == pytest.approx(8.75, abs=0.01)
    assert predict.lane1_caption(out, 0) == "no marked lane (3.5 m of ego lane beyond 5.3 m; 5 m needed)"
    assert select_lane1(near)["judged_length_m"] == 0.0
    ok = select_lane1(enough)
    assert ok["status"] == "ok" and ok["length_m"] == pytest.approx(10.5, abs=0.01)
    assert ok["judged_length_m"] == pytest.approx(5.25, abs=0.01) and np.array(ok["polygon_bev"])[:, 0].min() < 0.2
    old = Lane1Config(decide_from=0.0)
    assert select_lane1(stub, cfg=old)["status"] == "ok"
    out = select_lane1(near, cfg=old)
    assert out["status"] == "rejected" and "shorter" in out["reason"]
    assert predict.lane1_caption(select_lane1(np.full(GRID.shape, 0.2)), 0) == "no marked lane"


def test_of_two_regions_the_one_ahead_of_the_car_is_lane_1():
    p = np.maximum(lane(), lane(y_c=9.0, half=1.5, x0=20.0))
    out = select_lane1(p)
    assert out["status"] == "ok" and out["mask"][np.abs(GY) < 1.0].any() and not out["mask"][GY > 7.0].any()


def test_a_curve_is_measured_across_the_lane():
    out = select_lane1(lane(curve=0.006, x1=48.0))        # 0.006 x^2: about 30 deg off the rows at 45 m
    assert out["status"] == "ok" and out["width_m"] == pytest.approx(3.5, abs=0.35)
    x = np.arange(0.0, 45.0, 0.25)
    assert lane_shape(x, x * 0 - 1.75, x * 0 + 1.75) == (pytest.approx(45.0, abs=0.01), pytest.approx(3.5))


def test_road_points_are_the_ground_points_in_lane_1():
    mask = select_lane1(lane())["mask"]
    xy = np.array([[10.0, 0.0], [10.0, 0.0], [10.0, 5.0], [30.0, -1.0]])
    ix, iy = GRID.index(xy[:, 0], xy[:, 1])
    cell = ix * GRID.shape[1] + iy
    height = np.array([0.02, 0.8, 0.0, -0.1])               # road, a car's side, road in the next lane, road
    assert road_points(height, cell, mask).tolist() == [True, False, False, True]


@pytest.fixture(scope="module")
def raw_camera(tmp_path_factory):
    from test_kitti_raw import make_drive
    from ocgf.geometry.calib import kitti_raw_camera
    return kitti_raw_camera(make_drive(tmp_path_factory.mktemp("l1cam"), frames=(), scans=()).parent)


def test_the_image_polygon_lies_in_the_image(raw_camera):
    out = select_lane1(lane())
    poly = np.array(image_polygon(out["rows"], np.full(GRID.shape, -1.73), GRID, raw_camera))
    assert len(poly) >= 8 and len(poly) % 2 == 0
    assert (poly[:, 0] >= 0).all() and (poly[:, 0] < raw_camera.width).all()
    assert (poly[:, 1] >= 0).all() and (poly[:, 1] < raw_camera.height).all()
    half = len(poly) // 2                                   # left edge (ahead), then right edge (back)
    assert (poly[:half, 0] < poly[::-1][:half, 0]).all()     # the left edge left of the right edge in the image
    row = export_row("kitti_raw/d/0000000001", 1, out, poly.tolist(), 12, CFG)
    assert row["status"] == "ok" and row["road_points"] == 12 and json.loads(json.dumps(row)) == row
    assert row["decide_from_m"] == CFG.decide_from == 5.3 and row["judged_length_m"] == out["judged_length_m"]


def test_the_lane1_figure_is_drawn_for_every_status(tmp_path, raw_camera):
    sys.path.insert(0, str(REPO / "scripts"))
    import predict
    image = np.zeros((raw_camera.height, raw_camera.width, 3), np.uint8)
    probs = {"road": np.full(GRID.shape, 0.8), "occ": np.zeros(GRID.shape), "unk": np.zeros(GRID.shape),
             "ego": lane()}
    xyz = np.column_stack([GX.ravel()[::7], GY.ravel()[::7], np.full(GX.size, -1.73)[::7]])
    ground = np.full(GRID.shape, -1.73)
    # the predicted markings on the lane grid (0.125 m): two lines 3.5 m apart, with sampling coordinates in the image
    lane_grid = BEVGrid(res=0.125)
    lx, ly = lane_grid.center_grid()
    paint = np.where((np.abs(np.abs(ly) - 1.75) < 0.1) & (lx > 3.0), 0.9, 0.05)
    lane_uv = np.stack(np.meshgrid(np.linspace(-0.9, 0.9, lane_grid.shape[1]),
                                   np.linspace(0.9, -0.2, lane_grid.shape[0])), axis=-1)
    for k, p_ego in enumerate((lane(), np.full(GRID.shape, 0.2), lane(x1=6.0), lane(half=3.5))):
        out = select_lane1(p_ego)
        on = road_points(np.zeros(len(xyz)), np.ravel_multi_index(GRID.index(xyz[:, 0], xyz[:, 1]), GRID.shape),
                         out["mask"])
        poly = image_polygon(out["rows"], ground, GRID, raw_camera) if out["status"] == "ok" else []
        for with_markings in (False, True):
            path = tmp_path / f"{k}_{out['status']}_{with_markings}.png"
            p = {**probs, "ego": p_ego, **({"lane": paint} if with_markings else {})}
            fig = predict.draw_lane1_frame(path, "test", image, p, out, poly, xyz, on, GRID, raw_camera, ground,
                                           lane_uv=lane_uv if with_markings else None)
            assert path.stat().st_size > 10_000
            # the BEV panel carries the status text exactly when there is no lane 1 (the outline and "1" otherwise)
            has_text = any(t.get_text().startswith("no ") for t in fig.axes[1].texts)
            assert has_text == (out["status"] != "ok")
        assert predict.lane1_caption(out, int(on.sum())).startswith(
            {"ok": "lane 1:", "no_marked_lane": "no marked lane", "rejected": "no lane 1"}[out["status"]])


def test_predict_lane1_on_a_lane_run(tmp_path):
    """predict.py --lane1 on a lane-only run (a few smoke steps: whatever lane 1 it finds, the outputs are complete),
    and its refusal on a run without the lane path."""
    import torch
    sys.path.insert(0, str(REPO / "scripts"))
    import predict
    import run_lane_teacher
    import train_student
    from test_kitti_raw import DRIVE, lane_drive
    from ocgf.models.student import Student
    from ocgf.training.experiment import load_config, resolve
    from ocgf.training.train import trainable_state

    lane_drive(tmp_path / "input")
    run_lane_teacher.main(["--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE, "--out", str(tmp_path / "lanes"),
                           "--frames", "30-31", "--all-frames", "--qa", "0", "--track-yaw-deg", "0"])
    cfg = load_config(REPO / "configs" / "student" / "e0_concat.yaml")
    cfg["model"]["backbone"] = "stub"
    (tmp_path / "e0" / "ckpt").mkdir(parents=True)
    torch.manual_seed(0)
    torch.save({"model": trainable_state(Student(resolve(cfg).model)), "epoch": 0, "epochs": 1, "config": cfg},
               tmp_path / "e0" / "ckpt" / "last.pt")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"name": "all", "sequence": DRIVE, "splits": {"train": [[0, 200]]}}))
    run = tmp_path / "run"
    train_student.main(["--config", str(REPO / "configs" / "student" / "l1_lanes_frozen.yaml"), "--out", str(run),
                        "--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE, "--lane-labels",
                        str(tmp_path / "lanes"), "--split", str(split), "--records", str(tmp_path / "records"),
                        "--init-from", str(tmp_path / "e0"), "--backbone", "stub", "--workers", "0",
                        "--batch-size", "1", "--device", "cpu", "--smoke", "1"])
    common = ["--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE, "--frames", "30-31", "--backbone", "stub",
              "--workers", "0", "--batch-size", "2", "--device", "cpu"]
    out = tmp_path / "demo"
    predict.main(["--run", str(run), "--out", str(out), "--lane1", "--video", "--fps", "2", *common])
    rows = [json.loads(r) for r in (out / "lane1.jsonl").read_text().splitlines()]
    assert [r["frame"] for r in rows] == [30, 31]
    assert all(r["status"] in ("ok", "no_marked_lane", "rejected") for r in rows)
    assert all((out / "lane1" / f"{f:010d}.png").exists() for f in (30, 31))
    maps = np.load(out / "maps" / "0000000030.npz")
    assert {"lane1_mask", "lane1_points", "p_ego"} <= set(maps.files) and maps["lane1_points"].shape[1:] == (3,)
    m = json.loads((out / "manifest.json").read_text())
    assert sum(m["lane1"]["statuses"].values()) == 2 and any("demo_lane1.gif" in v for v in m["videos"])
    with pytest.raises(SystemExit, match="needs a lane model"):
        predict.main(["--run", str(tmp_path / "e0"), "--out", str(tmp_path / "x"), "--lane1", *common])
