"""The student's lane path (branch lanes/v1): output shapes per mode, no effect on the road outputs, lane-only training
that leaves the free-space model bit for bit as it was, finite lane losses, and the lane inputs and image targets."""
import numpy as np
import pytest
import torch

from ocgf.datasets.lane_inputs import LANE_GRID, empty_lane_targets, image_lane_target, paint_raster
from ocgf.geometry.bev_grid import BEVGrid
from ocgf.models.student import HEADS, LANE_PREFIX, Student, StudentConfig
from ocgf.training.data import collate
from ocgf.training.losses import LossWeights, direction_loss, focal_tversky, student_loss
from ocgf.training.train import TrainConfig, train

from test_student import synthetic_sample

GRID = (16, 16)
LANE = (32, 32)                     # the lane grid: twice the BEV grid's resolution


def lane_sample(seed=0, hw=(56, 112)):
    rng = np.random.default_rng(100 + seed)
    s = synthetic_sample(GRID, hw, seed=seed)
    lane = rng.uniform(0, 1, LANE).astype(np.float32) ** 8               # mostly near 0, a few high cells
    lane[rng.uniform(size=LANE) < 0.2] = np.nan
    theta = rng.uniform(0, np.pi, LANE)
    direction = np.stack([np.cos(2 * theta), np.sin(2 * theta)]).astype(np.float32)
    direction[:, lane < 0.5] = np.nan
    s.update({"grid_uv_lane": torch.from_numpy(rng.uniform(-1, 1, LANE + (2,)).astype(np.float32)),
              "M_C_lane": torch.from_numpy(rng.uniform(size=LANE) < 0.6),
              "P_L": torch.from_numpy(np.stack([rng.normal(0, 0.3, LANE), rng.uniform(0, 2, LANE)]).astype(np.float32)),
              "lane_t": torch.from_numpy(lane), "dir_t": torch.from_numpy(direction),
              "ego_t": torch.from_numpy(np.where(rng.uniform(size=GRID) < 0.5, np.nan,
                                                 rng.uniform(size=GRID) < 0.3).astype(np.float32)),
              "lane_img_t": torch.from_numpy(rng.uniform(0, 1, (hw[0] // 4, hw[1] // 4)).astype(np.float32) ** 8)})
    return s


def lane_model(mode="concat", **kw):
    return Student(StudentConfig(mode=mode, channels=8, backbone="stub", grid_shape=GRID, lanes=True,
                                 lane_channels=4, **kw))


@pytest.mark.parametrize("mode", ["camera", "lidar", "concat", "ocgf"])
def test_lane_outputs_have_the_lane_grid_shapes(mode):
    out = lane_model(mode).eval()(collate([lane_sample(0), lane_sample(1)]))
    assert out["lane"].shape == (2, *LANE) and out["lane_dir"].shape == (2, 2, *LANE) and out["ego"].shape == (2, *GRID)
    assert ("lane_image" in out) == (mode != "lidar") and ("lane_gate_w" in out) == (mode == "ocgf")
    if mode != "lidar":
        assert out["lane_image"].shape == (2, 14, 28)
    assert all(torch.isfinite(v).all() for k, v in out.items() if k.startswith(("lane", "ego")))


@pytest.mark.parametrize("mode", ["concat", "ocgf"])
def test_the_lane_path_never_changes_the_road_outputs(mode):
    batch = collate([lane_sample(0), lane_sample(1)])
    torch.manual_seed(0)
    plain = Student(StudentConfig(mode=mode, channels=8, backbone="stub", grid_shape=GRID)).eval()
    torch.manual_seed(0)
    lanes = lane_model(mode).eval()
    assert not any(k.startswith(LANE_PREFIX) for k in plain.state_dict())
    assert set(plain.state_dict()) == {k for k in lanes.state_dict() if not k.startswith(LANE_PREFIX)}
    a, b = plain(batch), lanes(batch)
    assert all(torch.equal(a[h], b[h]) for h in HEADS)


def test_lane_configs_that_cannot_work_are_refused():
    with pytest.raises(ValueError):
        StudentConfig.from_dict({"mode": "camera_ipm", "lanes": True})
    with pytest.raises(ValueError):
        StudentConfig.from_dict({"lanes_only_training": True})


class SyntheticLanes(torch.utils.data.Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return lane_sample(seed=i)


def test_lane_only_training_leaves_the_free_space_model_bit_for_bit(tmp_path):
    torch.manual_seed(0)
    model = lane_model("concat", lanes_only_training=True)
    batch = collate([lane_sample(0), lane_sample(1)])
    road_before = {h: v.clone() for h, v in model.eval()(batch).items() if h in HEADS}
    frozen = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith(LANE_PREFIX)}
    lane_before = {k: v.clone() for k, v in model.state_dict().items() if k.startswith(LANE_PREFIX)}
    assert all(n.startswith(LANE_PREFIX) for n, p in model.named_parameters()
               if any(p is q for q in model.trainable_parameters()))
    cfg = TrainConfig(epochs=1, batch_size=2, num_workers=0, amp=False, log_every=1, warmup_steps=1)
    train(model, SyntheticLanes(6), None, cfg, LossWeights(), tmp_path / "run", log=lambda m: None)
    after = model.state_dict()
    assert all(torch.equal(after[k], v) for k, v in frozen.items())        # weights and batch-norm statistics
    assert any(not torch.equal(after[k], v) for k, v in lane_before.items())
    road_after = model.eval()(batch)
    assert all(torch.equal(road_after[h], road_before[h]) for h in HEADS)


def test_lane_losses_are_finite_without_targets_and_reward_right_answers():
    logits = torch.randn(2, *LANE, requires_grad=True)
    nan = torch.full((2, *LANE), float("nan"))
    assert torch.isfinite(focal_tversky(logits, nan)) and focal_tversky(torch.full((2, *LANE), -20.0), nan) < 1e-6
    target = torch.zeros(2, *LANE)
    target[:, 10, :] = 1.0                                               # a painted row
    right, wrong = target * 40 - 20, (1 - target) * 40 - 20
    assert focal_tversky(right, target) < 0.01 < focal_tversky(wrong, target)
    d = torch.zeros(1, 2, 4, 4)
    d[:, 0] = 1.0                                                        # lines along x: cos 2θ = 1
    assert direction_loss(d * 5, d) < 1e-6 and direction_loss(-d, d) == pytest.approx(2.0)
    out = lane_model().eval()(collate([lane_sample(0)]))
    batch = collate([lane_sample(0)])
    total, parts = student_loss(out, batch, LossWeights())
    assert torch.isfinite(total) and {"lane", "lane_dir", "ego", "lane_image"} <= set(parts)
    small_grid = BEVGrid(0.0, 4.0, -2.0, 2.0, 0.25)                    # 16 x 16, and its lane grid 32 x 32
    targets = empty_lane_targets(small_grid, BEVGrid(0.0, 4.0, -2.0, 2.0, 0.125))
    empty = {**batch, **{k: torch.from_numpy(v)[None] for k, v in targets.items()}}
    empty["lane_img_t"] = torch.full_like(batch["lane_img_t"], float("nan"))
    total, parts = student_loss(out, empty, LossWeights())
    assert torch.isfinite(total) and parts["lane_dir"] == 0 and parts["ego"] == 0


def test_the_paint_raster_shows_a_bright_line_relative_to_its_ring():
    rng = np.random.default_rng(0)
    rows = []
    for ring, r in enumerate(np.linspace(4, 20, 30)):
        az = np.radians(np.arange(-80, 80, 0.2))
        x, y = r * np.cos(az), r * np.sin(az)
        inten = np.where(np.abs(y - 1.06) < 0.06, 0.9, 0.3) * (1 + 0.2 * ring / 30)   # gains differ per ring
        rows.append(np.column_stack([x, y, np.full_like(x, -1.73) + rng.normal(0, 0.01, x.size), inten,
                                     np.full_like(x, ring)]))
    p_l = paint_raster(np.concatenate(rows), np.full(BEVGrid().shape, -1.73))
    _, ys = LANE_GRID.centers()
    line, road = np.argmin(np.abs(ys - 1.0625)), np.argmin(np.abs(ys - 3.0))
    on, off = p_l[0][:, line], p_l[0][:, road]
    assert np.median(on[p_l[1][:, line] > 0]) == pytest.approx(2.0, abs=0.05)      # 3x the ring's road median, - 1
    assert np.abs(off[p_l[1][:, road] > 0]).max() < 0.05 and p_l[1].max() > 0


def test_the_image_target_takes_each_pixels_ground_cell():
    from geometry_fixtures import camera
    from ocgf.datasets.student_sample import prepare_image, real_columns
    from ocgf.geometry.projection import project
    cam0 = camera()
    _, cam, rows = prepare_image(np.zeros((cam0.height, cam0.width, 3), np.uint8), cam0)
    cols = real_columns(cam0.width)
    lane_t = np.zeros(LANE_GRID.shape, np.float32)
    xs, ys = LANE_GRID.centers()
    strip = np.argmin(np.abs(ys - 1.0625))
    lane_t[(xs >= 10) & (xs < 20), strip - 1:strip + 2] = 1.0          # 3 cells (0.375 m): a pixel is ~0.1 m here
    lane_t[:, :20] = np.nan                                             # cells the teacher did not see
    target = image_lane_target(lane_t, np.full(BEVGrid().shape, -1.73), np.ones(BEVGrid().shape, bool), cam, rows,
                               cols)
    assert target.shape == (cam.height // 4, cam.width // 4)
    (u, v), = project(np.array([[15.0625, ys[strip], -1.73]]), cam)[0]
    assert target[int(v // 4), int(u // 4)] == 1.0                       # the strip's pixel takes the strip's target
    (u, v), = project(np.array([[15.0, -3.0, -1.73]]), cam)[0]
    assert target[int(v // 4), int(u // 4)] == 0.0                       # plain road
    assert np.isnan(target[0]).all()                                      # above the horizon: no ground cell


def test_missing_lane_labels_name_the_lane_outputs_that_are_attached(tmp_path):
    """Notebook 10's default run labels the KITTI raw drive 0042; training on drive 0000 must say so, not just fail."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_student
    raw = tmp_path / "input" / "lane-run" / "lane_labels" / "2011_10_03_drive_0042_sync"
    raw.mkdir(parents=True)
    (raw / "manifest.json").write_text(json.dumps({"teacher": "lane", "sequence": raw.name}))
    with pytest.raises(FileNotFoundError, match="2011_10_03_drive_0042_sync.*SOURCE = 'kitti360'"):
        train_student.find_lane_dir(tmp_path / "input", "2013_05_28_drive_0000_sync")
    ok = tmp_path / "input" / "lane-run" / "lane_labels" / "2013_05_28_drive_0000_sync"
    ok.mkdir()
    (ok / "manifest.json").write_text(json.dumps({"teacher": "lane", "sequence": ok.name}))
    assert train_student.find_lane_dir(tmp_path / "input", "2013_05_28_drive_0000_sync") == ok


def test_several_lane_label_versions_for_a_drive_are_never_guessed_between(tmp_path):
    """v1, -v2 and -v3 lane labels share the manifest kind, and runs on them share a folder name: with two attached
    the run stops and names both with their teacher version; the folder of one picks it; the summary says what each
    was made with."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import train_student
    drive = "2011_10_03_drive_0042_sync"
    v1 = tmp_path / "input" / "ocgf-lane-labels-0042-v1" / "lane_labels" / drive
    v3 = tmp_path / "input" / "ocgf-lane-labels-0042-v3" / "lane_labels" / drive
    for d in (v1, v3):
        d.mkdir(parents=True)
    (v1 / "manifest.json").write_text(json.dumps({"teacher": "lane", "sequence": drive, "frames": 1170}))
    (v3 / "manifest.json").write_text(json.dumps({
        "teacher": "lane", "sequence": drive, "frames": 1170, "track_yaw_deg": 0.5, "code": {"commit": "6e65c38"},
        "created_utc": "2026-12-12T10:00:00+00:00",
        "camera_lines": {"model": "UFLD v2", "trained_on": "CurveLanes", "config": "curvelanes_res34",
                         "weights_sha256": "ab" * 32}}))
    with pytest.raises(FileNotFoundError, match=r"2 lane-label outputs.*v1, LiDAR only.*v2, camera lines fused.*LANE_LABELS"):
        train_student.find_lane_dir(tmp_path / "input", drive)
    assert train_student.find_lane_dir(v3.parent, drive) == v3
    s1, s3 = train_student.lane_teacher_summary(v1), train_student.lane_teacher_summary(v3)
    assert s1["teacher"] == "v1, LiDAR only" and s1["camera_model"] is None and s1["track_yaw_deg"] is None
    assert s3["teacher"] == "v2, camera lines fused" and s3["camera_model"] == "UFLD v2 CurveLanes curvelanes_res34"
    assert s3["track_yaw_deg"] == 0.5 and s3["code"] == "6e65c38" and s3["source"] == str(v3)
    assert train_student.lane_teacher_summary(tmp_path / "missing")["teacher"] == "v1, LiDAR only"   # no manifest
