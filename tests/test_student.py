"""Student: sample building, lifting alignment, pillar pooling, forward shapes per mode, losses on empty targets, and a
training smoke run with checkpoint and resume (CPU, stub backbone)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ocgf.datasets.student_sample import IMAGE_H, IMAGE_W, OUTSIDE, cell_projection, point_features, prepare_image
from ocgf.geometry.bev_grid import BEVGrid
from ocgf.models.camera import lift
from ocgf.models.lidar import PillarEncoder
from ocgf.models.student import HEADS, MODES, Student, StudentConfig
from ocgf.training.data import collate
from ocgf.training.losses import LossWeights, masked_bce, student_loss
from ocgf.training.train import TrainConfig, train

from geometry_fixtures import camera

GRID = BEVGrid()


def test_image_is_cropped_and_padded_to_a_multiple_of_8_and_14_with_the_intrinsics_following():
    cam = camera()
    img = np.random.default_rng(0).integers(0, 255, (cam.height, cam.width, 3), dtype=np.uint8)
    out, cam2, rows = prepare_image(img, cam)
    assert out.shape == (IMAGE_H, IMAGE_W, 3) and IMAGE_H % 56 == 0 and IMAGE_W % 56 == 0 and rows == cam.height
    assert np.array_equal(out[:rows], img[:, 4:4 + IMAGE_W]) and not out[rows:].any()
    assert cam2.K[0, 2] == cam.K[0, 2] - 4 and cam2.K[1, 2] == cam.K[1, 2] and (cam2.width, cam2.height) == (IMAGE_W, IMAGE_H)


def test_cell_projection_gives_grid_sample_coordinates_of_the_ground_point():
    cam = camera().crop(4, 0, IMAGE_W, IMAGE_H)
    z = np.full(GRID.shape, -1.73)
    g, ok = cell_projection(cam, z, GRID, real_rows=376)
    from ocgf.geometry.projection import project
    ix, iy = GRID.index(20.0, 1.0)
    (u, v), = project(np.array([[20.125, 1.125, -1.73]]), cam)[0]
    assert ok[ix, iy] and np.allclose(g[ix, iy], [2 * (u + 0.5) / IMAGE_W - 1, 2 * (v + 0.5) / IMAGE_H - 1], atol=1e-5)
    assert not ok[GRID.index(1.0, 0.0)] and (g[GRID.index(1.0, 0.0)] == OUTSIDE).all()   # below the image


def test_lift_samples_the_feature_at_each_cells_pixel():
    """A stride-8 map whose channels hold each feature cell's centre in pixels (pixel-area convention) gives back
    every cell's (u, v) where it projects inside the image."""
    h, w = IMAGE_H // 8, IMAGE_W // 8
    jj, ii = np.meshgrid(np.arange(w), np.arange(h))
    feat = torch.tensor(np.stack([8 * jj + 3.5, 8 * ii + 3.5]), dtype=torch.float32)[None]
    cam = camera().crop(4, 0, IMAGE_W, IMAGE_H)
    g, ok = cell_projection(cam, np.full(GRID.shape, -1.73), GRID, real_rows=376)
    bev = lift(feat, torch.from_numpy(g)[None], torch.from_numpy(ok)[None])[0].numpy()
    u = (g[..., 0] + 1) * IMAGE_W / 2 - 0.5
    v = (g[..., 1] + 1) * IMAGE_H / 2 - 0.5
    inner = ok & (u > 4) & (u < IMAGE_W - 5) & (v > 4) & (v < 376 - 5)
    assert inner.sum() > 1000
    assert np.allclose(bev[0][inner], u[inner], atol=1e-3) and np.allclose(bev[1][inner], v[inner], atol=1e-3)
    assert (bev[:, ~ok] == 0).all()


def test_point_features_and_pillar_max_per_cell():
    pts = np.array([[10.1, 0.1, -1.7, 0.5], [10.2, 0.2, -1.0, 0.1], [30.0, -5.0, -1.7, 0.9], [60.0, 0.0, 0.0, 0.0]])
    f, cell = point_features(pts, np.full(GRID.shape, -1.73, np.float32), GRID)
    assert f.shape == (3, 10) and np.allclose(f[:, 4], pts[:3, 2] + 1.73, atol=1e-6)       # the far point is dropped
    assert np.all(np.abs(f[:, 5:7]) <= 0.5) and cell[0] == cell[1] != cell[2]
    enc = PillarEncoder(10, 8, GRID.shape).eval()
    x = enc.point_mlp(torch.from_numpy(f)).detach()
    out = torch.zeros(2 * 200 * 160, 8)
    out.scatter_reduce_(0, torch.from_numpy(cell)[:, None].expand(-1, 8), x, reduce="amax", include_self=False)
    assert torch.allclose(out[cell[0]], torch.maximum(x[0], x[1])) and (out.abs().sum(1) > 0).sum() <= 2


def synthetic_sample(grid_shape=(16, 16), hw=(56, 112), n_points=300, seed=0):
    rng = np.random.default_rng(seed)
    nx, ny = grid_shape
    g = rng.uniform(-1, 1, (nx, ny, 2)).astype(np.float32)
    road = rng.uniform(0, 1, (nx, ny)).astype(np.float32)
    road[rng.uniform(size=(nx, ny)) < 0.3] = np.nan
    occ = np.where(rng.uniform(size=(nx, ny)) < 0.5, np.nan, (road > 0.5)).astype(np.float32)
    s = {"image": torch.from_numpy(rng.integers(0, 255, (3, *hw), dtype=np.uint8)),
         "grid_uv": torch.from_numpy(g), "M_C": torch.from_numpy(rng.uniform(size=(nx, ny)) < 0.6),
         "grid_uv_flat": torch.from_numpy(g), "fov_flat": torch.from_numpy(rng.uniform(size=(nx, ny)) < 0.7),
         "pt_feats": torch.from_numpy(rng.normal(size=(n_points, 10)).astype(np.float32)),
         "pt_cell": torch.from_numpy(rng.integers(0, nx * ny, n_points)),
         "pt_uv": torch.from_numpy(rng.uniform(-1.2, 1.2, (n_points, 2)).astype(np.float32)),
         "road_t": torch.from_numpy(road), "unk_t": torch.from_numpy((rng.uniform(size=(nx, ny)) < 0.5).astype(np.float32)),
         "occ_t": torch.from_numpy(occ), "frame": torch.tensor(seed),
         "Q_geo": torch.from_numpy(rng.uniform(size=(6, nx, ny)).astype(np.float32)),
         "valid_L": torch.from_numpy(rng.uniform(size=(nx, ny)) < 0.8)}
    return s


class Synthetic(torch.utils.data.Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return synthetic_sample(seed=i)


def small_model(mode):
    return Student(StudentConfig(mode=mode, channels=8, backbone="stub", grid_shape=(16, 16)))


@pytest.mark.parametrize("mode", MODES)
def test_forward_shapes_per_mode(mode):
    batch = collate([synthetic_sample(seed=0), synthetic_sample(seed=1)])
    out = small_model(mode).eval()(batch)
    assert set(HEADS) <= set(out)
    assert all(out[h].shape == (2, 16, 16) and torch.isfinite(out[h]).all() for h in HEADS)


def test_the_camera_only_baseline_needs_no_lidar_input():
    batch = collate([synthetic_sample(seed=0)])
    camera_only = {k: batch[k] for k in ("image", "grid_uv_flat", "fov_flat")}         # calibration-only inputs
    out = small_model("camera_ipm").eval()(camera_only)
    assert out["road"].shape == (1, 16, 16)


def test_collate_offsets_each_samples_cells():
    a, b = synthetic_sample(seed=0), synthetic_sample(seed=1)
    batch = collate([a, b])
    assert torch.equal(batch["pt_cell"][len(a["pt_cell"]):], b["pt_cell"] + 16 * 16)
    assert batch["image"].shape == (2, 3, 56, 112)


def test_losses_are_finite_and_zero_with_no_targets():
    logits = torch.randn(2, 16, 16)
    assert masked_bce(logits, torch.full((2, 16, 16), float("nan"))) == 0
    t = torch.rand(2, 16, 16)
    t[0] = float("nan")
    manual = torch.nn.functional.binary_cross_entropy_with_logits(logits[1], t[1])
    assert torch.isclose(masked_bce(logits, t), manual)
    out = {h: torch.randn(1, 16, 16, requires_grad=True) for h in HEADS}
    empty = {"road_t": torch.full((1, 16, 16), float("nan")), "occ_t": torch.full((1, 16, 16), float("nan")),
             "unk_t": torch.zeros(1, 16, 16)}
    total, parts = student_loss(out, empty, LossWeights())
    total.backward()
    assert torch.isfinite(total) and parts["road"] == 0 and parts["occ"] == 0
    assert all(torch.isfinite(v.grad).all() for v in out.values())


def test_training_smoke_checkpoint_and_resume(tmp_path):
    cfg = TrainConfig(epochs=1, batch_size=2, num_workers=0, amp=False, log_every=1, warmup_steps=1)
    res = train(small_model("concat"), Synthetic(4), Synthetic(2), cfg, LossWeights(), tmp_path / "smoke", smoke=2,
                log=lambda m: None)
    assert res["reload_check"] == "ok" and (tmp_path / "smoke" / "ckpt" / "last.pt").exists()

    out = tmp_path / "run"
    first = train(small_model("concat"), Synthetic(4), Synthetic(2), cfg, LossWeights(), out, log=lambda m: None)
    assert first["finished"] and first["epochs_done"] == 1
    lines = []
    more = TrainConfig(**{**cfg.to_dict(), "epochs": 2})
    second = train(small_model("concat"), Synthetic(4), Synthetic(2), more, LossWeights(), out, log=lines.append)
    assert second["epochs_done"] == 2 and any("resumed" in l and "1 of 2" in l for l in lines)
    ckpt = torch.load(out / "ckpt" / "last.pt", weights_only=False)
    assert ckpt["epoch"] == 1 and not any(k.startswith("camera.backbone.") for k in ckpt["model"])
    assert len((out / "metrics.jsonl").read_text().splitlines()) == 2
    import json
    assert json.loads((out / "ckpt" / "progress.json").read_text()) == {"epoch": 1, "epochs": 2}


class StopAt:
    """A stop signal that fires when the training log reaches a given step (as SIGTERM would)."""

    def __init__(self, marker):
        self.marker, self.received = marker, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def log(self, message):
        if self.marker in message:
            self.received = "SIGTERM"


def _seeded_model():
    torch.manual_seed(0)
    return small_model("concat")


def test_a_run_stopped_inside_an_epoch_resumes_at_that_step_and_ends_with_the_same_weights(tmp_path):
    cfg = TrainConfig(epochs=2, batch_size=2, num_workers=0, amp=False, log_every=1, warmup_steps=1)
    whole = train(_seeded_model(), Synthetic(8), None, cfg, LossWeights(), tmp_path / "whole", log=lambda m: None)
    assert whole["finished"]

    out, stop = tmp_path / "stopped", StopAt("epoch 0 step 1/4")
    first = train(_seeded_model(), Synthetic(8), None, cfg, LossWeights(), out, log=stop.log, stop=stop)
    assert first["stopped_for_signal"] == "SIGTERM" and not first["finished"]
    ckpt = torch.load(out / "ckpt" / "last.pt", weights_only=False)
    assert ckpt["partial"]["epoch"] == 0 and ckpt["partial"]["step"] == 2 and ckpt["epoch"] == -1
    assert not (out / "ckpt" / "progress.json").exists() and not (out / "metrics.jsonl").exists()
    lines = []
    second = train(small_model("concat"), Synthetic(8), None, cfg, LossWeights(), out, log=lines.append)
    assert second["finished"] and any("epoch 0 at step 2 of 4" in l for l in lines)
    a = torch.load(tmp_path / "whole" / "ckpt" / "last.pt", weights_only=False)["model"]
    b = torch.load(out / "ckpt" / "last.pt", weights_only=False)["model"]
    assert all(torch.allclose(a[k].float(), b[k].float(), atol=1e-6) for k in a)       # the same frames, the same steps
    import json
    rows = [json.loads(l) for l in (out / "metrics.jsonl").read_text().splitlines()]
    ref = [json.loads(l) for l in (tmp_path / "whole" / "metrics.jsonl").read_text().splitlines()]
    assert [r["train"]["loss"] for r in rows] == pytest.approx([r["train"]["loss"] for r in ref], abs=1e-5)


def test_each_epoch_order_depends_only_on_seed_and_epoch():
    from ocgf.training.train import EpochSampler
    s = EpochSampler(10, seed=3)
    s.set_epoch(1)
    order = list(s)
    s.set_epoch(1, start=4)
    assert list(s) == order[4:] and len(s) == 6
    assert EpochSampler(10, seed=3).order(1) == order and EpochSampler(10, seed=3).order(2) != order


def test_an_unreadable_last_checkpoint_falls_back_to_the_previous_one(tmp_path):
    cfg = TrainConfig(epochs=2, batch_size=2, num_workers=0, amp=False, log_every=1, warmup_steps=1)
    out = tmp_path / "run"
    train(_seeded_model(), Synthetic(4), None, cfg, LossWeights(), out, log=lambda m: None)
    assert (out / "ckpt" / "prev.pt").exists()                       # epoch 0 kept when epoch 1 was saved
    (out / "ckpt" / "last.pt").write_bytes(b"truncated")
    lines = []
    more = TrainConfig(**{**cfg.to_dict(), "epochs": 3})
    res = train(small_model("concat"), Synthetic(4), None, more, LossWeights(), out, log=lines.append)
    assert any("cannot be read" in l for l in lines) and any("1 of 3 epochs done" in l for l in lines)
    assert res["finished"]


def test_resuming_with_another_configuration_is_refused_but_run_control_may_change(tmp_path):
    cfg = TrainConfig(epochs=1, batch_size=2, num_workers=0, amp=False, log_every=1, warmup_steps=1)
    out, conf = tmp_path / "run", {"model": {"mode": "concat"}, "train": {"epochs": 1, "lr": 1e-3}}
    train(_seeded_model(), Synthetic(4), None, cfg, LossWeights(), out, run_info={"config": conf}, log=lambda m: None)
    longer = {"model": {"mode": "concat"}, "train": {"epochs": 2, "lr": 1e-3, "checkpoint_minutes": 5}}
    more = TrainConfig(**{**cfg.to_dict(), "epochs": 2})
    assert train(small_model("concat"), Synthetic(4), None, more, LossWeights(), out, run_info={"config": longer},
                 log=lambda m: None)["finished"]
    other = {"model": {"mode": "ocgf"}, "train": {"epochs": 3, "lr": 1e-3}}
    with pytest.raises(RuntimeError, match="another configuration"):
        train(small_model("concat"), Synthetic(4), None, TrainConfig(**{**cfg.to_dict(), "epochs": 3}), LossWeights(),
              out, run_info={"config": other}, log=lambda m: None)


def test_lidar_anchored_lifting_averages_the_features_at_each_cells_points():
    from ocgf.models.camera import lift_at_points
    h, w = 8, 16
    jj, ii = np.meshgrid(np.arange(w), np.arange(h))
    feat = torch.tensor(np.stack([jj, ii]), dtype=torch.float32)[None].repeat(2, 1, 1, 1)   # channel 0: column
    def at(col, row):                                     # grid_sample coordinates of a feature cell's centre
        return [2 * (col + 0.5) / w - 1, 2 * (row + 0.5) / h - 1]
    pt_uv = torch.tensor([at(3, 2), at(5, 2), at(9, 4), [-2.0, -2.0]])
    pt_cell = torch.tensor([7, 7, 4 + 16, 9])            # two points in cell 7 of sample 0, one in cell 4 of sample 1
    bev, valid = lift_at_points(feat, pt_uv, pt_cell, 2, (4, 4))
    assert bev[0, 0].flatten()[7] == pytest.approx(4.0) and bev[1, 0].flatten()[4] == pytest.approx(9.0)
    assert valid.sum() == 2 and not valid[0].flatten()[9]                          # the unseen point gives nothing


@pytest.mark.parametrize("lifting", ["ground", "flat", "lidar_anchored"])
def test_each_lifting_runs_in_the_gated_model(lifting):
    batch = collate([synthetic_sample(seed=0), synthetic_sample(seed=1)])
    model = Student(StudentConfig(mode="ocgf", channels=8, backbone="stub", grid_shape=(16, 16), lifting=lifting))
    out = model.eval()(batch)
    assert out["road"].shape == (2, 16, 16)
    assert (out["gate_w"][:, 0][~out["valid_camera"]] == 0).all()



def test_the_backbone_download_is_retried_and_names_the_branch(monkeypatch):
    """torch.hub once answered HTTP 504 on Kaggle (2026-11-05) and lost a run after 26 min of record building."""
    import urllib.error
    from ocgf.models import camera as cam_mod
    calls = []

    def flaky(repo, name, verbose=True):
        calls.append(repo)
        if len(calls) < 3:
            raise urllib.error.HTTPError("https://github.com", 504, "Gateway Time-out", None, None)
        return "model"

    monkeypatch.setattr(cam_mod.torch.hub, "load", flaky)
    assert cam_mod.load_dinov2("dinov2_vits14_reg", wait=0, log=lambda m: None) == "model"
    assert calls == ["facebookresearch/dinov2:main"] * 3          # a named branch: a cached copy needs no GitHub call
    calls.clear()
    with pytest.raises(urllib.error.HTTPError):
        cam_mod.load_dinov2("dinov2_vits14_reg", attempts=2, wait=0, log=lambda m: None)
