"""KITTI raw drives for demos: the camera matches the devkit's projection, the loader reads a drive in place (frames,
images, scans with rings, calibration in the date folder), the finder and staging work, and a narrower image's padding
columns never count as image. OXTS poses follow the devkit's conversion, and the lane teacher runs on a raw drive."""
import numpy as np
import pytest
from PIL import Image

from ocgf.datasets.kitti_raw import KittiRawSequence, find_calibration
from ocgf.datasets.locate import find_kitti_raw
from ocgf.datasets.student_sample import IMAGE_W, cell_projection, prepare_image, real_columns
from ocgf.datasets.velodyne import CropBox, read_bin, ring_index
from ocgf.geometry.bev_grid import BEVGrid
from ocgf.geometry.calib import kitti_raw_camera
from ocgf.geometry.projection import project

DRIVE = "2011_10_03_drive_0042_sync"
# calibration values like KITTI's (2011_09_26), in the raw files' format, calib_time line included
P_RECT_02 = [721.5377, 0.0, 609.5593, 44.85728, 0.0, 721.5377, 172.854, 0.2163791, 0.0, 0.0, 1.0, 0.002745884]
R_RECT_00 = [0.9999239, 0.00983776, -0.007445048, -0.009869795, 0.9999421, -0.004278459, 0.007402527, 0.004351614,
             0.9999631]
R_VELO = [0.007533745, -0.9999714, -0.000616602, 0.01480249, 0.0007280733, -0.9998902, 0.9998621, 0.00752379,
          0.01480755]
T_VELO = [-0.004069766, -0.07631618, -0.2717806]
W, H = 1242, 375


def _line(key, values):
    return f"{key}: " + " ".join(f"{v:.6e}" for v in values) + "\n"


def make_drive(root, frames=(0, 1, 2, 3), scans=(0, 1, 2, 4), calib_in_drive=False):
    """A tiny KITTI raw drive: <root>/2011_10_03/<DRIVE>/{image_02,velodyne_points}/data, calibration beside it."""
    drive = root / "2011_10_03" / DRIVE
    calib = drive if calib_in_drive else drive.parent
    (drive / "image_02" / "data").mkdir(parents=True)
    (drive / "velodyne_points" / "data").mkdir(parents=True)
    (drive / "image_00" / "data").mkdir(parents=True)                    # greyscale camera: never read
    (calib / "calib_cam_to_cam.txt").write_text(
        "calib_time: 09-Jan-2012 13:57:47\n" + _line("R_rect_00", R_RECT_00) + _line("S_rect_02", [W, H])
        + _line("P_rect_02", P_RECT_02))
    (calib / "calib_velo_to_cam.txt").write_text(
        "calib_time: 15-Mar-2012 11:37:16\n" + _line("R", R_VELO) + _line("T", T_VELO) + _line("delta_f", [0, 0]))
    rng = np.random.default_rng(0)
    for f in frames:
        image = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
        Image.fromarray(image).save(drive / "image_02" / "data" / f"{f:010d}.png")
    for f in scans:
        az = np.linspace(np.pi, -np.pi, 2000, endpoint=False)               # one sweep per ring, the raw order
        rings = [np.column_stack([r * np.cos(az), r * np.sin(az), np.full_like(az, -1.73), np.full_like(az, 0.3)])
                 for r in (90.0, 30.0, 10.0)]
        np.concatenate(rings).astype(np.float32).tofile(drive / "velodyne_points" / "data" / f"{f:010d}.bin")
    return drive


def test_the_camera_projects_as_the_raw_devkit(tmp_path):
    """u ~ P_rect_02 · R_rect_00 · Tr_velo_to_cam · [p, 1] (run_demoVelodyne.m), with P_rect_02's offset kept."""
    cam = kitti_raw_camera(make_drive(tmp_path, frames=(), scans=()).parent)
    R = np.eye(4)
    R[:3, :3] = np.reshape(R_RECT_00, (3, 3))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.reshape(R_VELO, (3, 3)), T_VELO
    p = np.array([[10.0, 1.0, -1.73], [30.0, -4.0, 0.5], [6.0, 0.0, -1.5]])
    h = (np.reshape(P_RECT_02, (3, 4)) @ R @ T @ np.column_stack([p, np.ones(3)]).T).T
    uv, _, ok = project(p, cam)
    assert ok.all() and np.allclose(uv, h[:, :2] / h[:, 2:], atol=1e-6)
    assert (cam.width, cam.height) == (W, H) and 75 < cam.horizontal_fov_deg < 85


def test_the_drive_is_read_in_place_with_rings_and_frames_that_have_both_sensors(tmp_path):
    drive = make_drive(tmp_path)
    seq = KittiRawSequence(drive)
    assert seq.sequence == DRIVE and seq.paths["calibration"] == drive.parent
    assert seq.usable_frames().tolist() == [0, 1, 2]                      # 3 has no scan, 4 no image
    assert seq.fid(2) == f"kitti_raw/{DRIVE}/0000000002"
    img = seq.image(1)
    assert img.shape == (H, W, 3) and img.dtype == np.uint8
    pts, raw = seq.points(1), read_bin(drive / "velodyne_points" / "data" / "0000000001.bin")
    keep = CropBox().mask(raw)
    assert pts.shape == (keep.sum(), 5) and pts.dtype == np.float32 and 0 < keep.sum() < len(raw)   # cropped
    assert np.array_equal(pts[:, :4], raw[keep]) and np.array_equal(pts[:, 4], ring_index(raw)[keep])   # rings first


def test_calibration_is_found_in_the_drive_folder_too_and_its_absence_is_an_error(tmp_path):
    drive = make_drive(tmp_path, calib_in_drive=True)
    assert find_calibration(drive) == drive
    (drive / "calib_cam_to_cam.txt").unlink()
    with pytest.raises(FileNotFoundError):
        find_calibration(drive)


def test_the_drive_is_found_under_an_input_root_or_given_directly(tmp_path):
    drive = make_drive(tmp_path / "kaggle" / "input" / "raw-download" / "kitti_raw")
    root = tmp_path / "kaggle" / "input"
    assert find_kitti_raw(root, DRIVE) == drive
    assert find_kitti_raw(drive) == drive and find_kitti_raw(drive, DRIVE) == drive
    assert find_kitti_raw(root, "2011_09_26_drive_0001_sync") is None and find_kitti_raw(root) is None


def test_staging_copies_the_frames_and_calibration_and_reads_the_same(tmp_path):
    seq = KittiRawSequence(make_drive(tmp_path / "input"))
    staged = seq.staged([1, 2], tmp_path / "stage", threads=4, log=None)
    assert staged.drive == tmp_path / "stage" / DRIVE and staged.usable_frames().tolist() == [1, 2]
    assert np.array_equal(staged.points(2), seq.points(2)) and np.array_equal(staged.image(1), seq.image(1))
    assert np.allclose(staged.camera.K, seq.camera.K)


def test_a_narrower_images_padding_columns_never_count_as_image(tmp_path):
    camera = kitti_raw_camera(make_drive(tmp_path, frames=(), scans=()).parent)
    assert real_columns(1408) == (0, IMAGE_W)                             # KITTI-360: a crop, no padding columns
    first, end = real_columns(W)
    img = np.full((H, W, 3), 200, np.uint8)
    out, cam2, rows = prepare_image(img, camera)
    assert (first, end) == (79, 79 + W) and out[:rows, first:end].min() == 200
    assert not out[:, :first].any() and not out[:, end:].any()
    grid = BEVGrid()
    z = np.full(grid.shape, -1.73)
    g, ok = cell_projection(cam2, z, grid, rows, (first, end))
    g_all, ok_all = cell_projection(cam2, z, grid, rows)
    u = (g_all[..., 0] + 1) * IMAGE_W / 2 - 0.5
    padding = ok_all & ((u < first - 0.5) | (u >= end - 0.5))
    assert padding.any() and not ok[padding].any() and (ok == (ok_all & ~padding)).all()


# ---- OXTS poses and the lane teacher on a raw drive ----------------------------------------------------------------

LAT0, LON0 = 49.0, 8.4
METRE_LON = 1.0 / (np.cos(np.radians(LAT0)) * 6378137.0 * np.pi / 180)     # degrees of longitude per metre east


def oxts_row(lon=LON0, lat=LAT0, alt=0.0, yaw=0.0):
    return [lat, lon, alt, 0.0, 0.0, yaw] + [0.0] * 24                    # the 30 OXTS values; poses use the first 6


def test_oxts_poses_follow_the_devkit_conversion():
    from ocgf.datasets.kitti_raw import oxts_poses
    T = oxts_poses(np.array([oxts_row(), oxts_row(lon=LON0 + 10 * METRE_LON, alt=2.0),
                             oxts_row(yaw=np.pi / 2)]))
    assert np.allclose(T[0], np.eye(4))                                   # the first pose is the origin
    assert np.allclose(T[1][:3, 3], [10.0, 0.0, 2.0], atol=1e-6) and np.allclose(T[1][:3, :3], np.eye(3))
    assert np.allclose(T[2][:3, :3] @ [1, 0, 0], [0, 1, 0], atol=1e-12)    # yaw 90 deg: forward points north (+y)


def write_imu_calib(folder, T=(0.0, 0.0, 0.0), yaw_deg=0.0):
    a = np.radians(yaw_deg)                                               # a calibration turned by yaw_deg (a test error)
    R = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    (folder / "calib_imu_to_velo.txt").write_text("calib_time: 25-May-2012 16:47:16\n" + _line("R", R.ravel())
                                                 + _line("T", T))


def test_poses_are_the_imu_poses_through_the_imu_to_velodyne_calibration(tmp_path):
    drive = make_drive(tmp_path, frames=(0, 1), scans=(0, 1))
    write_imu_calib(drive.parent, T=(-0.8, 0.3, -0.8))                   # IMU -> Velodyne: the IMU sits below, behind
    (drive / "oxts" / "data").mkdir(parents=True)
    for f, lon in ((0, LON0), (1, LON0 + 5 * METRE_LON)):
        (drive / "oxts" / "data" / f"{f:010d}.txt").write_text(" ".join(map(str, oxts_row(lon=lon))))
    seq = KittiRawSequence(drive)
    assert seq.posed_frames().tolist() == [0, 1] and seq.scan_frames() == [0, 1]
    assert np.allclose(seq.T_world_lidar(0)[:3, 3], [0.8, -0.3, 0.8])    # the Velodyne in the first IMU frame
    assert np.allclose(seq.T_world_lidar(1)[:3, 3] - seq.T_world_lidar(0)[:3, 3], [5.0, 0.0, 0.0], atol=1e-6)
    with pytest.raises(KeyError):
        seq.T_world_lidar(7)


def test_the_heading_correction_turns_the_travelled_displacement(tmp_path):
    drive = make_drive(tmp_path, frames=(0, 1), scans=(0, 1))
    write_imu_calib(drive.parent, T=(-0.8, 0.3, -0.8))
    (drive / "oxts" / "data").mkdir(parents=True)
    for f, lon in ((0, LON0), (1, LON0 + 5 * METRE_LON)):
        (drive / "oxts" / "data" / f"{f:010d}.txt").write_text(" ".join(map(str, oxts_row(lon=lon))))
    seq = KittiRawSequence(drive, track_yaw_deg=1.0)
    rel = np.linalg.inv(seq.T_world_lidar(0)) @ seq.T_world_lidar(1)
    a = np.radians(1.0)
    assert np.allclose(rel[:3, 3], [5 * np.cos(a), 5 * np.sin(a), 0.0], atol=1e-6)    # turned 1 deg to the left
    assert np.allclose(rel[:3, :3], np.eye(3), atol=1e-12)                             # the scan's own heading kept
    seq.track_yaw_deg = 0.0
    rel = np.linalg.inv(seq.T_world_lidar(0)) @ seq.T_world_lidar(1)
    assert np.allclose(rel[:3, 3], [5.0, 0.0, 0.0], atol=1e-6)
    staged = KittiRawSequence(drive, track_yaw_deg=-0.4).staged([0, 1], tmp_path / "stage", threads=2,
                                                                log=lambda *a: None, images=False)
    assert staged.track_yaw_deg == -0.4 and not (staged.drive / "image_02").exists()
    assert staged.scan_frames() == [0, 1]


def lane_drive(root, n=110, imu_yaw_deg=0.0):
    """The synthetic road of test_lane_teacher (two lane lines, 1 m per frame east) as a KITTI raw drive under root:
    OXTS poses, scans, black images and the calibration (imu_yaw_deg: the IMU calibration turned by that much, an
    error the scans do not have)."""
    from test_lane_teacher import FakeDrive
    fake = FakeDrive(n=n)
    fake.gain[:] = 1.0                       # rings recovered from this synthetic point order do not match its rings
    drive = make_drive(root, frames=(), scans=())
    write_imu_calib(drive.parent, yaw_deg=imu_yaw_deg)
    for sub in ("oxts", "velodyne_points", "image_02"):
        (drive / sub / "data").mkdir(parents=True, exist_ok=True)
    black = Image.fromarray(np.zeros((H, W, 3), np.uint8))
    for f in range(fake.n):
        (drive / "oxts" / "data" / f"{f:010d}.txt").write_text(" ".join(map(str, oxts_row(lon=LON0 + f * METRE_LON))))
        fake.points(f)[:, :4].astype(np.float32).tofile(drive / "velodyne_points" / "data" / f"{f:010d}.bin")
        black.save(drive / "image_02" / "data" / f"{f:010d}.png")
    return drive


def test_the_lane_teacher_runs_on_a_raw_drive_with_oxts_poses(tmp_path):
    """The synthetic road of test_lane_teacher as a KITTI raw drive (1 m per frame east), labelled through
    run_lane_teacher.py --kitti-raw with staging, as notebook 10 runs it."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_lane_teacher
    from test_lane_teacher import LINE_Y
    from ocgf.teachers.lane.label import LANE_GRID, load_result

    lane_drive(tmp_path / "input")
    out = tmp_path / "out"
    run_lane_teacher.main(["--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE, "--out", str(out),
                           "--frames", "30-30", "--qa", "1", "--stage-dir", str(tmp_path / "stage"), "--threads", "4",
                           "--track-yaw-deg", "0"])     # the synthetic IMU calibration is exact; the file holds 0042's real +0.5
    r = load_result(out / DRIVE / "0000000030.npz")
    _, ys = LANE_GRID.centers()
    xs, _ = LANE_GRID.centers()
    near = (xs > 5) & (xs < 40)
    line = np.abs(ys + LINE_Y) <= LANE_GRID.res / 2 + 1e-9
    on_line = r["paint"][np.ix_(near, line)].astype(np.float32).max(1)       # NaN: a cell ignored as uncertain
    assert r["status"] == "ok" and np.isfinite(on_line).mean() > 0.9 and np.nanmedian(on_line) > 0.8
    assert r["ego_status"] == "ok" and (out / DRIVE / "qa" / "0000000030.png").exists()
    import json
    m = json.loads((out / DRIVE / "manifest.json").read_text())
    assert m["dataset"] == "kitti_raw" and m["poses"] == "oxts" and m["frames"] == 1 and m["track_yaw_deg"] == 0.0


def test_the_heading_estimate_finds_a_turned_imu_calibration(tmp_path):
    """A drive whose IMU calibration is turned 0.6 deg (the scans are not): the accumulated paint turns and smears;
    estimate_track_yaw.py, LiDAR only, finds the correction (-0.6 deg) that makes it sharp again."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import estimate_track_yaw
    lane_drive(tmp_path / "input", n=70, imu_yaw_deg=0.6)
    cfg = tmp_path / "lane.yaml"
    cfg.write_text("window_back: 10.0\nwindow_ahead: 40.0\nneighbour_step: 2.0\nsearch_margin: 2.0\n")
    out = tmp_path / "out"
    estimate_track_yaw.main(["--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE, "--frames", "2",
                             "--config", str(cfg), "--max-deg", "1.0", "--step-deg", "0.2", "--figures", "1",
                             "--out", str(out)])
    s = json.loads((out / "summary.json").read_text())
    assert s["estimate_deg"] == pytest.approx(-0.6, abs=0.21)
    assert s["sharpness_rel"][s["grid_deg"].index(s["estimate_deg"])] > 1.05      # clearly sharper than uncorrected
    assert (out / "curves.png").exists() and len(list((out / "frames").glob("*.png"))) == 1


def test_the_lane_teacher_reads_the_heading_correction(tmp_path):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_lane_teacher
    table = tmp_path / "corrections.yaml"
    table.write_text("# comment\n" + DRIVE + ":\n  track_yaw_deg: 0.35\n")
    assert run_lane_teacher.track_yaw_for(DRIVE, None, table) == 0.35
    assert run_lane_teacher.track_yaw_for(DRIVE, -0.2, table) == -0.2              # the command line wins
    assert run_lane_teacher.track_yaw_for("other_drive", None, table) == 0.0
    assert run_lane_teacher.track_yaw_for(DRIVE, None, tmp_path / "missing.yaml") == 0.0
    assert run_lane_teacher.track_yaw_for(DRIVE, None) == 0.5                        # the committed file (2026-12-12)
    assert run_lane_teacher.track_yaw_for("2011_09_26_drive_0001_sync", None) == 0.0  # a drive without an entry


def test_the_frame_index_and_a_distance_rule_split_come_from_the_oxts_poses(tmp_path):
    from ocgf.datasets.splits import from_ranges, resolve_rule
    seq = KittiRawSequence(lane_drive(tmp_path / "input", n=40))
    idx = seq.index
    assert idx["frame"].tolist() == list(range(40)) and idx["usable"].all()
    assert np.allclose(idx["odometer_m"], np.arange(40.0), atol=1e-6)        # 1 m per frame
    rule = {"name": "t", "sequence": DRIVE, "rule": {"kind": "distance", "fractions": [0.75, 0.25],
                                                    "names": ["train", "val"], "buffer_m": 4.0, "revisit_m": 0.0}}
    a, b = resolve_rule(rule, idx), resolve_rule(rule, KittiRawSequence(seq.drive).index)
    assert a["splits"] == b["splits"] and a["sha256"] == b["sha256"]         # the same drive, the same frames
    train, val = from_ranges(a["splits"]["train"]), from_ranges(a["splits"]["val"])
    assert train.max() < 29.25 - 2 and val.min() > 29.25 + 2 and train.min() == 0 and val.max() == 39
    assert resolve_rule({"name": "plain", "train": ["x"]}, idx) == {"name": "plain", "train": ["x"]}


def test_lane_only_training_runs_on_a_raw_drive_without_road_labels(tmp_path, monkeypatch):
    """Notebook 07 with SOURCE = "kitti_raw": the lane teacher's labels on a KITTI raw drive, a distance-rule split and
    an E0c checkpoint to start from; the records carry no road targets and the run records its resolved split."""
    import json
    import shutil
    import sys
    from pathlib import Path
    import torch
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "scripts"))
    import run_lane_teacher
    import train_student
    from ocgf.models.student import Student
    from ocgf.training.experiment import load_config, resolve
    from ocgf.training.targets import load_record
    from ocgf.training.train import trainable_state

    lane_drive(tmp_path / "input")
    labels = tmp_path / "lanes"
    for frames in ("30-31", "95-95"):
        run_lane_teacher.main(["--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE, "--out", str(labels),
                               "--frames", frames, "--all-frames", "--qa", "0"])
    cfg = load_config(repo / "configs" / "student" / "e0_concat.yaml")
    cfg["model"]["backbone"] = "stub"
    (tmp_path / "e0" / "ckpt").mkdir(parents=True)
    torch.manual_seed(0)
    torch.save({"model": trainable_state(Student(resolve(cfg).model)), "epoch": 0, "epochs": 1},
               tmp_path / "e0" / "ckpt" / "last.pt")
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"name": "raw_test", "sequence": DRIVE, "rule": {
        "kind": "distance", "fractions": [0.8, 0.2], "names": ["train", "val"], "buffer_m": 10.0, "revisit_m": 0.0}}))
    common = ["--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE, "--lane-labels", str(labels),
              "--split", str(split), "--records", str(tmp_path / "records"), "--backbone", "stub", "--workers", "0",
              "--batch-size", "1", "--device", "cpu"]
    with pytest.raises(SystemExit, match="lane path only"):          # KITTI raw never trains the free-space model
        train_student.main(["--config", str(repo / "configs" / "student" / "l1_lanes.yaml"), "--out",
                            str(tmp_path / "refused"), *common])
    out = tmp_path / "run"
    train_student.main(["--config", str(repo / "configs" / "student" / "l1_lanes_frozen.yaml"), "--out", str(out),
                        "--init-from", str(tmp_path / "e0"), "--smoke", "2", "--stage-dir", str(tmp_path / "stage"),
                        "--threads", "4", *common])
    m = json.loads((out / "manifest.json").read_text())
    assert m["dataset"] == "kitti_raw" and m["road_labels"] is None and m["frames"] == {DRIVE: {"train": 2, "val": 1}}
    assert m["split_resolved"]["splits"]["val"] == [[93, 109]] and len(m["split_resolved"]["sha256"]) == 64
    lane = m["lane_labels"][DRIVE]                                    # the source labels and what made them, not only
    assert lane["source"] == str(labels / DRIVE) and lane["teacher"] == "v1, LiDAR only"   # the staged copy read
    assert lane["read_from"] == str(tmp_path / "stage" / "lane_labels" / DRIVE) and lane["frames"] == 1  # last call
    assert "lane teacher v1, LiDAR only" in (out / "train.log").read_text()
    rec_dir = tmp_path / "records" / DRIVE
    assert json.loads((rec_dir / "config.json").read_text())["road_labels"] is None
    rec = load_record(rec_dir / "0000000030.npz")
    assert np.isnan(rec["road_t"]).all() and not (rec["occ_t"] == 0).any()   # no road targets, so no negatives
    assert (out / "ckpt" / "last.pt").exists()

    # the demo of the run on its val part only (the ranges resolved at training, read from its manifest)
    import predict
    (tmp_path / "splits").mkdir()
    shutil.copy(split, tmp_path / "splits" / "raw_test.json")
    monkeypatch.setattr(predict, "SPLITS_DIR", tmp_path / "splits")      # the repo's split files live in configs/splits
    predict.main(["--run", str(out), "--kitti-raw", str(tmp_path / "input"), "--sequence", DRIVE, "--split-part", "val",
                  "--max-frames", "2", "--out", str(tmp_path / "demo"), "--backbone", "stub", "--workers", "0",
                  "--batch-size", "2", "--device", "cpu"])
    pm = json.loads((tmp_path / "demo" / "manifest.json").read_text())
    assert pm["split_part"] == "val" and pm["frames"] == [93, 94, 2]
    maps = np.load(tmp_path / "demo" / "maps" / "0000000093.npz")
    assert {"p_lane", "p_ego", "c_free"} <= set(maps.files)
