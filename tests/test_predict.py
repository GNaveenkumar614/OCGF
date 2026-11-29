"""The demo script's helpers: free-road decision, BEV colours, cell ground points back in the original image."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import predict  # noqa: E402


def test_free_road_needs_road_and_neither_occupied_nor_unknown():
    road = np.array([[0.9, 0.9, 0.9, 0.2]])
    occ = np.array([[0.1, 0.8, 0.1, 0.1]])
    unk = np.array([[0.1, 0.1, 0.7, 0.1]])
    probs = {"road": road, "occ": occ, "unk": unk}
    assert predict.d_free(probs).tolist() == [[True, False, False, False]]
    colours = predict.bev_classes(probs)
    assert tuple(colours[0, 0]) == predict.FREE and tuple(colours[0, 1]) == predict.OCCUPIED
    assert tuple(colours[0, 2]) == predict.UNKNOWN and tuple(colours[0, 3]) == predict.OTHER


def test_cell_ground_points_go_back_to_the_original_image():
    from ocgf.datasets.student_sample import IMAGE_H, IMAGE_W
    u_px, v_px = 700.0, 300.0                                   # a pixel of the cropped image
    g = np.array([[[2 * (u_px + 0.5) / IMAGE_W - 1, 2 * (v_px + 0.5) / IMAGE_H - 1], [-2.0, -2.0]]])
    u, v = predict.image_points(g, crop_left=4)
    assert u[0, 0] == u_px + 4 and v[0, 0] == v_px and np.isnan(u[0, 1])


def _two_sample_batch(grid, clouds):
    """A batch of point features as collate() builds it: concatenated, cell indices offset per sample."""
    import torch
    from ocgf.datasets.student_sample import point_features
    n_cells = grid.shape[0] * grid.shape[1]
    feats, cells = zip(*(point_features(c, np.zeros(grid.shape), grid) for c in clouds))
    return {"pt_feats": torch.from_numpy(np.concatenate(feats)),
            "pt_cell": torch.from_numpy(np.concatenate([c + b * n_cells for b, c in enumerate(cells)]))}


def test_lidar_view_recovers_each_samples_points_from_the_features():
    from ocgf.geometry.bev_grid import BEVGrid
    grid = BEVGrid()
    a = np.array([[12.4, -1.5, -1.6, 0.3], [30.0, 5.0, 0.4, 0.5], [-3.0, 0.0, -1.7, 0.1]])    # last: behind, cropped
    b = np.array([[5.0, 19.9, 1.0, 0.2]])
    batch = _two_sample_batch(grid, [a, b])
    xyz, height, cell = predict.batch_points(batch, 0, grid)
    assert np.allclose(xyz, a[:2, :3], atol=1e-4) and np.allclose(height, a[:2, 2], atol=1e-4)  # z_g = 0 here
    assert cell[0] == 49 * grid.shape[1] + 74                                   # (12.4, -1.5) m -> cell (49, 74)
    xyz, _, cell = predict.batch_points(batch, 1, grid)
    assert np.allclose(xyz, b[:, :3], atol=1e-4) and 0 <= cell[0] < grid.shape[0] * grid.shape[1]


def test_the_chase_camera_looks_ahead_with_left_on_the_left_and_up_on_top():
    w, h = predict.CHASE_SIZE
    u, v, depth = predict.chase_view([predict.CHASE_TARGET, (17.0, 5.0, -1.73), (17.0, 0.0, 2.0), (-30.0, 0.0, 20.0)])
    assert np.isclose(u[0], w / 2) and np.isclose(v[0], h / 2)
    assert u[1] < u[0] and v[2] < v[0]                       # left of the target is left, higher is up in the image
    assert depth[3] < 0 and np.isnan(u[3])                   # behind the virtual camera: not drawn


def test_scan_points_take_their_cells_prediction_and_only_ground_points_are_free_road():
    probs = {"road": np.array([[0.9, 0.9, 0.2]]), "occ": np.array([[0.1, 0.9, 0.1]]), "unk": np.array([[0.1, 0.1, 0.9]])}
    colours = predict.point_colours(probs, np.array([0, 0, 1, 2]), np.array([0.05, 1.5, 0.8, 0.0]))
    assert [tuple(c) for c in colours] == [predict.FREE, predict.OTHER, predict.OCCUPIED, predict.UNKNOWN]


def test_cell_ground_is_exact_where_points_fall_and_nearest_elsewhere():
    from ocgf.geometry.bev_grid import BEVGrid
    grid = BEVGrid(x_max=1.0, y_min=-0.5, y_max=0.5)                                  # 4 x 4 cells
    xyz = np.array([[0.1, -0.4, -1.0]])
    z_g = predict.cell_ground(xyz, np.array([0.2]), np.array([0]), grid, (0.0, 0.0, -1.73))
    assert np.allclose(z_g, -1.2)
    z_g = predict.cell_ground(np.zeros((0, 3)), np.zeros(0), np.zeros(0, np.int64), grid, (0.0, 0.0, -1.73))
    assert np.allclose(z_g, -1.73)


def test_the_lidar_view_is_drawn(tmp_path):
    from ocgf.geometry.bev_grid import BEVGrid
    grid = BEVGrid()
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0, 50, 500), rng.uniform(-20, 20, 500), rng.uniform(-1.8, 1.0, 500),
                           rng.uniform(0, 1, 500)])
    xyz, height, cell = predict.batch_points(_two_sample_batch(grid, [pts]), 0, grid)
    probs = {k: rng.uniform(0, 1, grid.shape) for k in ("road", "occ", "unk")}
    predict.draw_lidar_frame(tmp_path / "f.png", "test", probs, xyz, height, cell, grid, (0.0, 0.0, -1.73))
    assert (tmp_path / "f.png").stat().st_size > 10000


def _run_with_split(tmp_path, split: dict, resolved=None):
    import json
    splits_dir, run = tmp_path / "splits", tmp_path / "run"
    splits_dir.mkdir(parents=True)
    run.mkdir(parents=True)
    (splits_dir / f"{split['name']}.json").write_text(json.dumps(split))
    m = {"split": split["name"], **({"split_resolved": {"sha256": "x", "splits": resolved, "report": {}}}
                                    if resolved else {})}
    (run / "manifest.json").write_text(json.dumps(m))
    return run, splits_dir


def test_split_part_takes_a_rule_splits_frames_from_the_runs_manifest(tmp_path):
    import pytest
    rule = {"name": "raw_lanes", "sequence": "2011_10_03_drive_0042_sync", "rule": {"kind": "distance"}}
    run, sd = _run_with_split(tmp_path, rule, {"train": [[0, 80]], "val": [[93, 109]]})
    val = predict.run_split_frames(run, "2011_10_03_drive_0042_sync", "val", sd)
    assert val.tolist() == list(range(93, 110))
    with pytest.raises(SystemExit, match="no 'test' part"):
        predict.run_split_frames(run, "2011_10_03_drive_0042_sync", "test", sd)
    with pytest.raises(SystemExit, match="no 'val' part"):                     # another drive: never all its frames
        predict.run_split_frames(run, "2013_05_28_drive_0000_sync", "val", sd)
    run, sd = _run_with_split(tmp_path / "old", rule)                          # trained before the rule was resolved
    with pytest.raises(SystemExit, match="no resolved frames"):
        predict.run_split_frames(run, "2011_10_03_drive_0042_sync", "val", sd)


def test_split_part_reads_a_frozen_split_file_named_by_the_run(tmp_path):
    import pytest
    frames = {"name": "dev", "sequence": "d0", "splits": {"train": [[0, 9]], "val": [[20, 24]], "test": [[40, 41]]}}
    run, sd = _run_with_split(tmp_path, frames)
    assert predict.run_split_frames(run, "d0", "test", sd).tolist() == [40, 41]
    drives = {"name": "paper", "train": ["d0"], "val": ["d6"], "test": ["d9", "d10"]}
    run, sd = _run_with_split(tmp_path / "paper", drives)
    assert predict.run_split_frames(run, "d9", "test", sd) is None             # the whole test drive
    with pytest.raises(SystemExit, match="not in the 'test' part"):
        predict.run_split_frames(run, "d0", "test", sd)
