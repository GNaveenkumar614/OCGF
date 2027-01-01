"""Run a trained student on any frames of a drive, without ground truth: D_free maps, overlays and a video.

    python scripts/predict.py --run /kaggle/input/ocgf-runs-e0-s0/dev_e0_concat_s0 --input-root /kaggle/input \
        --sequence 2013_05_28_drive_0000_sync --frames 10354-10653 --out /kaggle/working/demo --video
    python scripts/predict.py --run runs/dev_e0_concat --dataset-map data/kitti360_dev/dev_sample/dataset_map.yaml \
        --out data/demo --backbone stub --workers 0 --video
    python scripts/predict.py --run /kaggle/input/ocgf-runs-e0-s0/dev_e0_concat_s0 --kitti-raw /kaggle/input \
        --sequence 2011_10_03_drive_0042_sync --frames 0-299 --out /kaggle/working/demo --video

Drives: a prepared KITTI-360 drive (--input-root or --dataset-map), or a KITTI raw drive read in place (--kitti-raw:
the drive folder, or a folder to search for --sequence; camera image_02; ocgf.datasets.kitti_raw). KITTI raw drives
have no MTrans detections yet, so they take runs without objects.

The model sees only what it sees at inference: the image, the scan, the calibration (and, for object runs, the drive's
MTrans detections from --objects). Nothing is read from the ground truth, so any drive and any frame works.
Frames: the drive's stored usable frames, optionally within --frames A-B, every --every-th, at most --max-frames
(the default demo: consecutive frames give a smooth video). --split-part val (or test) keeps only the frames of that
part of the split the run trained with, so a demo never shows training frames: the ranges resolved at training time
(a rule split such as kitti_raw_0042_lanes_v1, from the run's manifest.json) or the split file the manifest names.

Writes <out>/maps/<frame>.npz (float16 p_road, p_occ, p_unk; bool d_free = p_road >= t, p_occ < t, p_unk < t, as in
the evaluation), <out>/frames/<frame>.png (the camera image with the predicted free road and occupancy drawn at
ground level, and the BEV map), <out>/demo.gif (and demo.mp4 when ffmpeg is installed) with --video, manifest.json.
A lane model (branch lanes/v1) also writes p_lane (0.125 m), p_ego and c_free (the ego-lane free corridor,
d_free and p_ego >= t) to the maps, and draws road markings (yellow) and the ego lane (cyan) on the overlay.
With --lidar-view also <out>/lidar/<frame>.png: the scan points the model saw (after any perturbation), coloured by
their cell's prediction, from a virtual camera behind and above the car and from the top; demo_lidar.gif/.mp4 with
--video.

Lane 1 (--lane1, a lane model; branch lanes/ego-lane-1; ocgf/evaluation/lane1.py): the lane the car drives in, picked
from p_ego (the connected region ahead of the car, reaching at least 5 m beyond 5.3 m ahead, where the lane teacher can
first label "no lane" (rule D, --lane1-decide-from), and 2.2-5 m wide), with the scan's road-surface points in it.
<out>/lane1/<frame>.png: the camera image with lane 1 shaded, its road points and a "1" (or "no marked lane" when the
model sees none, with the reason when its region ends too close to the car; "no lane 1" with the reason and the
measured size when its region fails a limit), the BEV prediction with lane 1's outline, and the scan from the top with
lane 1's road points coloured. All three show the predicted road markings (p_lane >= 0.5, yellow), and the measured
region of a frame without lane 1 dashed (cyan dots on the image), so the reason can be seen: the width is measured on
the ego head's region, not between markings. <out>/lane1.jsonl: one line per frame (status, reason, length, the length
beyond 5.3 m, width, the polygon in BEV metres and in image pixels, the road-point count). The maps get
lane1_mask and lane1_points (the highlighted points, LiDAR frame); demo_lane1.gif/.mp4 with --video. Predictions only:
lane 1 has no ground truth, so nothing here is a metric.
"""
import argparse
import dataclasses
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from matplotlib.figure import Figure
from PIL import Image
from scipy.ndimage import distance_transform_edt

from ocgf.datasets.kitti360 import Kitti360Sequence, stage_drive
from ocgf.datasets.kitti_raw import KittiRawSequence
from ocgf.datasets.locate import describe_prepared, find_kitti_raw, find_object_file, prepared_drive
from ocgf.datasets.objects import read_object_file
from ocgf.datasets.splits import from_ranges
from ocgf.datasets.student_sample import IMAGE_H, IMAGE_W
from ocgf.evaluation.lane1 import Lane1Config, export_row, image_polygon, road_points, select_lane1
from ocgf.evaluation.perturb import parse_spec
from ocgf.geometry.bev_grid import BEVGrid
from ocgf.geometry.ground import plane_z
from ocgf.geometry.projection import project
from ocgf.models.student import HEADS, Student
from ocgf.training.data import ScanFrames, collate, to_device
from ocgf.training.experiment import resolve
from ocgf.training.train import load_trainable_state
from ocgf.utils.provenance import write_manifest

FREE, OCCUPIED, UNKNOWN, OTHER = (0.18, 0.75, 0.30), (0.88, 0.20, 0.20), (0.22, 0.22, 0.25), (0.62, 0.62, 0.62)
LANE_PAINT, EGO_LANE = (1.0, 0.85, 0.0), (0.0, 0.8, 1.0)
LANE_HEADS = ("lane", "ego")                     # extra outputs of a lane model, as probabilities
# the LiDAR view's virtual camera (LiDAR frame, m): 12 m behind and 15 m above the LiDAR, looking at the road 14 m ahead
CHASE_EYE, CHASE_TARGET, CHASE_FOCAL, CHASE_SIZE = (-12.0, 0.0, 15.0), (14.0, 0.0, -1.73), 700.0, (1600, 720)
GROUND_M = 0.3                                   # points this close to z_g are ground (as the occluder floor of 0.3 m)
SPLITS_DIR = Path(__file__).resolve().parents[1] / "configs" / "splits"


def run_split_frames(run: Path, sequence: str, part: str, splits_dir: Path | None = None) -> np.ndarray | None:
    """The frames of `sequence` in `part` of the split the run trained with (--split-part); None: the whole drive.

    A rule split (resolved on the drive at training time) is read from the run's manifest.json; any other split from
    the split file the manifest names. Stops when the drive is not in that part: a demo must not fall back to every
    frame, training frames included."""
    path = run / "manifest.json"
    if not path.exists():
        raise SystemExit(f"--split-part: {path} is missing (every train_student output folder has one)")
    m = json.loads(path.read_text())
    name, resolved = m.get("split"), m.get("split_resolved")
    if isinstance(name, list):                                 # a mixed run: each drive had its own split
        by_drive = m.get("splits_by_drive") or {}
        if sequence not in by_drive:
            raise SystemExit(f"--split-part: drive {sequence} was not trained in this run (its drives: "
                             f"{sorted(by_drive)})")
        name, resolved = by_drive[sequence], (resolved or {}).get(by_drive[sequence])
    splits_dir = splits_dir or SPLITS_DIR
    split_file = splits_dir / f"{name}.json"
    if not name or not split_file.exists():
        raise SystemExit(f"--split-part: the run's split {name!r} is not in {splits_dir}")
    split = json.loads(split_file.read_text())
    if "rule" in split:
        if not resolved:
            raise SystemExit(f"--split-part: split {name} is a rule and the run's manifest has no resolved frames "
                             "(trained before 2026-11-28?): pass --frames with the val range from its train.log")
        split = {**split, "splits": resolved["splits"]}
    if "splits" in split:                                      # frame-level split of one drive
        if split.get("sequence") != sequence or part not in split["splits"]:
            raise SystemExit(f"--split-part: drive {sequence} has no '{part}' part in split {name} "
                             f"(it splits {split.get('sequence')} into {sorted(split['splits'])})")
        return from_ranges(split["splits"][part])
    if sequence not in split.get(part, []):                    # drive-level split
        raise SystemExit(f"--split-part: drive {sequence} is not in the '{part}' part of split {name} "
                         f"({split.get(part)})")
    return None


def d_free(probs: dict, t: float = 0.5) -> np.ndarray:
    return (probs["road"] >= t) & (probs["occ"] < t) & (probs["unk"] < t)


def bev_classes(probs: dict, t: float = 0.5) -> np.ndarray:
    """[nx, ny, 3] colours: free road green, occupied red, unknown dark grey, the rest (seen, not free) light grey."""
    img = np.empty(probs["road"].shape + (3,))
    img[:] = OTHER
    img[probs["unk"] >= t] = UNKNOWN
    img[(probs["occ"] >= t) & (probs["unk"] < t)] = OCCUPIED
    img[d_free(probs, t)] = FREE
    return img


def image_points(grid_uv: np.ndarray, crop_left: int):
    """Pixel coordinates in the original image of each cell's ground point (NaN where it is not in view)."""
    u = (grid_uv[..., 0] + 1) * IMAGE_W / 2 - 0.5 + crop_left
    v = (grid_uv[..., 1] + 1) * IMAGE_H / 2 - 0.5
    outside = (np.abs(grid_uv) > 1).any(axis=-1)
    return np.where(outside, np.nan, u), np.where(outside, np.nan, v)


def marking_layer(ax, probs, grid: BEVGrid, t: float, colour, zorder: float = 1.5):
    """The predicted road markings (p_lane >= t, on the finer lane grid) as an opaque layer on a BEV axes (y left on
    the x axis, reversed; x ahead up), transparent elsewhere."""
    lane_grid = BEVGrid(grid.x_min, grid.x_max, grid.y_min, grid.y_max, grid.res * probs["road"].shape[0]
                        / probs["lane"].shape[0])
    rgba = np.zeros(probs["lane"].shape + (4,))
    rgba[probs["lane"] >= t] = tuple(colour) + (1.0,)
    ax.imshow(BEVGrid.to_display(rgba.transpose(2, 0, 1)).transpose(1, 2, 0), interpolation="nearest",
              extent=(lane_grid.y_max, lane_grid.y_min, lane_grid.x_min, lane_grid.x_max), zorder=zorder)


def draw_frame(path, title, image, probs, grid_uv, grid: BEVGrid, crop_left: int, t: float = 0.5,
               focal_px: float = 552.0, lane_uv=None):
    fig = Figure(figsize=(16, 4.6))
    ax = fig.add_axes([0.005, 0.02, 0.76, 0.9])
    scale = 0.76 * 16 * 72 / image.shape[1]                 # points per image pixel in this figure
    ax.imshow(image)
    u, v = image_points(grid_uv, crop_left)
    xs, ys = grid.center_grid()
    dist = np.hypot(xs, ys)
    free, occ = d_free(probs, t), (probs["occ"] >= t) & (probs["unk"] < t)
    for mask, colour in ((free, FREE), (occ, OCCUPIED)):
        sel = mask & np.isfinite(u)
        side = focal_px * grid.res / np.maximum(dist[sel], 1.0) * scale   # a cell's projected width, in points
        ax.scatter(u[sel], v[sel], s=np.clip(side, 1.0, 40.0) ** 2, c=[colour], marker="s", alpha=0.30,
                   linewidths=0)
    if "ego" in probs:                                       # a lane model: the ego lane, then the markings on top
        sel = (probs["ego"] >= t) & np.isfinite(u)
        ax.scatter(u[sel], v[sel], s=4, c=[EGO_LANE], marker="o", alpha=0.6, linewidths=0)
    if "lane" in probs and lane_uv is not None:
        lu, lv = image_points(lane_uv, crop_left)
        sel = (probs["lane"] >= t) & np.isfinite(lu)
        ax.scatter(lu[sel], lv[sel], s=3, c=[LANE_PAINT], marker="s", alpha=0.9, linewidths=0)
    ax.set_xlim(-0.5, image.shape[1] - 0.5)
    ax.set_ylim(image.shape[0] - 0.5, -0.5)
    ax.axis("off")
    ax.set_title(title, fontsize=10, loc="left")
    bx = fig.add_axes([0.79, 0.12, 0.2, 0.8])
    bx.imshow(BEVGrid.to_display(bev_classes(probs, t).transpose(2, 0, 1)).transpose(1, 2, 0),
              extent=(grid.y_max, grid.y_min, grid.x_min, grid.x_max), interpolation="nearest")
    bx.plot([0], [0.6], marker="^", ms=9, color="white", mec="black")              # the ego car, facing up
    title = "BEV: free road green, occupied red, unknown dark"
    if "lane" in probs:
        marking_layer(bx, probs, grid, t, LANE_PAINT)
        title += ";\nmarkings yellow, ego lane cyan"
    if "ego" in probs and (probs["ego"] >= t).any():
        gx, gy = grid.center_grid()
        bx.contour(gy, gx, probs["ego"], levels=[t], colors=[EGO_LANE], linewidths=1.0)
    bx.set_xlim(grid.y_max, grid.y_min)
    bx.set_ylim(grid.x_min, grid.x_max)
    bx.set_title(title, fontsize=8)
    bx.tick_params(labelsize=7)
    bx.set_xlabel("y (m, left)", fontsize=7)
    bx.set_ylabel("x (m, ahead)", fontsize=7)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)


def batch_points(batch: dict, i: int, grid: BEVGrid):
    """(xyz [N, 3], height above z_g [N], flat cell index [N]) of sample i's scan points inside the grid, recovered
    from the model's point features (x/x_max, y/y_extent, z, intensity, height above z_g, ...)."""
    n_cells = grid.shape[0] * grid.shape[1]
    cell = batch["pt_cell"].numpy()
    sel = cell // n_cells == i
    f = batch["pt_feats"].numpy()[sel].astype(np.float64)
    xyz = np.column_stack([f[:, 0] * grid.x_max, f[:, 1] * max(abs(grid.y_min), grid.y_max), f[:, 2]])
    return xyz, f[:, 4], cell[sel] - i * n_cells


def cell_ground(xyz, height, cell, grid: BEVGrid, plane) -> np.ndarray:
    """[nx, ny] ground height z_g: exact in cells with points (z - height), the nearest such cell elsewhere."""
    n = np.bincount(cell, minlength=grid.shape[0] * grid.shape[1]).reshape(grid.shape)
    if not n.any():
        return plane_z(plane, *grid.center_grid())
    z_g = np.zeros(grid.shape)
    z_g.flat[cell] = xyz[:, 2] - height
    _, (ix, iy) = distance_transform_edt(n == 0, return_indices=True)
    return z_g[ix, iy]


def chase_view(points, eye=CHASE_EYE, target=CHASE_TARGET, focal=CHASE_FOCAL, size=CHASE_SIZE):
    """(u, v, depth) of points [N, 3] (LiDAR frame) in the virtual camera behind the car; depth <= 0 is behind it."""
    eye = np.asarray(eye, np.float64)
    fwd = np.asarray(target, np.float64) - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    rel = np.asarray(points, np.float64) - eye
    depth = rel @ fwd
    d = np.where(depth > 0.1, depth, np.nan)
    return size[0] / 2 + focal * (rel @ right) / d, size[1] / 2 + focal * (rel @ down) / d, depth


def point_colours(probs: dict, cell, height, t: float = 0.5) -> np.ndarray:
    """[N, 3] colours of scan points by their cell's prediction: ground points of free cells green, points of occupied
    cells red, of unknown cells dark grey, the rest (above free road, or in cells seen but not free) light grey."""
    flat = {k: probs[k].reshape(-1)[cell] for k in HEADS}
    colours = np.empty((len(cell), 3))
    colours[:] = OTHER
    colours[flat["unk"] >= t] = UNKNOWN
    colours[(flat["occ"] >= t) & (flat["unk"] < t)] = OCCUPIED
    colours[d_free(flat, t) & (height < GROUND_M)] = FREE
    return colours


def scatter_by_size(ax, u, v, side, colour, **kw):
    """Markers of per-point size (side, in points) rounded to half octaves, one scatter per size, small (far) first:
    markers of one size and colour take matplotlib's fast path, per-point sizes or colours the slow one."""
    level = np.round(2 * np.log2(side)) / 2
    for lv in np.unique(level):
        m = level == lv
        ax.scatter(u[m], v[m], s=(2.0 ** lv) ** 2, c=[colour], linewidths=0, **kw)


def draw_lidar_frame(path, title, probs, xyz, height, cell, grid: BEVGrid, plane, t: float = 0.5,
                     max_points: int = 80000):
    """The LiDAR view: predicted free-road and occupied cells drawn on the ground surface and the scan points coloured
    by their cell's prediction, from the virtual camera behind the car (left) and from the top (right)."""
    if len(xyz) > max_points:                                  # an even thinning, for drawing speed only
        keep = np.linspace(0, len(xyz) - 1, max_points).astype(np.int64)
        xyz, height, cell = xyz[keep], height[keep], cell[keep]
    colours = point_colours(probs, cell, height, t)
    w, h = CHASE_SIZE
    fig = Figure(figsize=(16, 5.6))
    ax = fig.add_axes([0.005, 0.02, 0.70, 0.9])
    scale = 0.70 * 16 * 72 / w                                 # points per virtual-camera pixel in this figure
    ax.set_facecolor((0.97, 0.97, 0.98))
    xs, ys = grid.center_grid()
    z_g = cell_ground(xyz, height, cell, grid, plane)
    free, occ = d_free(probs, t), (probs["occ"] >= t) & (probs["unk"] < t)
    for mask, colour in ((free, FREE), (occ, OCCUPIED)):
        u, v, depth = chase_view(np.column_stack([xs[mask], ys[mask], z_g[mask]]))
        side = CHASE_FOCAL * grid.res / np.maximum(depth, 1.0) * scale
        scatter_by_size(ax, u, v, np.clip(side, 0.5, 30.0), colour, marker="s", alpha=0.30)
    for x in (10, 20, 30, 40, 50):                             # range lines across the grid, on the calibrated plane
        u, v, _ = chase_view([[x, y, plane_z(plane, x, y)] for y in (grid.y_max, grid.y_min)])
        ax.plot(u, v, color=(0.55, 0.55, 0.6), lw=0.6, alpha=0.6)
        ax.text(max(u[0], 30.0), v[0], f"{x} m", fontsize=7, color=(0.3, 0.3, 0.35), ha="right", va="center",
                zorder=5, bbox=dict(facecolor=(0.97, 0.97, 0.98), edgecolor="none", alpha=0.85, pad=1.0))
    ego = [[x, y, plane_z(plane, x, y)] for x, y in ((2.0, 0.9), (2.0, -0.9), (-2.5, -0.9), (-2.5, 0.9))]
    u, v, _ = chase_view(ego)                                  # the ego car's footprint, for orientation only
    ax.fill(u, v, facecolor=(0.35, 0.35, 0.42), edgecolor=(0.15, 0.15, 0.2), alpha=0.6, lw=0.8)
    u, v, depth = chase_view(xyz)
    side = np.clip(14.0 / np.maximum(depth, 1.0), 0.15, 1.5)
    for colour in (OTHER, UNKNOWN, OCCUPIED, FREE):
        m = np.all(colours == colour, axis=1)
        scatter_by_size(ax, u[m], v[m], side[m], colour, marker="o")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10, loc="left")
    bx = fig.add_axes([0.73, 0.1, 0.26, 0.82])
    bx.imshow(BEVGrid.to_display(bev_classes(probs, t).transpose(2, 0, 1)).transpose(1, 2, 0), alpha=0.45,
              extent=(grid.y_max, grid.y_min, grid.x_min, grid.x_max), interpolation="nearest")
    for colour in (OTHER, UNKNOWN, OCCUPIED, FREE):
        m = np.all(colours == colour, axis=1)
        bx.scatter(xyz[m, 1], xyz[m, 0], s=0.15, c=[colour], marker=".", linewidths=0)
    bx.plot([0], [0.6], marker="^", ms=9, color="white", mec="black")              # the ego car, facing up
    bx.set_xlim(grid.y_max, grid.y_min)
    bx.set_ylim(grid.x_min, grid.x_max)
    bx.set_title("scan points on the prediction: free road green, occupied red,\nunknown dark, other light grey",
                 fontsize=8)
    bx.tick_params(labelsize=7)
    bx.set_xlabel("y (m, left)", fontsize=7)
    bx.set_ylabel("x (m, ahead)", fontsize=7)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)


LANE1, LANE1_TEXT = (0.0, 0.8, 1.0), (0.0, 0.35, 0.5)
MARKING_ON_LIGHT = (0.85, 0.6, 0.0)          # the markings' yellow, darkened to read on the light scan panel


def _one_label(ax, u, v, size=15):
    """The lane number "1": white on a lane-coloured disc."""
    ax.text(u, v, "1", fontsize=size, fontweight="bold", color="white", ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="circle,pad=0.25", facecolor=LANE1, edgecolor="white", linewidth=1.2))


def lane1_caption(lane: dict, n_points: int) -> str:
    if lane["status"] == "ok":
        return f"lane 1: {lane['length_m']:.1f} m long, {lane['width_m']:.1f} m wide, {n_points} road points"
    if lane["status"] == "no_marked_lane":                   # with a reason under rule D (lane1.py decide_from)
        return f"no marked lane ({lane['reason']})" if lane.get("reason") else "no marked lane"
    region = lane.get("region")
    if region is not None and region.any():                  # a region was measured: how it failed
        return (f"no lane 1 ({lane['reason']}; measured {lane['width_m']:.1f} m wide, "
                f"{lane['length_m']:.1f} m long)")
    return f"no lane 1 ({lane['reason']})"


def draw_lane1_frame(path, title, image, probs, lane: dict, image_poly: list, xyz, on_lane, grid: BEVGrid,
                     camera, ground_z, t: float = 0.5, max_points: int = 80000, lane_uv=None, crop_left: int = 0):
    """Lane 1 on one frame: the camera image (lane 1 shaded, its road points, the "1"; or the status text), the BEV
    prediction with lane 1's outline, and the scan from the top with lane 1's road points coloured. The predicted
    markings (p_lane >= t; on the image with lane_uv, the lane grid's sampling coordinates) are drawn in yellow on all
    three; the measured region of a frame without lane 1 (a limit rejected it, or under rule D it ends too close to
    the car) is drawn dashed in BEV and as dots on the image, since the width is measured on it (the ego head's
    region), not between markings."""
    fig = Figure(figsize=(16, 9.6))
    ax = fig.add_axes([0.005, 0.46, 0.99, 0.5])
    ax.imshow(image)
    ok = lane["status"] == "ok"
    region = lane.get("region")
    rejected = region if (region is not None and not ok and region.any()) else None
    gx_c, gy_c = grid.center_grid()
    if rejected is not None:                                 # the measured region, at its cells' ground points
        uv, _, vis = project(np.column_stack([gx_c[rejected], gy_c[rejected], ground_z[rejected]]), camera)
        ax.scatter(uv[vis, 0], uv[vis, 1], s=3, c=[LANE1], marker="o", alpha=0.45, linewidths=0)
    if "lane" in probs and lane_uv is not None:              # the predicted markings, on top of the lane shading
        lu, lv = image_points(lane_uv, crop_left)
        sel = (probs["lane"] >= t) & np.isfinite(lu)
        ax.scatter(lu[sel], lv[sel], s=4, c=[LANE_PAINT], marker="s", alpha=0.9, linewidths=0, zorder=4)
    if ok and image_poly:
        poly = np.array(image_poly)
        ax.fill(poly[:, 0], poly[:, 1], facecolor=LANE1, alpha=0.25, edgecolor=LANE1, linewidth=1.5)
    if ok and on_lane.any():
        uv, _, vis = project(xyz[on_lane], camera)
        ax.scatter(uv[vis, 0], uv[vis, 1], s=2, c=[LANE1], marker="o", alpha=0.9, linewidths=0)
    if ok:
        lx, ly = lane["label_xy"]
        ix, iy = grid.index(np.array([lx]), np.array([ly]))
        z = ground_z[np.clip(ix, 0, grid.shape[0] - 1), np.clip(iy, 0, grid.shape[1] - 1)]
        uv, _, vis = project(np.array([[lx, ly, float(z[0])]]), camera)
        if vis[0]:
            _one_label(ax, uv[0, 0], uv[0, 1], 16)
    caption = lane1_caption(lane, int(on_lane.sum()))
    if not ok:
        ax.text(0.012, 0.92, caption, transform=ax.transAxes, fontsize=15, fontweight="bold", color=LANE1_TEXT,
                va="top", bbox=dict(facecolor="white", edgecolor=LANE1_TEXT, alpha=0.9, pad=6))
    ax.set_xlim(-0.5, image.shape[1] - 0.5)
    ax.set_ylim(image.shape[0] - 0.5, -0.5)
    ax.axis("off")
    ax.set_title(f"{title} · {caption}", fontsize=10, loc="left")
    gx = lane["rows"][0]
    outline = (np.r_[lane["rows"][2], lane["rows"][1][::-1], lane["rows"][2][:1]],
               np.r_[gx, gx[::-1], gx[:1]]) if ok else None
    markings = "lane" in probs
    for k, rect in enumerate(([0.07, 0.04, 0.4, 0.38], [0.55, 0.04, 0.4, 0.38])):
        bx = fig.add_axes(rect)
        if k == 0:
            bx.imshow(BEVGrid.to_display(bev_classes(probs, t).transpose(2, 0, 1)).transpose(1, 2, 0),
                      extent=(grid.y_max, grid.y_min, grid.x_min, grid.x_max), interpolation="nearest")
            if markings:
                marking_layer(bx, probs, grid, t, LANE_PAINT)
            bx.set_title("BEV prediction: free road green, occupied red, unknown dark"
                         + ("; markings yellow" if markings else "")
                         + ";\nlane 1 outlined" + ("; measured region dashed" if rejected is not None else ""),
                         fontsize=8)
        else:
            bx.set_facecolor((0.97, 0.97, 0.98))
            pts = xyz
            if len(pts) > max_points:                            # an even thinning, for drawing speed only
                pts = pts[np.linspace(0, len(pts) - 1, max_points).astype(np.int64)]
            bx.scatter(pts[:, 1], pts[:, 0], s=0.15, c=[OTHER], marker=".", linewidths=0)
            if ok:
                bx.scatter(xyz[on_lane, 1], xyz[on_lane, 0], s=0.6, c=[LANE1], marker=".", linewidths=0)
            if markings:
                marking_layer(bx, probs, grid, t, MARKING_ON_LIGHT, zorder=3)
            bx.set_title("LiDAR scan from the top: lane 1's road points coloured"
                         + ("; markings yellow" if markings else ""), fontsize=8)
        if outline is not None:
            bx.plot(*outline, color=LANE1, lw=1.4, zorder=4)
            _one_label(bx, lane["label_xy"][1], lane["label_xy"][0], 11)
        elif k == 0:
            bx.text(0.5, 0.95, caption.replace("; measured", "\nmeasured").replace("lane (", "lane\n(")
                    .replace(" m; ", " m;\n"), transform=bx.transAxes, ha="center",
                    va="top", fontsize=9,
                    fontweight="bold", color=LANE1_TEXT, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85),
                    zorder=5)
        if rejected is not None:                             # what the width was measured on
            bx.contour(gy_c, gx_c, rejected.astype(float), levels=[0.5], colors=[LANE1], linewidths=1.3,
                       linestyles="dashed", zorder=4)
        bx.plot([0], [0.6], marker="^", ms=9, color="white", mec="black")          # the ego car, facing up
        bx.set_xlim(grid.y_max, grid.y_min)
        bx.set_ylim(grid.x_min, grid.x_max)
        bx.set_aspect("equal")
        bx.tick_params(labelsize=7)
        bx.set_xlabel("y (m, left)", fontsize=7)
        bx.set_ylabel("x (m, ahead)", fontsize=7)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    return fig


def write_video(frames_dir: Path, out: Path, fps: int, width: int = 1100, name: str = "demo") -> list[str]:
    pngs = sorted(frames_dir.glob("*.png"))
    if not pngs:
        return []
    imgs = []
    for p in pngs:
        im = Image.open(p).convert("RGB")
        imgs.append(im.resize((width, round(im.height * width / im.width))))
    made = []
    gif = out / f"{name}.gif"
    imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=int(1000 / fps), loop=0, optimize=True)
    made.append(str(gif))
    if shutil.which("ffmpeg"):                       # a file list works everywhere (glob patterns do not on Windows)
        listing = out / f"{name}_frames.txt"
        listing.write_text("".join(f"file '{p.resolve().as_posix()}'\nduration {1 / fps:.4f}\n" for p in pngs)
                           + f"file '{pngs[-1].resolve().as_posix()}'\n")
        mp4 = out / f"{name}.mp4"
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
               "-vf", f"fps={fps},scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", str(mp4)]
        if subprocess.run(cmd).returncode == 0:
            made.append(str(mp4))
        listing.unlink(missing_ok=True)
    return made


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="a train_student output folder (ckpt/last.pt)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset-map", type=Path)
    src.add_argument("--input-root", type=Path)
    src.add_argument("--kitti-raw", type=Path, help="a KITTI raw drive folder, or a folder to search for --sequence")
    p.add_argument("--sequence")
    p.add_argument("--frames", help="A-B: only frames in this range")
    p.add_argument("--split-part", help="only the frames of this part (val, test) of the split the run trained with")
    p.add_argument("--every", type=int, default=1, help="take every n-th stored frame")
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--objects", type=Path, help="where to find the drive's object file (object runs only)")
    p.add_argument("--perturb", default="", help="a test-time perturbation for the demo, e.g. rings=4")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--video", action="store_true", help="also write demo.gif (and demo.mp4 with ffmpeg)")
    p.add_argument("--lidar-view", action="store_true",
                   help="also draw the scan points coloured by the prediction (<out>/lidar/, demo_lidar.gif)")
    p.add_argument("--lane1", action="store_true",
                   help="a lane model: also mark lane 1 (<out>/lane1/, lane1.jsonl, demo_lane1.gif)")
    p.add_argument("--lane1-decide-from", type=float, default=Lane1Config.decide_from,
                   help="m ahead: lane 1 must reach its minimum length beyond this (rule D, ocgf/evaluation/lane1.py; "
                        "default %(default)s, the camera's first ground view on drive 0000); 0 = the rule before "
                        "2027-01-01")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device")
    p.add_argument("--backbone", help="override the run's backbone (stub: CPU tests only)")
    p.add_argument("--stage-dir", type=Path)
    p.add_argument("--threads", type=int, default=32)
    args = p.parse_args(argv)

    ckpt = torch.load(args.run / "ckpt" / "last.pt", map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    res = resolve(cfg)
    model_cfg = dataclasses.replace(res.model, **({"backbone": args.backbone} if args.backbone else {}))
    if args.lane1 and not res.model.lanes:
        raise SystemExit("--lane1 needs a lane model (a run with the lane path, e.g. l1_lanes_frozen)")
    model = Student(model_cfg)
    load_trainable_state(model, ckpt["model"])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device).eval()
    if args.kitti_raw:
        drive = find_kitti_raw(args.kitti_raw, args.sequence)
        if drive is None:
            raise SystemExit(f"no KITTI raw drive {args.sequence or ''} under {args.kitti_raw} "
                             "(a drive folder holds velodyne_points/)")
        seq = KittiRawSequence(drive)
        print(f"KITTI raw drive {drive}: camera image_02, calibration from {seq.paths['calibration']}", flush=True)
    elif args.dataset_map:
        seq = Kitti360Sequence(args.dataset_map)
    else:
        seq = Kitti360Sequence(sequence=args.sequence, components=prepared_drive(args.input_root, args.sequence))
        print(describe_prepared(args.input_root, args.sequence), flush=True)

    frames = seq.usable_frames()
    if args.split_part:
        allowed = run_split_frames(args.run, seq.sequence, args.split_part)
        if allowed is not None:
            frames = frames[np.isin(frames, allowed)]
        print(f"split part {args.split_part}: {len(frames)} usable frames of {seq.sequence}"
              + (f" ({frames[0]}..{frames[-1]})" if len(frames) else ""), flush=True)
    if args.frames:
        lo, hi = (int(v) for v in args.frames.split("-"))
        frames = frames[(frames >= lo) & (frames <= hi)]
    frames = [int(f) for f in frames[:: args.every][: args.max_frames]]
    if not frames:
        raise SystemExit("no stored usable frames in that range" + (
            f" (a KITTI raw frame needs {seq.paths['images']}/<frame>.png and {seq.paths['scans']}/<frame>.bin)"
            if isinstance(seq, KittiRawSequence) else ""))
    objects = None
    if res.model.objects or res.inputs.box_occluders:
        if isinstance(seq, KittiRawSequence):
            raise SystemExit("this run uses MTrans objects, which KITTI raw drives do not have yet: take a run without "
                             "objects (e.g. an E0 run)")
        if args.objects is None:
            raise SystemExit("this run uses MTrans objects: pass --objects")
        path = find_object_file(args.objects, seq.sequence, res.object_source)
        if path is None:
            raise SystemExit(f"no {res.object_source} object file for {seq.sequence} under {args.objects}")
        objects = read_object_file(path, res.objects.min_score)
    if args.stage_dir and isinstance(seq, KittiRawSequence):
        seq = seq.staged(frames, args.stage_dir, args.threads)
    elif args.stage_dir:
        keep = {k: v for k, v in seq.paths.items() if k != "semantics2d"}
        seq = Kitti360Sequence(sequence=seq.sequence, components=stage_drive(keep, frames, args.stage_dir / seq.sequence,
                                                                              args.threads))
    grid = BEVGrid()
    crop_left = (seq.camera.width - IMAGE_W) // 2
    print(f"run {args.run}: {model_cfg.mode}, checkpoint after epoch {ckpt['epoch']} of {ckpt['epochs']}; "
          f"{len(frames)} frames {frames[0]}..{frames[-1]}" + (f"; perturbation {args.perturb}" if args.perturb else ""),
          flush=True)

    data = ScanFrames(seq, frames, grid, res.inputs, objects, res.objects, object_inputs=res.model.objects,
                      perturb=parse_spec(args.perturb), lanes=res.model.lanes)
    loader = torch.utils.data.DataLoader(data, batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate)
    (args.out / "maps").mkdir(parents=True, exist_ok=True)
    shares, t0 = [], time.time()
    l1_cfg, l1_rows = Lane1Config(decide_from=args.lane1_decide_from), []
    with torch.no_grad():
        for batch in loader:
            pred = model(to_device(batch, device))
            probs = {k: torch.sigmoid(pred[k].float()).cpu().numpy() for k in HEADS + LANE_HEADS if k in pred}
            for i, f in enumerate(batch["frame"].tolist()):
                p_i = {k: v[i] for k, v in probs.items()}
                lane_uv = batch["grid_uv_lane"][i].numpy() if "grid_uv_lane" in batch else None
                free = d_free(p_i)
                extra = {"c_free": free & (p_i["ego"] >= 0.5)} if "ego" in p_i else {}
                title = f"{seq.fid(f)} · {model_cfg.mode}" + (f" · {args.perturb}" if args.perturb else "")
                if args.lane1:                            # lane 1: from p_ego, the scan's road points in it
                    lane = select_lane1(p_i["ego"], grid, l1_cfg)
                    xyz, height, cell = batch_points(batch, i, grid)
                    on_lane = road_points(height, cell, lane["mask"], l1_cfg)
                    ground_z = cell_ground(xyz, height, cell, grid, res.inputs.ground.plane)
                    poly = image_polygon(lane["rows"], ground_z, grid, seq.camera) if lane["status"] == "ok" else []
                    l1_rows.append(export_row(seq.fid(f), f, lane, poly, int(on_lane.sum()), l1_cfg))
                    extra.update(lane1_mask=lane["mask"], lane1_points=xyz[on_lane].astype(np.float32))
                    draw_lane1_frame(args.out / "lane1" / f"{f:010d}.png", title, seq.image(f), p_i, lane, poly,
                                     xyz, on_lane, grid, seq.camera, ground_z, lane_uv=lane_uv, crop_left=crop_left)
                np.savez_compressed(args.out / "maps" / f"{f:010d}.npz", d_free=free, **extra,
                                    **{f"p_{k}": v.astype(np.float16) for k, v in p_i.items()})
                draw_frame(args.out / "frames" / f"{f:010d}.png", title, seq.image(f), p_i,
                           batch["grid_uv"][i].numpy(), grid, crop_left, focal_px=float(seq.camera.K[0, 0]),
                           lane_uv=lane_uv)
                if args.lidar_view:
                    draw_lidar_frame(args.out / "lidar" / f"{f:010d}.png", title + " · LiDAR view", p_i,
                                     *batch_points(batch, i, grid), grid, res.inputs.ground.plane)
                shares.append(float(free.mean()))
            done = len(shares)
            if done % 50 < args.batch_size or done == len(frames):
                print(f"  {done}/{len(frames)} frames, {(time.time() - t0) / done:.2f} s per frame", flush=True)
    videos = write_video(args.out / "frames", args.out, args.fps) if args.video else []
    if args.video and args.lidar_view:
        videos += write_video(args.out / "lidar", args.out, args.fps, name="demo_lidar")
    lane1 = None
    if args.lane1:
        tmp = args.out / "lane1.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r) + "\n" for r in l1_rows))
        tmp.replace(args.out / "lane1.jsonl")
        lane1 = {"statuses": {s: sum(r["status"] == s for r in l1_rows) for s in ("ok", "no_marked_lane", "rejected")},
                 "config": dataclasses.asdict(l1_cfg), "file": "lane1.jsonl"}
        if args.video:
            videos += write_video(args.out / "lane1", args.out, args.fps, name="demo_lane1")
        print(f"lane 1: {lane1['statuses']} -> {args.out / 'lane1.jsonl'}", flush=True)
    write_manifest(args.out / "manifest.json", kind="student_predictions", run=str(args.run), mode=model_cfg.mode,
                   checkpoint_epoch=int(ckpt["epoch"]), dataset=seq.fid(frames[0]).split("/")[0],
                   sequence=seq.sequence, frames=[frames[0], frames[-1], len(frames)],
                   every=args.every, split_part=args.split_part, perturbation=args.perturb, mean_free_share=round(float(np.mean(shares)), 4),
                   videos=videos, lane1=lane1, note="no ground truth used")
    print(f"done: {len(frames)} frames -> {args.out}; mean share of the grid called free {np.mean(shares):.3f}"
          + (f"; videos {videos}" if videos else ""))


if __name__ == "__main__":
    main()
