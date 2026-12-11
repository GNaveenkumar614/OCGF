"""Zero-shot check of pretrained image lane models on KITTI raw frames, next to the LiDAR lane teacher (v1).

    python scripts/lane_model_check.py --kitti-raw /kaggle/input --sequence 2011_10_03_drive_0042_sync --frames 40 \
        --lane-labels /kaggle/input --ufld-repo /kaggle/temp/ufldv2 --ufld-weights /kaggle/temp/culane_res34.pth \
        --ufld-curve-weights /kaggle/temp/curvelanes_res34.pth --yolop-weights /kaggle/temp/yolopv2.pt \
        --out /kaggle/working/lane_model_check

A check, not a teacher (branch lanes/v2-camera-teacher, approach B decided 2026-12-09): nothing here enters training.
  mask2former      facebook/mask2former-swin-large-mapillary-vistas-semantic (Hugging Face transformers), trained on
                   Mapillary Vistas: a per-pixel lane-marking score, the share of the evidence for the classes
                   "Lane Marking - General" and "Lane Marking - Crosswalk" (looked up by name in the model's labels)
  yolopv2          YOLOPv2 (CAIC-AD, MIT), the TorchScript weights of its release V0.0.1, trained on BDD100K: the
                   lane-line head's per-pixel probability. Run at the image's own resolution (--yolop-scale) padded to a
                   multiple of 32; if the traced model only takes its traced 640 x 384 input, on overlapping tiles
  ufld_culane      Ultra-Fast-Lane-Detection-v2 (cfzd, MIT), CULane weights: up to 4 lane lines as image points
  ufld_curvelanes  the same with CurveLanes weights (a curve-heavy dataset): up to 10 lane lines, each from its row and
                   its column anchors joined by a quadratic fit (the repo's CurveLanes evaluation decoding)
  teacher          the LiDAR lane teacher's paint map (notebook 10 output), for comparison
UFLD images are padded at the top to the training set's aspect ratio before the model's resize and bottom crop, so
the road keeps its shape. The UFLD decoding below is adapted from its demo.py and evaluation/eval_wrapper.py (MIT
licence, (c) its authors). Every model is optional: --no-mask2former; without --yolop-weights, --ufld-weights or
--ufld-curve-weights that model is skipped.

Outputs: frames/<frame>.png (each model, the teacher's labels in BEV, the fusion preview, every model lifted to BEV),
referee/<frame>.png (below), summary.json, and every model's raw output (masks/, masks_yolop/, lanes/, lanes_curve/),
which --from-masks reuses without running any model (no GPU needed).

Coverage: per distance band (rows of a flat road at the nominal LiDAR height), the share of image rows where a model
marks something (line models: their lines drawn 15 cm wide), and the teacher's labelled share (paint, no paint,
ignored) of the lane grid: the label-coverage check behind approach B.

Precision view (2026-12-09), for the two pixel models (Mask2Former, YOLOPv2):
  lines_equivalent  per band, the marked pixels of a row divided by the pixel width of one 15 cm line at that row's
                    distance (flat road): about the number of lines the row amounts to. A marked road gives about 3-4;
                    far more means wide bands (a hatched area filled in), false paint, or masks wider than the lines
  fusion_preview    every lane-grid cell the camera sees (its road point from the current scan's ground surface): the
                    mask at that pixel against the LiDAR teacher's label, with one cell (0.125 m) of tolerance: agree
                    (both paint), camera_only (camera paint, LiDAR ignored: the gain), conflict (camera paint, LiDAR clear
                    asphalt: the planned fusion rule makes it ignored), lidar_only (LiDAR paint the camera misses)

Alignment and referee view (2026-12-10), because the first precision run showed 35 % conflict and 48 % LiDAR-only
paint at 5-10 m, where both sensors should see the same lines:
  alignment  every model lifted to the lane grid, each camera map and the teacher's paint core (target >= 0.9: within
             about 7 cm of a paint pixel) thinned to one cell per line and grid row; for every LiDAR line cell the
             camera sees, the distance to the nearest camera line cell. Per band: the share within 0.25 m, the share
             with none within 1 m (missed), the median sideways offset (signed: + = the camera line lies to the left)
             and the sideways shift that lines most cells up within one cell. A large gain at a consistent shift means
             the two maps are offset (calibration, pose blur, ground height). Camera lines where the LiDAR has no paint
             do not count here: they are the coverage gain, judged on the referee images
  referee    the road part of the photo, five times: plain; the teacher's labels; the Mask2Former fusion preview; this
             scan's road returns coloured by intensity (no scan accumulation, so only the calibration is tested); the
             line models. The photo decides: red (conflict) on paint you can see means the LiDAR teacher missed that
             paint; LiDAR paint beside the visible paint means an offset

Offset diagnosis (2026-12-11; --no-diagnosis skips it). The first full run put every model's lines left of the
teacher's paint, by the same amount, growing with distance (0 at 5-10 m, 0.25-0.375 m at 30-50 m): shared geometry,
not a model. Where it comes from decides the fix, so the diagnosis separates the candidates:
  scan reference    this scan's own bright road returns (intensity / ring median >= 1.6, 5-25 m): LiDAR with no scan
                    accumulation and no camera. teacher_vs_scan and camera_vs_scan give each map's offset from it: the
                    teacher off it -> the teacher's accumulation (GPS/IMU poses); the camera off it -> the camera side
  sides_vs_teacher  the camera's offset from the teacher left and right of the car: the same sign on both sides ->
                    a turn (calibration or poses); opposite signs -> the lifting height (lines pulled to or pushed from
                    the centre)
  searches          the camera map turned (YAW_GRID_DEG, about the LiDAR origin, + = left) or lifted higher or lower
                    (DZ_GRID_M): the value that lines up most reference cells, against the teacher (10-50 m) and against
                    the scan (5-25 m), pooled and per frame (a narrow per-frame spread -> a fixed error such as the
                    calibration; a wide one -> pose noise)
"""
import argparse
import json
import sys
import types
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt

from ocgf.datasets.lane_inputs import LANE_GRID, MIN_RING_RETURNS, SURFACE_BAND, read_lane_targets, refine
from ocgf.geometry.bev_grid import BEVGrid
from ocgf.geometry.projection import project
from ocgf.geometry.transforms import invert_rigid

M2F_NAME = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
M2F_CLASSES = ("Lane Marking - General", "Lane Marking - Crosswalk")
BANDS = ((5.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 50.0))
GROUND_Z = -1.73                         # nominal ground in the LiDAR frame (the student's calibrated plane)
LINE_WIDTH_M = 0.15                      # a typical lane line
MIN_LINE_PX = 3.0                        # drawn lines at least this wide: lane-cell centres lie ~2 px apart at 40 m
YOLOP_THRESHOLD = 0.5                    # YOLOPv2's own lane mask rounds its probability
PAINT_CORE = 0.9                         # teacher target this high: within about 7 cm of a paint pixel
MATCH_M = 0.25                           # a camera line this close to LiDAR paint lines up with it
MISS_M = 1.0                             # none this close: the camera missed that LiDAR paint
SHIFTS_M = np.arange(-4, 5) * LANE_GRID.res   # sideways shifts tried, -0.5 ... 0.5 m
REFEREE_RANGE_M = 60.0                   # the referee crop starts at the image row of a flat road this far ahead
YAW_GRID_DEG = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.1), 2) + 0.0   # offset diagnosis: turns of the camera map tried
DZ_GRID_M = np.round(np.arange(-0.3, 0.3 + 1e-9, 0.05), 2) + 0.0     # ... and lifting heights (m above z_lane); + 0.0: no -0
SCAN_PAINT_RATIO = 1.6                   # a road return this much brighter than its ring's median: paint, one scan
SCAN_RANGE_M = (5.0, 25.0)               # where one scan shows paint (the scan reference)
TEACHER_RANGE_M = (10.0, 50.0)           # where the searches compare with the teacher
SCAN_BANDS = ((5.0, 10.0), (10.0, 20.0), (20.0, 25.0))
MIN_REF_CELLS = 20                       # a frame's own best turn / height needs this many reference cells
CLOSE_M = 0.375                          # the searches' closeness falls from 1 on the line to 0 at this offset
UFLD_DATASETS = {"CULane": {"aspect": 590 / 1640, "rows": (0.42, 1.0), "module": "model.model_culane"},
                 "CurveLanes": {"aspect": 1440 / 2560, "rows": (0.4, 1.0), "module": "model.model_curvelanes"}}
YOLOP_TILE = (384, 640)                  # (height, width) the released YOLOPv2 weights were traced with
LANE_COLORS = ((1.0, 0.85, 0.0), (0.0, 0.8, 1.0), (1.0, 0.3, 0.8), (0.4, 1.0, 0.3))
OUTCOMES = ("agree", "camera_only", "conflict", "lidar_only")
OUTCOME_COLORS = ((0.2, 0.75, 0.3), (1.0, 0.85, 0.0), (0.9, 0.2, 0.2), (0.2, 0.5, 1.0))
MODELS = ("mask2former", "yolopv2", "ufld_culane", "ufld_curvelanes")
PIXEL_MODELS = ("mask2former", "yolopv2")          # masks of marked pixels; the UFLD models give lines
MODEL_LABELS = {"mask2former": "Mask2Former-Vistas", "yolopv2": "YOLOPv2 (BDD100K)",
                "ufld_culane": "UFLD v2 CULane", "ufld_curvelanes": "UFLD v2 CurveLanes"}
MODEL_COLORS = {"mask2former": (1.0, 0.85, 0.0), "yolopv2": (0.3, 1.0, 0.3),
                "ufld_culane": (0.0, 0.8, 1.0), "ufld_curvelanes": (1.0, 0.3, 0.8)}


def band_name(lo, hi) -> str:
    return f"{lo:g}-{hi:g}m"


# ---------------------------------------------------------------- geometry helpers (numpy; unit-tested)

def pick_frames(frames, n: int) -> list[int]:
    """n frames evenly spread over the given ones (all of them when n is larger)."""
    frames = np.asarray(sorted(int(f) for f in frames))
    if n >= len(frames):
        return frames.tolist()
    return frames[np.linspace(0, len(frames) - 1, n).round().astype(int)].tolist()


def band_rows(camera, height: int, bands=BANDS, z: float = GROUND_Z) -> list[tuple[int, int]]:
    """Image rows [top, bottom) where a flat road at height z lies within each distance band ahead (x, LiDAR frame)."""
    out = []
    for lo, hi in bands:
        uv, depth, _ = project(np.array([[lo, 0.0, z], [hi, 0.0, z]]), camera)
        if not (depth > 0).all():                                  # behind the camera: no rows
            out.append((0, 0))
            continue
        bottom, top = int(np.clip(np.ceil(uv[0, 1]), 0, height)), int(np.clip(np.floor(uv[1, 1]), 0, height))
        out.append((top, bottom))
    return out


def pad_to_aspect(height: int, width: int, aspect: float) -> int:
    """Rows of padding on top that give the image the aspect ratio height / width (0 if it is already tall enough)."""
    return max(int(round(width * aspect)) - height, 0)


def teacher_coverage(paint: np.ndarray, bands=BANDS) -> dict:
    """Per distance band of the lane grid: share of cells labelled paint (>= 0.5), no paint, ignored (NaN)."""
    xs, _ = LANE_GRID.center_grid()
    out = {}
    for lo, hi in bands:
        cells = paint[(xs >= lo) & (xs < hi)]
        n = max(cells.size, 1)
        finite = np.isfinite(cells)
        out[band_name(lo, hi)] = {"paint": round(float((finite & (np.nan_to_num(cells) >= 0.5)).sum() / n), 4),
                                  "no_paint": round(float((finite & (np.nan_to_num(cells) < 0.5)).sum() / n), 4),
                                  "ignored": round(float((~finite).sum() / n), 4)}
    return out


def row_coverage(mask: np.ndarray, rows) -> dict:
    """Per band: share of image rows in which the mask has at least one marked pixel."""
    out = {}
    for (lo, hi), (top, bottom) in zip(BANDS, rows):
        band = mask[top:bottom]
        out[band_name(lo, hi)] = round(float(band.any(axis=1).mean()), 4) if len(band) else None
    return out


def lanes_mask(lanes, shape) -> np.ndarray:
    """Pixels hit by any lane point."""
    m = np.zeros(shape, dtype=bool)
    for lane in lanes:
        for x, y in lane:
            if 0 <= y < shape[0] and 0 <= x < shape[1]:
                m[int(y), int(x)] = True
    return m


def row_distance(camera, height: int, z: float = GROUND_Z, max_m: float = 80.0) -> np.ndarray:
    """Distance ahead (m) of the flat road seen in each image row; NaN above the farthest or below the nearest."""
    d = np.linspace(2.0, max_m, 800)
    uv, depth, _ = project(np.column_stack([d, np.zeros_like(d), np.full_like(d, z)]), camera)
    ok = depth > 0
    order = np.argsort(uv[ok, 1])
    return np.interp(np.arange(height) + 0.5, uv[ok, 1][order], d[ok][order], left=np.nan, right=np.nan)


def lines_equivalent(mask: np.ndarray, dist: np.ndarray, fx: float, rows, width_m: float = LINE_WIDTH_M) -> dict:
    """Per band: mean over rows of the row's marked pixels / the pixel width of one line at the row's distance."""
    px, out = mask.sum(axis=1), {}
    for (lo, hi), (top, bottom) in zip(BANDS, rows):
        r = np.arange(top, bottom)
        r = r[np.isfinite(dist[r])] if len(r) else r
        out[band_name(lo, hi)] = (round(float(np.mean(px[r] / np.maximum(fx * width_m / dist[r], 1.0))), 2)
                                  if len(r) else None)
    return out


def lines_score(lanes, shape, dist: np.ndarray, fx: float, width_m: float = LINE_WIDTH_M,
                min_px: float = MIN_LINE_PX) -> np.ndarray:
    """float32 image mask (1 on a line) of lane lines given as image points: each drawn width_m wide at its row's
    flat-road distance (at least min_px), so line models go through the same lifting to BEV as the pixel masks."""
    h, w = shape
    out = np.zeros((h, w), np.float32)
    for lane in lanes or []:
        pts = np.asarray(lane, np.float64).reshape(-1, 2)
        if len(pts) < 2:
            continue
        samples = [p0 + np.linspace(0.0, 1.0, int(np.ceil(np.abs(p1 - p0).max() * 2)) + 1)[:, None] * (p1 - p0)
                   for p0, p1 in zip(pts[:-1], pts[1:])]
        s = np.concatenate(samples)
        r = np.round(s[:, 1]).astype(int)
        ok = (r >= 0) & (r < h)
        s, r = s[ok], r[ok]
        d = dist[r]
        width = np.where(np.isfinite(d), fx * width_m / np.where(np.isfinite(d), d, 1.0), 0.0)
        half = np.maximum(width, min_px) / 2
        lo = np.clip(np.ceil(s[:, 0] - half).astype(int), 0, w)
        hi = np.clip(np.floor(s[:, 0] + half).astype(int) + 1, 0, w)
        for rr, a, b in zip(r, lo, hi):
            out[rr, a:b] = 1.0
    return out


def cell_pixels(z_lane: np.ndarray, camera, yaw_deg: float = 0.0, dz: float = 0.0):
    """For every lane-grid cell, the pixel (u, v, rounded) of its road point at z_lane, and whether the camera sees it.
    yaw_deg / dz (the offset diagnosis): the lifted camera map turned by yaw_deg about the LiDAR origin (positive: to
    the left) / lifted at z_lane + dz."""
    xs, ys = LANE_GRID.center_grid()
    if yaw_deg:
        a = np.radians(-yaw_deg)                                   # map(p) = camera(R(-yaw) p): turned by +yaw
        xs, ys = np.cos(a) * xs - np.sin(a) * ys, np.sin(a) * xs + np.cos(a) * ys
    z = np.asarray(z_lane, np.float64) + dz
    uv, _, valid = project(np.column_stack([xs.ravel(), ys.ravel(), np.broadcast_to(z, xs.shape).ravel()]), camera)
    valid = valid & np.isfinite(uv).all(axis=1)
    u = np.zeros(xs.size, int)
    v = np.zeros(xs.size, int)
    u[valid] = np.clip(np.round(uv[valid, 0]).astype(int), 0, camera.width - 1)
    v[valid] = np.clip(np.round(uv[valid, 1]).astype(int), 0, camera.height - 1)
    return u, v, valid


def sample_cells(score: np.ndarray, pixels, threshold: float):
    """(cam, seen) [nx, ny]: lane-grid cells whose pixel reaches the threshold, and the cells the camera sees."""
    u, v, valid = pixels
    cam = np.zeros(valid.shape, bool)
    cam[valid] = score[v[valid], u[valid]] >= threshold
    return cam.reshape(LANE_GRID.shape), valid.reshape(LANE_GRID.shape)


def fusion_outcomes(cam: np.ndarray, seen: np.ndarray, paint: np.ndarray, tol_cells: int = 1):
    """Lane-grid outcome map (-1 nothing, else the OUTCOMES index) and, per band, the shares of camera cells that agree
    / are camera-only / conflict, and the share of LiDAR paint (camera-visible) the camera misses."""
    xs, _ = LANE_GRID.center_grid()
    finite = np.isfinite(paint)
    lid_paint = finite & (np.nan_to_num(paint) >= 0.5)
    lid_none = finite & ~lid_paint
    near_paint = binary_dilation(lid_paint, iterations=tol_cells) if tol_cells else lid_paint
    near_cam = binary_dilation(cam, iterations=tol_cells) if tol_cells else cam
    out = np.full(xs.shape, -1, np.int8)
    out[cam & near_paint] = 0
    out[cam & ~near_paint & ~finite] = 1
    out[cam & ~near_paint & lid_none] = 2
    out[seen & lid_paint & ~near_cam] = 3
    stats = {}
    for lo, hi in BANDS:
        band = (xs >= lo) & (xs < hi)
        n_cam, n_lid = int((cam & band).sum()), int((lid_paint & seen & band).sum())
        stats[band_name(lo, hi)] = {
            "camera_paint_cells": n_cam,
            **{k: (round(float((out[band] == i).sum()) / n_cam, 4) if n_cam else None) for i, k in enumerate(OUTCOMES[:3])},
            "lidar_only": round(float(((out == 3) & band).sum()) / n_lid, 4) if n_lid else None}
    return out, stats


def fusion_preview(score: np.ndarray, paint: np.ndarray, z_lane: np.ndarray, camera, threshold: float,
                   tol_cells: int = 1) -> tuple[np.ndarray, dict]:
    """fusion_outcomes of an image score map lifted to the lane grid at z_lane."""
    cam, seen = sample_cells(score, cell_pixels(z_lane, camera), threshold)
    return fusion_outcomes(cam, seen, paint, tol_cells)


def row_centres(mask: np.ndarray) -> np.ndarray:
    """The middle of every run of consecutive marked cells along y in every grid row (x): a line thinned to its centre
    line. A run of even length keeps both middle cells, so thinning does not pull lines half a cell to one side."""
    m = np.pad(np.asarray(mask, bool), ((0, 0), (1, 1))).astype(np.int8)
    d = np.diff(m, axis=1)
    sx, sy = np.nonzero(d == 1)                                    # first cell of a run (original index)
    _, ey = np.nonzero(d == -1)                                    # one past its last cell
    out = np.zeros(np.shape(mask), bool)
    out[sx, (sy + ey - 1) // 2] = True
    out[sx, (sy + ey) // 2] = True                                 # the same cell for odd runs
    return out


def nearest_line(cam: np.ndarray):
    """For every grid cell: the distance (cells) to the nearest marked cell and that cell's y index. None if empty."""
    if not cam.any():
        return None
    dist, idx = distance_transform_edt(~cam, return_indices=True)
    return dist, idx[1]


def offsets(cam: np.ndarray, lidar: np.ndarray, res: float = LANE_GRID.res):
    """For every marked LiDAR cell (row-major order): the distance (m) to the nearest camera cell and its sideways
    component (m, camera minus LiDAR: + = the camera line lies to the left). inf / NaN when the camera map is empty."""
    lx, ly = np.nonzero(lidar)
    near = nearest_line(cam)
    if near is None:
        return np.full(len(lx), np.inf), np.full(len(lx), np.nan)
    return near[0][lx, ly] * res, (near[1][lx, ly] - ly) * res


def reference_offsets(cam: np.ndarray, ref: np.ndarray):
    """For every reference cell (row-major): its centre (x, y), and the distance and sideways offset (m, + = the map's
    line lies to the left) to the nearest line of the map `cam`, thinned to one cell per line and row."""
    rx, ry = np.nonzero(ref)
    dist, dy = offsets(row_centres(cam), ref)
    xc, yc = LANE_GRID.centers()
    return xc[rx], yc[ry], dist, dy


def alignment(cam: np.ndarray, seen: np.ndarray, paint: np.ndarray, core: float = PAINT_CORE) -> dict:
    """Per band: (dist, dy) of the teacher's paint-core line cells the camera sees, against the camera map's lines."""
    lid = row_centres(np.nan_to_num(paint) >= core) & seen
    dist, dy = offsets(row_centres(cam), lid)
    x = LANE_GRID.centers()[0][np.nonzero(lid)[0]]
    return {band_name(lo, hi): (dist[(x >= lo) & (x < hi)], dy[(x >= lo) & (x < hi)]) for lo, hi in BANDS}


def alignment_stats(dist: np.ndarray, dy: np.ndarray, res: float = LANE_GRID.res):
    """Summary of offsets(): see the module docstring. None without LiDAR line cells."""
    n = len(dist)
    if n == 0:
        return None
    matched = dist <= MISS_M
    dym = dy[matched]

    gap = np.abs(np.nan_to_num(dy, nan=np.inf)[:, None] - SHIFTS_M[None, :])   # [cells, shifts]

    def lined_up(tol):
        return np.mean(matched[:, None] & (gap <= tol + 1e-9), axis=0)

    within, exact = lined_up(res), lined_up(res / 2)
    # the best shift: most cells within one cell, then most exact matches, then the smallest shift
    best = int(np.lexsort((np.abs(SHIFTS_M), -exact, -within))[0])
    zero = int(np.argmin(np.abs(SHIFTS_M)))
    med = lambda a: round(float(np.median(a)), 3) if len(a) else None
    return {"lidar_line_cells": n, "within_25cm": round(float(np.mean(dist <= MATCH_M)), 4),
            "missed": round(float(np.mean(~matched)), 4), "median_abs_offset_m": med(np.abs(dym)),
            "median_offset_m": med(dym), "lined_up_at_0": round(float(within[zero]), 4),
            "best_shift_m": round(float(SHIFTS_M[best]), 3), "lined_up_at_best": round(float(within[best]), 4)}


def scan_paint(points, z_g: np.ndarray, ratio_min: float = SCAN_PAINT_RATIO, max_x: float = SCAN_RANGE_M[1]):
    """Lane-grid cells holding a bright road return of this scan alone (no accumulation, no camera): the reference that
    tells the camera's geometry from the teacher's scan accumulation."""
    xyz, ratio = road_returns(points, z_g)
    keep = (ratio >= ratio_min) & (xyz[:, 0] < max_x) & LANE_GRID.inside(xyz[:, 0], xyz[:, 1])
    out = np.zeros(LANE_GRID.shape, bool)
    ix, iy = LANE_GRID.index(xyz[keep, 0], xyz[keep, 1])
    out[ix, iy] = True
    return out


def closeness(near, ref: np.ndarray, lo: float, hi: float, res: float = LANE_GRID.res) -> tuple[float, int]:
    """(summed closeness, reference cells) over the reference cells in [lo, hi) m. A cell's closeness is
    1 - |sideways offset| / CLOSE_M to the nearest line of the map (near = nearest_line()), 0 beyond CLOSE_M or with no
    line within MISS_M: unlike a share within a tolerance it keeps falling as the lines move apart, so the searches
    find a sharp best value."""
    rx, ry = np.nonzero(ref)
    x = LANE_GRID.centers()[0][rx]
    sel = (x >= lo) & (x < hi)
    if near is None or not sel.any():
        return 0.0, int(sel.sum())
    d, dy = near[0][rx, ry] * res, (near[1][rx, ry] - ry) * res
    c = np.where(sel & (d <= MISS_M), np.clip(1.0 - np.abs(dy) / CLOSE_M, 0.0, 1.0), 0.0)
    return float(c.sum()), int(sel.sum())


def diagnose_frame(scores: dict, thresholds: dict, paint: np.ndarray, scan: np.ndarray, z_lane: np.ndarray, camera,
                   seen: np.ndarray) -> dict:
    """One frame's material for the offset diagnosis (pooled by diagnosis_summary). Two references: the teacher's paint
    lines (TEACHER_RANGE_M) and this scan's bright road returns (SCAN_RANGE_M). Per model: the offsets to both, and for
    every turn (YAW_GRID_DEG) and lifting height (DZ_GRID_M) of the camera map, the closeness to both."""
    teacher = np.nan_to_num(paint) >= PAINT_CORE
    refs = {"teacher": (row_centres(teacher) & seen, TEACHER_RANGE_M),
            "scan": (row_centres(scan) & seen, SCAN_RANGE_M)}
    out = {"teacher_vs_scan": reference_offsets(teacher, refs["scan"][0]), "models": {}}
    pix = {"yaw": [cell_pixels(z_lane, camera, yaw_deg=a) for a in YAW_GRID_DEG],
           "height": [cell_pixels(z_lane, camera, dz=d) for d in DZ_GRID_M]}
    unturned = pix["yaw"][int(np.argmin(np.abs(YAW_GRID_DEG)))]
    for model, score in scores.items():
        cells = sample_cells(score, unturned, thresholds[model])[0]
        m = {"vs_teacher": reference_offsets(cells, refs["teacher"][0]),
             "vs_scan": reference_offsets(cells, refs["scan"][0])}
        for kind in ("yaw", "height"):
            m[kind] = {r: [] for r in refs}
            for p in pix[kind]:
                near = nearest_line(row_centres(sample_cells(score, p, thresholds[model])[0]))
                for r, (ref, (lo, hi)) in refs.items():
                    m[kind][r].append(closeness(near, ref, lo, hi))
        out["models"][model] = m
    return out


def _pool(parts):
    return [np.concatenate([p[k] for p in parts]) if parts else np.zeros(0) for k in range(4)]


def _band_stats(parts, bands) -> dict:
    """alignment_stats per band of pooled reference_offsets() results."""
    x, _, d, dy = _pool(parts)
    return {band_name(lo, hi): alignment_stats(d[(x >= lo) & (x < hi)], dy[(x >= lo) & (x < hi)]) for lo, hi in bands}


def _side_stats(parts, bands) -> dict:
    """Per band, the median sideways offset of the matched reference cells left (y >= 0) and right of the car."""
    x, y, d, dy = _pool(parts)
    out = {}
    for lo, hi in bands:
        sel = (x >= lo) & (x < hi) & (d <= MISS_M)
        out[band_name(lo, hi)] = {side: {"n": int(s.sum()),
                                         "median_offset_m": round(float(np.median(dy[s])), 3) if s.any() else None}
                                  for side, s in (("left", sel & (y >= 0)), ("right", sel & (y < 0)))}
    return out


def _best(share: np.ndarray, grid: np.ndarray) -> int:
    """Index of the highest share, ties to the value nearest 0."""
    return int(np.lexsort((np.abs(grid), -share))[0])


def frame_best(sums: list, grid: np.ndarray):
    """One frame's best grid value from its closeness sums; None with fewer than MIN_REF_CELLS reference cells."""
    s = np.array([c[0] for c in sums], float)
    return round(float(grid[_best(s, grid)]), 3) if sums[0][1] >= MIN_REF_CELLS and s.max() > 0 else None


def _search(frames: list, grid: np.ndarray) -> dict:
    """A turn or height search pooled over frames: the mean closeness per grid value, the best value, the closeness at
    0 and at the best, and the spread of each frame's own best (frames with MIN_REF_CELLS reference cells or more)."""
    total = np.sum([[c[0] for c in f] for f in frames], axis=0).astype(float)
    cells = float(sum(f[0][1] for f in frames))
    mean = total / max(cells, 1.0)
    best, zero = _best(mean, grid), int(np.argmin(np.abs(grid)))
    own = [b for b in (frame_best(f, grid) for f in frames) if b is not None]
    q = (lambda p: round(float(np.percentile(own, p)), 3)) if own else (lambda p: None)
    return {"grid": [round(float(g), 3) for g in grid], "closeness": [round(float(v), 4) for v in mean],
            "reference_cells": int(cells), "best": round(float(grid[best]), 3),
            "closeness_at_0": round(float(mean[zero]), 4), "closeness_at_best": round(float(mean[best]), 4),
            "per_frame_best": {"frames": len(own), "median": q(50), "p25": q(25), "p75": q(75)}}


def diagnosis_summary(diags: list) -> dict | None:
    """The offset diagnosis pooled over frames (see the module docstring)."""
    if not diags:
        return None
    models = [m for m in MODELS if any(m in d["models"] for d in diags)]
    out = {"teacher_vs_scan": _band_stats([d["teacher_vs_scan"] for d in diags], SCAN_BANDS),
           "camera_vs_scan": {}, "sides_vs_teacher": {}, "yaw_search_deg": {}, "height_search_m": {}}
    for m in models:
        parts = [d["models"][m] for d in diags if m in d["models"]]
        out["camera_vs_scan"][m] = _band_stats([p["vs_scan"] for p in parts], SCAN_BANDS)
        out["sides_vs_teacher"][m] = _side_stats([p["vs_teacher"] for p in parts], BANDS)
        out["yaw_search_deg"][m] = {r: _search([p["yaw"][r] for p in parts], YAW_GRID_DEG) for r in ("teacher", "scan")}
        out["height_search_m"][m] = {r: _search([p["height"][r] for p in parts], DZ_GRID_M) for r in ("teacher", "scan")}
    return out


def ground_lookup(camera, top: int, z_lane: np.ndarray, z0: float = GROUND_Z):
    """For every pixel of the image rows [top, height): the lane-grid cell where its ray meets the ground (on the
    nominal plane first, then twice more at the height z_lane of the cell found). (ix, iy, hit), each
    [height - top, width]."""
    nx, ny = LANE_GRID.shape
    v, u = np.mgrid[top:camera.height, 0:camera.width].astype(np.float64)
    rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(camera.K).T
    T = invert_rigid(camera.T_cam_lidar)
    d, c = rays @ T[:3, :3].T, T[:3, 3]
    z_lane = np.nan_to_num(np.asarray(z_lane, np.float64), nan=z0)

    def hit(z):
        down = d[..., 2] < 0
        t = np.where(down, (z - c[2]) / np.where(down, d[..., 2], -1.0), 0.0)
        ok = down & (t > 0)
        x, y = c[0] + t * d[..., 0], c[1] + t * d[..., 1]
        ix, iy = LANE_GRID.index(x, y)
        return np.clip(ix, 0, nx - 1), np.clip(iy, 0, ny - 1), ok & LANE_GRID.inside(x, y)

    ix, iy, ok = hit(z0)
    for _ in range(2):                                             # the ground height there, refined twice
        ix, iy, ok = hit(np.where(ok, z_lane[ix, iy], z0))
    return ix, iy, ok


def cells_to_image(rgba: np.ndarray, lookup) -> np.ndarray:
    """A lane-grid RGBA map [nx, ny, 4] seen from the camera (pixels of ground_lookup's rows)."""
    ix, iy, ok = lookup
    img = rgba[ix, iy].copy()
    img[~ok] = 0.0
    return img


def road_returns(points: np.ndarray, z_g: np.ndarray, grid: BEVGrid = BEVGrid(), min_x: float = 3.0):
    """This scan's road-surface returns (within SURFACE_BAND of the ground under them, at least min_x ahead) as
    (xyz [n, 3], intensity / the median of the ring's road returns [n]): the lane teacher's normalisation, one scan."""
    p = np.asarray(points, np.float64)
    p = p[grid.inside(p[:, 0], p[:, 1]) & (p[:, 0] >= min_x)]
    ix, iy = grid.index(p[:, 0], p[:, 1])
    p = p[np.abs(p[:, 2] - z_g[ix, iy]) < SURFACE_BAND]
    if not len(p):
        return p[:, :3], np.zeros(0)
    rings = p[:, 4].astype(int) if p.shape[1] > 4 else np.zeros(len(p), int)
    overall = max(float(np.median(p[:, 3])), 1e-6)
    ratio = np.empty(len(p))
    for r in np.unique(rings):
        sel = rings == r
        ratio[sel] = p[sel, 3] / (max(float(np.median(p[sel, 3])), 1e-6) if sel.sum() >= MIN_RING_RETURNS else overall)
    return p[:, :3], ratio


def referee_top(dist: np.ndarray, range_m: float = REFEREE_RANGE_M) -> int:
    """First image row whose flat road lies within range_m."""
    near = np.isfinite(dist) & (dist <= range_m)
    return int(np.argmax(near)) if near.any() else 0


def tile_starts(width: int, tile: int) -> list[int]:
    """Left edges of overlapping tiles (about half a tile apart) covering [0, width)."""
    if width <= tile:
        return [0]
    n = int(np.ceil((width - tile) / (tile / 2))) + 1
    return sorted(set(np.round(np.linspace(0, width - tile, n)).astype(int).tolist()))


# ---------------------------------------------------------------- Mask2Former (Mapillary Vistas)

class MarkingSegmenter:
    def __init__(self, device: str, scale: float = 2.0, name: str = M2F_NAME):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.torch, self.device, self.scale = torch, device, scale
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(name).to(device).eval()
        labels = self.model.config.id2label
        self.class_ids = [int(i) for i, v in labels.items() if v in M2F_CLASSES]
        if len(self.class_ids) != len(M2F_CLASSES):
            raise SystemExit(f"{name}: lane-marking classes {M2F_CLASSES} not all found in its labels")

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """float32 [H, W] in [0, 1]: the share of the per-pixel class evidence that is lane marking."""
        torch, F = self.torch, self.torch.nn.functional
        h, w = image.shape[:2]
        hs, ws = int(round(h * self.scale)), int(round(w * self.scale))
        x = torch.from_numpy(image).permute(2, 0, 1)[None].float()
        x = F.interpolate(x, size=(hs, ws), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        inputs = self.processor(images=x.clamp(0, 255).byte().numpy(), do_resize=False, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            out = self.model(pixel_values=pixel_values)
        cls = out.class_queries_logits.float().softmax(-1)[..., :-1]            # [1, Q, C], no "no object"
        masks = out.masks_queries_logits.float().sigmoid()                     # [1, Q, h/4, w/4]
        seg = torch.einsum("bqc,bqhw->bchw", cls, masks)                       # [1, C, h/4, w/4]
        score = seg[:, self.class_ids].sum(1, keepdim=True) / seg.sum(1, keepdim=True).clamp(min=1e-6)
        hp, wp = pixel_values.shape[-2:]                                       # padded input size
        score = F.interpolate(score, size=(hp, wp), mode="bilinear", align_corners=False)[..., :hs, :ws]
        score = F.interpolate(score, size=(h, w), mode="bilinear", align_corners=False)
        return score[0, 0].clamp(0, 1).cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------- YOLOPv2 (BDD100K lane lines)

class LaneLineSegmenter:
    def __init__(self, weights: Path, device: str, scale: float = 1.0):
        import torch
        self.torch, self.device, self.scale = torch, device, scale
        self.half = device == "cuda"
        model = torch.jit.load(str(weights), map_location=device)
        self.model = (model.half() if self.half else model.float()).eval()
        self.tiled = None                                                      # decided on the first image

    def _forward(self, rgb: np.ndarray) -> np.ndarray:
        """uint8 RGB [h, w, 3], h and w multiples of 32 -> the lane-line probability [h, w]."""
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].to(self.device)
        x = (x.half() if self.half else x.float()) / 255.0
        with torch.no_grad():
            ll = self.model(x)[2]                                              # ([pred, anchor_grid], seg, ll)
        ll = ll.float()
        prob = ll[0, 0] if ll.shape[1] == 1 else ll[0].softmax(0)[1]
        return prob.clamp(0, 1).cpu().numpy()

    def _whole(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        ph, pw = int(np.ceil(h / 32) * 32), int(np.ceil(w / 32) * 32)
        canvas = np.full((ph, pw, 3), 114, np.uint8)                           # YOLOPv2's letterbox grey
        canvas[:h, :w] = img
        prob = self._forward(canvas)
        if prob.shape != (ph, pw):
            raise RuntimeError(f"output {prob.shape} for an input of {(ph, pw)}")
        return prob[:h, :w]

    def _tiles(self, img: np.ndarray) -> np.ndarray:
        th, tw = YOLOP_TILE
        h, w = img.shape[:2]
        if h > th:
            raise SystemExit(f"YOLOPv2 tiles are {th} rows high, the scaled image has {h}: lower --yolop-scale")
        width = max(w, tw)
        canvas = np.full((th, width, 3), 114, np.uint8)
        canvas[:h, :w] = img
        prob = np.zeros((th, width), np.float32)
        for x0 in tile_starts(width, tw):
            prob[:, x0:x0 + tw] = np.maximum(prob[:, x0:x0 + tw], self._forward(canvas[:, x0:x0 + tw]))
        return prob[:h, :w]

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """float32 [H, W] in [0, 1]: YOLOPv2's lane-line probability at every pixel of the image."""
        torch, F = self.torch, self.torch.nn.functional
        h, w = image.shape[:2]
        img = image
        if self.scale != 1.0:
            x = torch.from_numpy(image).permute(2, 0, 1)[None].float()
            size = (int(round(h * self.scale)), int(round(w * self.scale)))
            img = F.interpolate(x, size=size, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
            img = img.clamp(0, 255).byte().numpy()
        if not self.tiled:
            try:
                prob = self._whole(img)
                self.tiled = False
            except Exception as e:                                             # a traced model may fix its input size
                if self.tiled is False:
                    raise
                reason = (str(e).strip().splitlines() or [type(e).__name__])[-1][:160]
                print(f"YOLOPv2: the traced model does not take the whole image ({reason}); "
                      f"using overlapping {YOLOP_TILE[1]} x {YOLOP_TILE[0]} tiles", flush=True)
                self.tiled = True
        if self.tiled:
            prob = self._tiles(img)
        if self.scale != 1.0:
            p = torch.from_numpy(np.ascontiguousarray(prob))[None, None]
            prob = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()
        return prob.astype(np.float32)


# ---------------------------------------------------------------- UFLD v2 (CULane and CurveLanes weights)

def _lane_points(loc, valid, max_idx, anchors, width, height, rows: bool, local_width: int = 1) -> list:
    """One lane's points from one anchor family (adapted from UFLD v2, MIT). loc [grid, anchors] logits, valid and
    max_idx [anchors]. Row anchors: the grid runs across the image width; column anchors: down its height."""
    import torch
    num_grid, pts = loc.shape[0], []
    for k in range(loc.shape[1]):
        if valid[k]:
            idx = torch.arange(max(0, int(max_idx[k]) - local_width), min(num_grid - 1, int(max_idx[k]) + local_width) + 1)
            pos = float((loc[idx, k].softmax(0) * idx.float()).sum() + 0.5) / (num_grid - 1)
            pts.append((pos * width, float(anchors[k]) * height) if rows else (float(anchors[k]) * width, pos * height))
    return pts


def pred2coords(pred, row_anchor, col_anchor, local_width=1, width=1640, height=590):
    """CULane: lane points in image pixels from UFLD v2's row/column-anchor outputs (adapted from its demo.py, MIT):
    the two ego-lane lines from the row anchors, the two outer lines from the column anchors."""
    _, _, num_cls_row, _ = pred["loc_row"].shape
    _, _, num_cls_col, _ = pred["loc_col"].shape
    max_row, valid_row = pred["loc_row"].argmax(1).cpu(), pred["exist_row"].argmax(1).cpu()
    max_col, valid_col = pred["loc_col"].argmax(1).cpu(), pred["exist_col"].argmax(1).cpu()
    loc_row, loc_col = pred["loc_row"].cpu(), pred["loc_col"].cpu()
    coords = []
    for i in (1, 2):
        if valid_row[0, :, i].sum() > num_cls_row / 2:
            coords.append(_lane_points(loc_row[0, :, :, i], valid_row[0, :, i], max_row[0, :, i], row_anchor,
                                       width, height, True, local_width))
    for i in (0, 3):
        if valid_col[0, :, i].sum() > num_cls_col / 4:
            coords.append(_lane_points(loc_col[0, :, :, i], valid_col[0, :, i], max_col[0, :, i], col_anchor,
                                       width, height, False, local_width))
    return coords


def fit_lane(points, n_x: int = 36, n_y: int = 41) -> list:
    """UFLD v2's revise_lines_curve_combine (MIT): a quadratic y(x) or x(y), whichever fits the points better,
    resampled (numpy's least squares instead of the original's leastsq from a random start: the same fit)."""
    p = np.asarray(points, np.float64)
    x, y = p[:, 0], p[:, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = np.polyfit(x, y, 2)
        b = np.polyfit(y, x, 2)
    err_y, err_x = np.mean((np.polyval(a, x) - y) ** 2), np.mean((np.polyval(b, y) - x) ** 2)
    if err_x > err_y:
        xs = np.linspace(x.min(), x.max(), n_x)
        ys = np.polyval(a, xs)
    else:
        ys = np.linspace(y.min(), y.max(), n_y)
        xs = np.polyval(b, ys)
    return list(zip(xs.tolist(), ys.tolist()))


def pred2coords_curvelanes(pred, row_anchor, col_anchor, width, height, local_width=1):
    """CurveLanes (UFLD v2's evaluation decoding, MIT): every lane from its row anchors and its column anchors, each
    family kept where more than a quarter of its anchors see the lane, the points joined by fit_lane."""
    _, _, num_cls_row, num_lanes = pred["loc_row"].shape
    _, _, num_cls_col, _ = pred["loc_col"].shape
    max_row, valid_row = pred["loc_row"].argmax(1).cpu(), pred["exist_row"].argmax(1).cpu()
    max_col, valid_col = pred["loc_col"].argmax(1).cpu(), pred["exist_col"].argmax(1).cpu()
    loc_row, loc_col = pred["loc_row"].cpu(), pred["loc_col"].cpu()
    lanes = []
    for i in range(num_lanes):
        pts = []
        if valid_row[0, :, i].sum() > num_cls_row / 4:
            pts += _lane_points(loc_row[0, :, :, i], valid_row[0, :, i], max_row[0, :, i], row_anchor,
                                width, height, True, local_width)
        if valid_col[0, :, i].sum() > num_cls_col / 4:
            pts += _lane_points(loc_col[0, :, :, i], valid_col[0, :, i], max_col[0, :, i], col_anchor,
                                width, height, False, local_width)
        if len(pts) >= 3:
            lanes.append(fit_lane(pts))
    return lanes


class LaneDetector:
    def __init__(self, repo: Path, weights: Path, config: str, device: str):
        import importlib
        import torch
        import torchvision.transforms as T
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        # the repo's utils.common imports its DALI training loader; inference does not need it
        sys.modules.setdefault("data.dali_data", types.SimpleNamespace(TrainCollect=None))
        from utils.config import Config
        cfg = Config.fromfile(str(repo / "configs" / f"{config}.py"))
        spec = UFLD_DATASETS.get(cfg.dataset)
        if spec is None:
            raise SystemExit(f"{config}: only {sorted(UFLD_DATASETS)} configs are wired here (got {cfg.dataset})")
        cfg.row_anchor, cfg.col_anchor = np.linspace(*spec["rows"], cfg.num_row), np.linspace(0, 1, cfg.num_col)
        model = importlib.import_module(spec["module"]).get_model(cfg)                  # moves itself to CUDA
        state = torch.load(weights, map_location="cpu")
        state = state.get("model", state)
        model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
        self.model, self.cfg, self.torch, self.device = model.eval(), cfg, torch, device
        self.aspect = spec["aspect"]
        self.decode = pred2coords if cfg.dataset == "CULane" else pred2coords_curvelanes
        self.transform = T.Compose([T.Resize((int(cfg.train_height / cfg.crop_ratio), cfg.train_width)), T.ToTensor(),
                                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def __call__(self, image: np.ndarray) -> list:
        """Lane lines as lists of (x, y) in the original image's pixels."""
        from PIL import Image
        h, w = image.shape[:2]
        pad = pad_to_aspect(h, w, self.aspect)
        padded = np.concatenate([np.zeros((pad, w, 3), image.dtype), image]) if pad else image
        x = self.transform(Image.fromarray(padded))[:, -self.cfg.train_height:, :][None].to(self.device)
        with self.torch.no_grad():
            pred = self.model(x)
        lanes = self.decode(pred, self.cfg.row_anchor, self.cfg.col_anchor, width=w, height=h + pad)
        lanes = [[(px, py - pad) for px, py in lane if py - pad >= 0 and -0.5 <= px < w - 0.5] for lane in lanes]
        return [lane for lane in lanes if len(lane) >= 2]


# ---------------------------------------------------------------- figures

def bev_panel(ax, rgb, title):
    ext = [LANE_GRID.y_max, LANE_GRID.y_min, LANE_GRID.x_min, LANE_GRID.x_max]
    ax.imshow(LANE_GRID.to_display(np.moveaxis(rgb, -1, 0)).transpose(1, 2, 0), extent=ext, aspect="equal",
              interpolation="nearest")
    ax.set_title(title, fontsize=7)
    ax.set_xlabel("y (m)", fontsize=7)
    ax.set_ylabel("x (m)", fontsize=7)
    ax.tick_params(labelsize=6)


def teacher_rgb(paint):
    img = np.full(paint.shape + (3,), 0.55)                                    # ignored: grey
    finite = np.isfinite(paint)
    img[finite] = 0.15                                                         # no paint: dark
    img[finite & (np.nan_to_num(paint) >= 0.5)] = (1.0, 0.85, 0.0)            # paint: yellow
    return img


def draw(path, title, image, maps, lanes, paint, preview, lifted, lidar_lines, threshold):
    """Overview: the four models on the image, the teacher in BEV, the Mask2Former fusion preview, every model lifted."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(22, 5.6))
    boxes = {"mask2former": [0.005, 0.50, 0.30, 0.40], "yolopv2": [0.31, 0.50, 0.30, 0.40],
             "ufld_culane": [0.005, 0.03, 0.30, 0.40], "ufld_curvelanes": [0.31, 0.03, 0.30, 0.40]}
    for model, box in boxes.items():
        ax = fig.add_axes(box)
        ax.imshow(image)
        ax.axis("off")
        label = MODEL_LABELS[model]
        if model in PIXEL_MODELS:
            m = maps.get(model)
            if m is not None:
                thr = threshold if model == "mask2former" else YOLOP_THRESHOLD
                overlay = np.zeros(m.shape + (4,))
                overlay[..., :3] = MODEL_COLORS[model]
                overlay[..., 3] = np.where(m >= thr, 0.85, 0.0)
                ax.imshow(overlay)
                label += f" (>= {thr})"
        else:
            for k, lane in enumerate(lanes.get(model) or []):
                xy = np.array(lane)
                ax.plot(xy[:, 0], xy[:, 1], "o-", ms=2.0, lw=1.3, color=LANE_COLORS[k % len(LANE_COLORS)])
            ax.set_xlim(-0.5, image.shape[1] - 0.5)
            ax.set_ylim(image.shape[0] - 0.5, -0.5)
            if lanes.get(model) is not None:
                label += f": {len(lanes[model])} lines"
        available = maps.get(model) is not None or lanes.get(model) is not None
        ax.set_title(label if available else f"{MODEL_LABELS[model]}: off", fontsize=8)
    a1 = fig.add_axes([0.625, 0.07, 0.115, 0.82])
    a2 = fig.add_axes([0.75, 0.07, 0.115, 0.82])
    a3 = fig.add_axes([0.875, 0.07, 0.115, 0.82])
    if paint is not None:
        bev_panel(a1, teacher_rgb(paint), "LiDAR teacher v1 paint\nyellow paint, dark none, grey ignored")
    else:
        a1.axis("off")
        a1.set_title("no teacher labels attached", fontsize=7)
    if preview is not None:
        img = np.full(preview.shape + (3,), 0.12)
        for i, c in enumerate(OUTCOME_COLORS):
            img[preview == i] = c
        bev_panel(a2, img, "Mask2Former fusion preview: green agree,\nyellow camera only, red conflict, blue LiDAR only")
    else:
        a2.axis("off")
    if lifted:
        img = np.full(LANE_GRID.shape + (3,), 0.12)
        if lidar_lines is not None:
            img[binary_dilation(lidar_lines, iterations=1)] = 0.85                # LiDAR paint lines: a white band
        for model in MODELS:
            if lifted.get(model) is not None:
                img[lifted[model]] = MODEL_COLORS[model]
        bev_panel(a3, img, "lifted line centres: yellow M2F, green YOLOPv2,\ncyan UFLD-CULane, pink UFLD-CurveLanes; "
                           "white LiDAR")
    else:
        a3.axis("off")
    fig.suptitle(title, fontsize=10)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)


def _outline(ax, score, top, level, **kw):
    """A contour at `level` of an image score map's rows [top, ...), when the map crosses it there."""
    part = score[top:]
    if (part >= level).any() and (part < level).any():
        ax.contour(np.arange(part.shape[1]), np.arange(top, top + part.shape[0]), part, levels=[level], **kw)


def draw_referee(path, title, image, camera, top, lookup, paint, preview, m2f, threshold, returns, maps, lanes):
    """The road part of the photo five times (see the module docstring)."""
    from matplotlib.figure import Figure
    h_img, w_img = image.shape[:2]
    crop_h = h_img - top
    row_h = 16.0 * crop_h / w_img
    fig = Figure(figsize=(16.0, 5 * (row_h + 0.32) + 0.3))
    axes = fig.subplots(5, 1)
    fig.subplots_adjust(left=0.005, right=0.995, top=1 - 0.3 / fig.get_figheight(), bottom=0.004, hspace=0.12)
    ext = (-0.5, w_img - 0.5, h_img - 0.5, top - 0.5)
    for ax in axes:
        ax.imshow(image[top:], extent=ext)
        ax.set_xlim(-0.5, w_img - 0.5)
        ax.set_ylim(h_img - 0.5, top - 0.5)
        ax.axis("off")
    axes[0].set_title(f"{title}   photo: the road up to 60 m (the referee)", fontsize=9)
    if paint is not None:
        rgba = np.zeros(LANE_GRID.shape + (4,))
        finite = np.isfinite(paint)
        rgba[finite & (np.nan_to_num(paint) < 0.5)] = (0.2, 0.45, 1.0, 0.30)
        rgba[finite & (np.nan_to_num(paint) >= 0.5)] = (1.0, 0.85, 0.0, 0.55)
        axes[1].imshow(cells_to_image(rgba, lookup), extent=ext, interpolation="nearest")
        if m2f is not None:
            _outline(axes[1], m2f, top, threshold, colors="white", linewidths=0.6)
        axes[1].set_title("LiDAR teacher v1 on the photo: yellow paint, blue no paint, clear ignored; white outline: "
                          "Mask2Former", fontsize=9)
    else:
        axes[1].set_title("LiDAR teacher: not attached", fontsize=9)
    if preview is not None:
        rgba = np.zeros(LANE_GRID.shape + (4,))
        for i, c in enumerate(OUTCOME_COLORS):
            rgba[preview == i] = c + (0.75,)
        axes[2].imshow(cells_to_image(rgba, lookup), extent=ext, interpolation="nearest")
        axes[2].set_title("Mask2Former fusion preview on the photo: green agree, yellow camera only, red conflict "
                          "(LiDAR says asphalt), blue LiDAR only", fontsize=9)
    else:
        axes[2].set_title("fusion preview: needs Mask2Former and the teacher", fontsize=9)
    xyz, ratio = returns
    uv, _, ok = project(xyz, camera)
    ok &= uv[:, 1] >= top - 0.5
    axes[3].scatter(uv[ok, 0], uv[ok, 1], c=ratio[ok], s=1.2, cmap="inferno", vmin=0.8, vmax=1.8, linewidths=0)
    axes[3].set_title("this scan's road returns, intensity / ring median (bright = paint; no scan accumulation: "
                      "a calibration check)", fontsize=9)
    parts = []
    if lanes.get("ufld_culane") is not None:
        for lane in lanes["ufld_culane"]:
            xy = np.array(lane)
            axes[4].plot(xy[:, 0], xy[:, 1], "--", lw=1.4, color=MODEL_COLORS["ufld_culane"])
        parts.append("cyan dashed UFLD-CULane")
    if lanes.get("ufld_curvelanes") is not None:
        for lane in lanes["ufld_curvelanes"]:
            xy = np.array(lane)
            axes[4].plot(xy[:, 0], xy[:, 1], "-", lw=1.2, color=MODEL_COLORS["ufld_curvelanes"])
        parts.append("pink solid UFLD-CurveLanes")
    if maps.get("yolopv2") is not None:
        _outline(axes[4], maps["yolopv2"], top, YOLOP_THRESHOLD, colors=[MODEL_COLORS["yolopv2"]], linewidths=0.8,
                 linestyles="dotted")
        parts.append("green dotted outline YOLOPv2")
    axes[4].set_title("line models: " + (", ".join(parts) if parts else "none run"), fontsize=9)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)


# ---------------------------------------------------------------- run

def _load_mask(path: Path):
    if not path.exists():
        return None
    with np.load(path) as z:
        return z["score"].astype(np.float32) / 255


def _load_lanes(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kitti-raw", type=Path, required=True, help="the raw drive folder, or a folder to search")
    p.add_argument("--sequence", default="2011_10_03_drive_0042_sync")
    p.add_argument("--frames", type=int, default=40, help="frames evenly spread over the drive")
    p.add_argument("--lane-labels", type=Path, help="where the lane teacher's output for the drive is (notebook 10)")
    p.add_argument("--no-mask2former", action="store_true")
    p.add_argument("--m2f-scale", type=float, default=2.0, help="upscale before Mask2Former (thin, far lines)")
    p.add_argument("--threshold", type=float, default=0.5, help="Mask2Former score drawn and counted as paint")
    p.add_argument("--yolop-weights", type=Path, help="YOLOPv2's TorchScript yolopv2.pt (none: skipped)")
    p.add_argument("--yolop-scale", type=float, default=1.0, help="image scale for YOLOPv2 (1.0: its own resolution)")
    p.add_argument("--ufld-repo", type=Path, help="a clone of Ultra-Fast-Lane-Detection-v2 (needed by both UFLD runs)")
    p.add_argument("--ufld-weights", type=Path, help="UFLD v2 CULane checkpoint (none: skipped)")
    p.add_argument("--ufld-config", default="culane_res34")
    p.add_argument("--ufld-curve-weights", type=Path, help="UFLD v2 CurveLanes checkpoint (none: skipped)")
    p.add_argument("--ufld-curve-config", default="curvelanes_res34")
    p.add_argument("--device", default=None)
    p.add_argument("--from-masks", action="store_true", help="reuse the saved model outputs in <out> (no models run)")
    p.add_argument("--no-diagnosis", action="store_true", help="skip the offset diagnosis (turn and height searches)")
    p.add_argument("--scan-paint-ratio", type=float, default=SCAN_PAINT_RATIO,
                   help="a road return this much brighter than its ring's median is paint in the scan reference")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    import torch
    from ocgf.datasets.bev_inputs import BEVInputConfig
    from ocgf.datasets.kitti_raw import KittiRawSequence
    from ocgf.datasets.locate import find_kitti_raw, find_outputs
    from ocgf.geometry.ground import ground_surface
    from ocgf.utils.atomic import save_npz, write_json

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    drive = find_kitti_raw(args.kitti_raw, args.sequence)
    if drive is None:
        raise SystemExit(f"no KITTI raw drive {args.sequence} under {args.kitti_raw}")
    seq = KittiRawSequence(drive)
    saved = {"mask2former": "masks", "yolopv2": "masks_yolop", "ufld_culane": "lanes", "ufld_curvelanes": "lanes_curve"}
    if args.from_masks:
        frames = sorted({int(q.stem) for sub in saved.values() if (args.out / sub).is_dir()
                         for q in (args.out / sub).iterdir() if q.suffix in (".npz", ".json")})
        if not frames:
            raise SystemExit(f"--from-masks: no saved model outputs in {args.out}; run the check once without it")
    else:
        frames = pick_frames(seq.usable_frames(), args.frames)
    lane_dir = None
    if args.lane_labels:
        found = find_outputs(args.lane_labels, seq.sequence, "teacher", "lane")
        lane_dir = found[0] if found else None
        print(f"lane teacher labels: {lane_dir or 'not found (no BEV panels, no precision or alignment numbers)'}")
    run = not args.from_masks
    m2f = MarkingSegmenter(device, args.m2f_scale) if run and not args.no_mask2former else None
    yolop = LaneLineSegmenter(args.yolop_weights, device, args.yolop_scale) if run and args.yolop_weights else None
    if run and (args.ufld_weights or args.ufld_curve_weights) and not args.ufld_repo:
        raise SystemExit("--ufld-weights / --ufld-curve-weights need --ufld-repo")
    ufld = LaneDetector(args.ufld_repo, args.ufld_weights, args.ufld_config, device) \
        if run and args.ufld_weights else None
    ufld_curve = LaneDetector(args.ufld_repo, args.ufld_curve_weights, args.ufld_curve_config, device) \
        if run and args.ufld_curve_weights else None
    cam = seq.camera
    rows = band_rows(cam, cam.height)
    dist = row_distance(cam, cam.height)
    fx = float(cam.K[0, 0])
    top = referee_top(dist)
    ground_cfg = BEVInputConfig().ground
    print(f"{seq.sequence}: {len(frames)} frames; device {device}; image rows per band {dict(zip(BANDS, rows))}; "
          f"referee crop from row {top}")

    per_frame, diags = [], []
    pooled = {m: {band_name(lo, hi): ([], []) for lo, hi in BANDS} for m in MODELS}
    for k, f in enumerate(frames, start=1):
        image = seq.image(f)
        fid = f"{f:010d}"
        if run:
            maps = {"mask2former": m2f(image) if m2f else None, "yolopv2": yolop(image) if yolop else None}
            lanes = {"ufld_culane": ufld(image) if ufld else None,
                     "ufld_curvelanes": ufld_curve(image) if ufld_curve else None}
            for model in PIXEL_MODELS:
                if maps[model] is not None:
                    save_npz(args.out / saved[model] / f"{fid}.npz",
                             score=(maps[model] * 255).round().astype(np.uint8))
            for model in ("ufld_culane", "ufld_curvelanes"):
                if lanes[model] is not None:
                    write_json(args.out / saved[model] / f"{fid}.json",
                               [[list(map(float, pt)) for pt in ln] for ln in lanes[model]])
        else:
            maps = {m: _load_mask(args.out / saved[m] / f"{fid}.npz") for m in PIXEL_MODELS}
            lanes = {m: _load_lanes(args.out / saved[m] / f"{fid}.json") for m in ("ufld_culane", "ufld_curvelanes")}
        paint = read_lane_targets(lane_dir / f"{fid}.npz")["lane_t"] if lane_dir else None
        points = seq.points(f)
        z_g, _ = ground_surface(points, BEVGrid(), ground_cfg)
        z_lane = refine(z_g)
        pixels = cell_pixels(z_lane, cam)

        scores = {m: maps[m] for m in PIXEL_MODELS if maps[m] is not None}
        scores.update({m: lines_score(lanes[m], image.shape[:2], dist, fx)
                       for m in ("ufld_culane", "ufld_curvelanes") if lanes[m] is not None})
        row = {"frame": f, "rows": {}, "lines_equivalent": {}, "fusion_preview": {}, "alignment": {}}
        preview, lifted, lidar_lines = None, {}, None
        for model, score in scores.items():
            thr = {"mask2former": args.threshold, "yolopv2": YOLOP_THRESHOLD}.get(model, 0.5)
            mask = score >= thr
            row["rows"][model] = row_coverage(mask, rows)
            if model in PIXEL_MODELS:
                row["lines_equivalent"][model] = lines_equivalent(mask, dist, fx, rows)
            if model in lanes and lanes[model] is not None:
                row.setdefault("lines", {})[model] = len(lanes[model])
            cells, seen = sample_cells(score, pixels, thr)
            lifted[model] = row_centres(cells)
            if paint is None:
                continue
            if model in PIXEL_MODELS:
                out, row["fusion_preview"][model] = fusion_outcomes(cells, seen, paint)
                if model == "mask2former":
                    preview = out                                          # the map drawn in BEV and on the photo
            per_band = alignment(cells, seen, paint)
            row["alignment"][model] = {b: alignment_stats(*v) for b, v in per_band.items()}
            for b, (d_, dy_) in per_band.items():
                pooled[model][b][0].append(d_)
                pooled[model][b][1].append(dy_)
            if lidar_lines is None:
                lidar_lines = row_centres(np.nan_to_num(paint) >= PAINT_CORE) & seen
        if paint is not None:
            row["teacher"] = teacher_coverage(paint)
            if scores and not args.no_diagnosis:
                thresholds = {m: {"mask2former": args.threshold, "yolopv2": YOLOP_THRESHOLD}.get(m, 0.5) for m in scores}
                diag = diagnose_frame(scores, thresholds, paint, scan_paint(points, z_g, args.scan_paint_ratio), z_lane,
                                      cam, pixels[2].reshape(LANE_GRID.shape))
                diags.append(diag)
                row["diagnosis"] = {m: {f"{kind}_{r}": frame_best(d[kind][r], grid)
                                        for kind, grid in (("yaw", YAW_GRID_DEG), ("height", DZ_GRID_M))
                                        for r in ("teacher", "scan")} for m, d in diag["models"].items()}
        per_frame.append(row)
        draw(args.out / "frames" / f"{fid}.png", seq.fid(f), image, maps, lanes, paint, preview, lifted, lidar_lines,
             args.threshold)
        draw_referee(args.out / "referee" / f"{fid}.png", seq.fid(f), image, cam, top, ground_lookup(cam, top, z_lane),
                     paint, preview, maps["mask2former"], args.threshold, road_returns(points, z_g), maps, lanes)
        if k % 10 == 0 or k == len(frames):
            print(f"  {k}/{len(frames)} frames", flush=True)

    def mean_of(key, model, sub=None):
        vals = {}
        for r in per_frame:
            for band, v in ((r.get(key) or {}).get(model) or {}).items():
                v = v if sub is None or v is None else v[sub]
                if v is not None:
                    vals.setdefault(band, []).append(v)
        return {band: round(float(np.mean(v)), 4) for band, v in vals.items()}

    def preview_mean(model):
        out = {}
        for band in (band_name(lo, hi) for lo, hi in BANDS):
            rows_b = [r["fusion_preview"][model][band] for r in per_frame if model in r["fusion_preview"]]
            if not rows_b:
                continue
            n = sum(r["camera_paint_cells"] for r in rows_b)
            out[band] = {"camera_paint_cells": n}
            for key in OUTCOMES[:3]:                                       # weighted by camera-paint cells
                out[band][key] = round(sum((r[key] or 0) * r["camera_paint_cells"] for r in rows_b) / n, 4) if n else None
            lo_ = [r["lidar_only"] for r in rows_b if r["lidar_only"] is not None]
            out[band]["lidar_only"] = round(float(np.mean(lo_)), 4) if lo_ else None
        return out

    present = [m for m in MODELS if any(m in r["rows"] for r in per_frame)]
    models = {}
    for m in present:
        models[m] = {"label": MODEL_LABELS[m], "rows_covered": mean_of("rows", m)}
        if m not in PIXEL_MODELS:
            models[m]["lines_per_frame"] = round(float(np.mean([r.get("lines", {}).get(m, 0) for r in per_frame])), 2)
    if "mask2former" in models:
        models["mask2former"].update(model=M2F_NAME, classes=M2F_CLASSES, scale=args.m2f_scale,
                                     threshold=args.threshold)
    if "yolopv2" in models:
        models["yolopv2"].update(scale=args.yolop_scale, threshold=YOLOP_THRESHOLD,
                                 tiled=None if yolop is None else bool(yolop.tiled))
    teacher, fusion, aligned = None, {}, {}
    if lane_dir is not None:
        bands = [band_name(lo, hi) for lo, hi in BANDS]
        teacher = {k: {b: round(float(np.mean([r["teacher"][b][k] for r in per_frame])), 4) for b in bands}
                   for k in ("paint", "no_paint", "ignored")}
        fusion = {m: preview_mean(m) for m in present if m in PIXEL_MODELS}
        aligned = {m: {b: alignment_stats(np.concatenate(d) if d else np.zeros(0),
                                          np.concatenate(dy) if dy else np.zeros(0))
                       for b, (d, dy) in pooled[m].items()} for m in present}
    summary = {
        "sequence": seq.sequence, "frames": frames, "device": device, "referee_top_row": top,
        "models": models, "teacher": teacher,
        "precision": {"lines_equivalent": {m: mean_of("lines_equivalent", m) for m in present if m in PIXEL_MODELS},
                      "fusion_preview": fusion, "alignment": aligned},
        "diagnosis": diagnosis_summary(diags),
        "note": "a zero-shot check; bands are flat-road rows at the nominal LiDAR height; nothing is ground truth",
        "per_frame": per_frame}
    write_json(args.out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("models", "teacher", "precision")}, indent=1))
    if summary["diagnosis"]:
        dg = summary["diagnosis"]
        print("offset diagnosis (best turn of the camera map in degrees, + = left; best lifting height in m):")
        for m in dg["yaw_search_deg"]:
            y, h = dg["yaw_search_deg"][m], dg["height_search_m"][m]
            print(f"  {MODEL_LABELS[m]:22} turn: teacher {y['teacher']['best']:+.1f}, scan {y['scan']['best']:+.1f} | "
                  f"height: teacher {h['teacher']['best']:+.2f}, scan {h['scan']['best']:+.2f}")


if __name__ == "__main__":
    main()
