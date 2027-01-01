"""Lane 1: the lane the car drives in, picked from the student's ego-lane head, with its road points and polygons
(branch lanes/ego-lane-1, CLAUDE.md 2026-12-31). Inference-time post-processing of predictions only (numpy): it never
changes the free-space outputs, and it uses no ground truth and no teacher labels.

Selection: the cells with p_ego >= threshold, split into connected regions (8-neighbourhood); lane 1 is the region with
the most cells in the start zone ahead of the car (start_x metres ahead, within start_half_width of the car's centre
line). It is accepted only if it looks like a lane: centre-line length >= min_length and median width (measured across
the lane, so a curve does not widen it) within [min_width, max_width], the lane teacher's own limits. Statuses:
  ok              lane 1 found
  no_marked_lane  the model sees no marked lane (shown as "no marked lane"): no cell reaches the threshold, or
                  (decide_from) lane 1's region reaches less than min_length beyond decide_from (reason given)
  rejected        lane-like cells exist, but none ahead of the car, or the region fails a limit (reason given)
The width is measured on that region, whatever bounds it: the ego head predicts the region itself, with or without a
marking the paint head sees. "region" keeps the measured region of a frame without lane 1, for display only.

decide_from (rule D, 2027-01-01): the lane teacher labels "no lane" only where the camera sees the road beside the
path, from about 5.3 m ahead (the camera's first ground view, measured on drive 0000, the drive the no-lane labels come
from), while every frame with a lane labels the cells in front of the car "lane". So the ego head's output closer than
decide_from was never taught "no lane" and says nothing about it (p_ego 0.75-0.95 there on all ten no-lane frames of
0000 it trained on). Whether lane 1 exists is therefore decided beyond decide_from: its region must reach min_length
of centre line there (judged_length_m). An accepted lane 1 is still drawn from the car, length_m is its whole length,
and the width limits are checked on the whole region. decide_from = 0 gives the rule before 2027-01-01, under which a
short region is rejected ("shorter than min_length").

The polygons are the region's outline row by row (one row every polygon_step metres ahead): in BEV metres (LiDAR frame:
x ahead, y left) and, lifted to the ground height and projected, in image pixels (rows whose two edges are in view).
Road points: scan points within road_band of the ground (z_g) in lane-1 cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..geometry.bev_grid import BEVGrid


@dataclass(frozen=True)
class Lane1Config:
    threshold: float = 0.5            # p_ego at or above this is ego lane (as c_free)
    start_x: tuple = (0.0, 15.0)      # m ahead: the zone lane 1 must start in ...
    start_half_width: float = 1.0     # ... within this distance of the car's centre line (y = 0)
    min_length: float = 5.0           # m of centre line (the lane teacher's min_lane_length)
    decide_from: float = 5.3          # m ahead: lane 1 must reach min_length beyond this (rule D, docstring); 0 = off
    min_width: float = 2.2            # m, median across the lane (the teacher's limits)
    max_width: float = 5.0
    road_band: float = 0.15           # m from z_g: a road-surface point (the training targets' ground returns)
    polygon_step: float = 1.0         # m between polygon rows
    label_x: float = 10.0             # m ahead: where the "1" is placed (the nearest lane row)


def _rows(mask: np.ndarray, grid: BEVGrid):
    """(x [R], y_right [R], y_left [R]) of the rows of the mask that hold cells: each row's outer cell edges."""
    xs, ys = grid.centers()
    rows = np.flatnonzero(mask.any(1))
    right = np.array([ys[np.flatnonzero(mask[r]).min()] - grid.res / 2 for r in rows])
    left = np.array([ys[np.flatnonzero(mask[r]).max()] + grid.res / 2 for r in rows])
    return xs[rows], right, left


def lane_shape(x: np.ndarray, right: np.ndarray, left: np.ndarray) -> tuple[float, float]:
    """(centre-line length m, median width m across the lane) of a region given row by row."""
    centre = (right + left) / 2
    if len(x) == 0:
        return 0.0, 0.0
    if len(x) == 1:                                             # one row: no length to speak of
        return 0.0, float(left[0] - right[0])
    slope = np.gradient(centre, x)
    width = (left - right) / np.sqrt(1.0 + slope ** 2)          # a row cuts a slanted lane obliquely
    length = float(np.sum(np.hypot(np.diff(x), np.diff(centre))) + (x[1] - x[0]))
    return length, float(np.median(width))


def select_lane1(p_ego: np.ndarray, grid: BEVGrid = BEVGrid(), cfg: Lane1Config = Lane1Config()) -> dict:
    """Lane 1 from one frame's p_ego [nx, ny] (module docstring): {"status", "reason", "mask" [nx, ny] bool,
    "region" [nx, ny] bool (the region measured: lane 1, or the one without lane 1; empty when none was picked),
    "length_m", "judged_length_m" (the part beyond decide_from), "width_m", "rows" (x, y_right, y_left of the polygon
    rows), "polygon_bev" [[x, y], ...] (left edge ahead, then right edge back), "label_xy"}."""
    out = {"status": "no_marked_lane", "reason": None, "mask": np.zeros(grid.shape, bool),
           "region": np.zeros(grid.shape, bool), "length_m": 0.0, "judged_length_m": 0.0,
           "width_m": 0.0, "rows": (np.zeros(0), np.zeros(0), np.zeros(0)), "polygon_bev": [], "label_xy": None}
    lane = np.nan_to_num(p_ego, nan=0.0) >= cfg.threshold
    if not lane.any():
        return out
    labels, n = ndimage.label(lane, structure=np.ones((3, 3), bool))
    gx, gy = grid.center_grid()
    start = (gx >= cfg.start_x[0]) & (gx <= cfg.start_x[1]) & (np.abs(gy) <= cfg.start_half_width)
    counts = np.bincount(labels[start & lane], minlength=n + 1)
    counts[0] = 0
    if not counts.any():
        out.update(status="rejected", reason="no ego-lane cells ahead of the car")
        return out
    mask = labels == int(np.argmax(counts))
    x, right, left = _rows(mask, grid)
    length, width = lane_shape(x, right, left)
    judged = lane_shape(*_rows(mask & (gx >= cfg.decide_from), grid))[0] if cfg.decide_from > 0 else length
    out.update(region=mask, length_m=round(length, 2), judged_length_m=round(judged, 2), width_m=round(width, 2))
    if cfg.decide_from > 0 and judged < cfg.min_length:      # rule D: no lane on the road the teacher can judge
        out.update(status="no_marked_lane",
                   reason=f"{judged:.1f} m of ego lane beyond {cfg.decide_from:g} m; {cfg.min_length:g} m needed")
        return out
    if length < cfg.min_length:
        out.update(status="rejected", reason=f"shorter than {cfg.min_length:g} m")
        return out
    if not cfg.min_width <= width <= cfg.max_width:
        out.update(status="rejected", reason=f"width outside {cfg.min_width:g}-{cfg.max_width:g} m")
        return out
    step = max(int(round(cfg.polygon_step / grid.res)), 1)
    keep = np.unique(np.r_[np.arange(0, len(x), step), len(x) - 1])
    x, right, left = x[keep], right[keep], left[keep]
    k = int(np.argmin(np.abs(x - cfg.label_x)))
    out.update(status="ok", mask=mask, rows=(x, right, left),
               polygon_bev=[[round(float(a), 3), round(float(b), 3)] for a, b in
                            list(zip(x, left)) + list(zip(x[::-1], right[::-1]))],
               label_xy=(float(x[k]), float((right[k] + left[k]) / 2)))
    return out


def image_polygon(rows, ground_z, grid: BEVGrid, camera) -> list:
    """The lane-1 polygon in image pixels: each row's two edges lifted to the ground height of their cell (ground_z
    [nx, ny], e.g. the scan's z_g) and projected; only rows whose two edges are both in the image."""
    from ..geometry.projection import project
    x, right, left = rows
    if not len(x):
        return []
    pts = []
    for y, inward in ((left, -1e-6), (right, 1e-6)):           # an edge lies on a cell border: take the lane's cell
        inside = grid.inside(x, y + inward)
        ix, iy = grid.index(np.where(inside, x, grid.x_min), np.where(inside, y + inward, grid.y_min))
        z = np.where(inside, ground_z[np.clip(ix, 0, grid.shape[0] - 1), np.clip(iy, 0, grid.shape[1] - 1)], np.nan)
        uv, _, ok = project(np.column_stack([x, y, z]), camera)
        pts.append((uv, ok & inside))
    (uv_l, ok_l), (uv_r, ok_r) = pts
    both = ok_l & ok_r
    if not both.any():
        return []
    poly = np.concatenate([uv_l[both], uv_r[both][::-1]])
    return [[round(float(u), 1), round(float(v), 1)] for u, v in poly]


def road_points(height: np.ndarray, cell: np.ndarray, mask: np.ndarray, cfg: Lane1Config = Lane1Config()) -> np.ndarray:
    """[N] bool: the points (height above z_g [N], flat cell index [N]) that are road surface in lane-1 cells."""
    return (np.abs(height) <= cfg.road_band) & mask.reshape(-1)[cell]


def export_row(fid: str, frame: int, lane: dict, image_poly: list, n_points: int, cfg: Lane1Config) -> dict:
    """One line of lane1.jsonl."""
    return {"fid": fid, "frame": int(frame), "status": lane["status"], "reason": lane["reason"],
            "length_m": lane["length_m"], "judged_length_m": lane["judged_length_m"], "width_m": lane["width_m"],
            "polygon_bev": lane["polygon_bev"], "polygon_image": image_poly, "road_points": int(n_points),
            "threshold": cfg.threshold, "decide_from_m": cfg.decide_from,
            "frame_axes": "BEV: LiDAR frame, x ahead, y left, metres; image: original image pixels (u right, v down)"}
