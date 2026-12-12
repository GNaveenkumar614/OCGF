"""Camera evidence for the lane teacher: lane teacher v2 (branch lanes/v2-camera-teacher; approach B decided
2026-12-09, the camera model UFLD v2 CurveLanes chosen 2026-12-12). numpy only: the model ran before, offline
(scripts/run_lane_camera.py, ocgf/teachers/lane/ufld.py), and left each frame's lane lines as image points with an
existence score.

The teacher fuses them with its LiDAR paint on the fine raster (label.LaneTeacher.label_frame):
1. lift_lines: each line, resampled every camera_densify_px pixels along the image, meets the ground: the calibrated
   plane first, then twice at the accumulated ground height under the point found (the near-ground returns of all the
   scans the frame accumulates, smoothed by camera_ground_sigma; the plane where there are none). Points the camera
   cannot see are dropped: off the raster, behind the car, or where the current scan's camera visibility M_C says the
   ground is hidden (the model draws lines on through cars). Consecutive points at most camera_join apart are joined.
2. draw_lines: those polylines camera_line_width wide on the fine raster, each cell carrying its line's score.
3. fuse, the rules decided on 2026-12-09, per fine cell of a camera line:
     agree     LiDAR paint within camera_tolerance: paint, the LiDAR's own
     added     the LiDAR is undecided there (no return within coverage_radius, or faint "uncertain" paint): paint,
               with the camera's score as its target (paint.paint_heatmap)
     conflict  the LiDAR saw clear asphalt there: ignored (NaN), neither paint nor "no paint"
   Cells without a camera line keep the LiDAR's label. The fused paint (LiDAR paint + added) gives the lane target, the
   line direction and the ego lane, so a camera-only line can bound the ego lane.
The camera model was trained on CurveLanes' human lane annotations (another domain and country): those labels enter
the lane path here, and only there.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from ...geometry.bev_grid import BEVGrid
from ...geometry.transforms import invert_rigid
from .config import LaneConfig

AGREE, ADDED, CONFLICT = 0, 1, 2           # camera_outcome on the lane grid; -1: no camera line


def read_lines(path) -> dict | None:
    """A frame's camera lines (<frame>.json of run_lane_camera.py) as {"lines": [[K, 2] float arrays in image
    pixels], "scores": [float]}; None when the file is missing (the camera step did not reach that frame)."""
    path = Path(path)
    if not path.is_file():
        return None
    d = json.loads(path.read_text())
    lines = [np.asarray(line, np.float64).reshape(-1, 2) for line in d.get("lines", [])]
    scores = [float(s) for s in d.get("scores", [1.0] * len(lines))]
    return {"lines": lines, "scores": scores}


def densify(points: np.ndarray, step_px: float) -> np.ndarray:
    """An image polyline [K, 2] resampled every step_px pixels along its length (ends kept)."""
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) < 2:
        return p
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = np.r_[np.arange(0.0, s[-1], step_px), s[-1]]
    return np.column_stack([np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])])


def ground_points(uv: np.ndarray, camera, z_map: np.ndarray, z_grid: BEVGrid, plane_z: float,
                  passes: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """(xyz [N, 3], ok [N]): where the rays of the pixels uv [N, 2] meet the ground, in the LiDAR frame. The plane at
    plane_z first, then `passes` times at the height z_map (on z_grid; NaN: no data, the plane) under the point found.
    ok: the ray points down and meets the ground in front of the camera."""
    uv = np.asarray(uv, np.float64).reshape(-1, 2)
    T = invert_rigid(np.asarray(camera.T_cam_lidar, np.float64))
    d = (np.column_stack([uv, np.ones(len(uv))]) @ np.linalg.inv(camera.K).T) @ T[:3, :3].T
    c = T[:3, 3]
    down = d[:, 2] < -1e-9
    z = np.full(len(uv), float(plane_z))
    for k in range(passes + 1):
        t = np.where(down, (z - c[2]) / np.where(down, d[:, 2], -1.0), np.nan)
        x, y = c[0] + t * d[:, 0], c[1] + t * d[:, 1]
        if k == passes:
            break
        on = down & z_grid.inside(np.nan_to_num(x, nan=-1e9), np.nan_to_num(y, nan=-1e9))
        gx, gy = z_grid.index(np.where(on, x, z_grid.x_min), np.where(on, y, z_grid.y_min))
        zz = z_map[gx, gy]
        z = np.where(on & np.isfinite(zz), zz, plane_z)
    ok = down & (t > 0)
    return np.column_stack([x, y, z]), ok


def lift_lines(lines: list, scores: list, camera, z_map: np.ndarray, z_grid: BEVGrid, visible: np.ndarray,
               vis_grid: BEVGrid, fine: BEVGrid, cfg: LaneConfig, plane_z: float) -> list:
    """[(xy [K, 2], score)]: the camera lines on the ground (LiDAR frame), split where points are dropped (unseen,
    off the raster) or lie more than camera_join apart; pieces of a single point are left out."""
    out = []
    for line, score in zip(lines, scores):
        if score < cfg.camera_min_score or len(line) < 2:
            continue
        xyz, ok = ground_points(densify(line, cfg.camera_densify_px), camera, z_map, z_grid, plane_z)
        x, y = np.nan_to_num(xyz[:, 0], nan=-1e9), np.nan_to_num(xyz[:, 1], nan=-1e9)
        ok &= fine.inside(x, y) & vis_grid.inside(x, y)
        vx, vy = vis_grid.index(np.where(ok, x, vis_grid.x_min), np.where(ok, y, vis_grid.y_min))
        ok &= visible[vx, vy]
        xy = xyz[:, :2]
        step = np.r_[np.inf, np.linalg.norm(np.diff(xy, axis=0), axis=1)]
        new = ~ok | np.r_[True, ~ok[:-1]] | (step > cfg.camera_join)        # a piece starts here
        piece = np.cumsum(new)
        for k in np.unique(piece[ok]):
            sel = ok & (piece == k)
            if sel.sum() >= 2:
                out.append((xy[sel], float(score)))
    return out


def draw_lines(segments: list, fine: BEVGrid, width: float) -> tuple[np.ndarray, np.ndarray]:
    """(band [nx, ny] bool, score [nx, ny] float32) on the fine raster: the cells whose centre lies within width / 2 of
    a lifted line's centre cells, carrying the score of the nearest one (the higher where lines cross)."""
    centre = np.zeros(fine.shape, bool)
    score = np.zeros(fine.shape, np.float32)
    for xy, s in segments:
        seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
        dist = np.r_[0.0, np.cumsum(seg)]
        t = np.r_[np.arange(0.0, dist[-1], fine.res / 2), dist[-1]]
        px, py = np.interp(t, dist, xy[:, 0]), np.interp(t, dist, xy[:, 1])
        inside = fine.inside(px, py)
        ix, iy = fine.index(px[inside], py[inside])
        centre[ix, iy] = True
        np.maximum.at(score, (ix, iy), np.float32(s))
    if not centre.any():
        return centre, score
    d, (ix, iy) = ndimage.distance_transform_edt(~centre, sampling=fine.res, return_indices=True)
    band = d <= width / 2 + 1e-9
    return band, np.where(band, score[ix, iy], 0.0).astype(np.float32)


def _disc(radius: float, res: float) -> np.ndarray:
    r = int(np.ceil(radius / res - 1e-9))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) * res ** 2 <= radius ** 2 + 1e-12


def fuse(paint: np.ndarray, uncertain: np.ndarray, seen: np.ndarray, band: np.ndarray, fine: BEVGrid,
         cfg: LaneConfig) -> dict:
    """The camera band's cells by outcome (bool, fine raster): agree, added and conflict (the module docstring)."""
    near = ndimage.binary_dilation(paint, structure=_disc(cfg.camera_tolerance, fine.res)) if paint.any() else paint
    clear = seen & ~paint & ~uncertain
    return {"agree": band & near, "added": band & ~near & ~clear, "conflict": band & ~near & clear}


def outcome_map(fused: dict) -> np.ndarray:
    """[nx, ny] int8 on the fine raster: AGREE, ADDED, CONFLICT, -1 elsewhere."""
    out = np.full(fused["agree"].shape, -1, np.int8)
    out[fused["conflict"]], out[fused["added"]], out[fused["agree"]] = CONFLICT, ADDED, AGREE
    return out


def outcome_on_grid(fused: dict, fine: BEVGrid, lane: BEVGrid) -> np.ndarray:
    """[nx, ny] int8 on the lane grid: the outcome of any fine cell inside the lane cell (3 x 3 samples over it;
    agree over added over conflict), -1 where none. Sampling the centre alone misses half of a line's cells."""
    reach = (lane.res - fine.res) / 2
    out = np.full(lane.shape, -1, np.int8)
    for key, code in (("conflict", CONFLICT), ("added", ADDED), ("agree", AGREE)):
        hit = np.zeros(lane.shape, bool)
        for dx in (-reach, 0.0, reach):
            for dy in (-reach, 0.0, reach):
                hit |= sample_on(fused[key], fine, lane, dx=dx, dy=dy)
        out[hit] = code
    return out


def sample_on(values: np.ndarray, src: BEVGrid, dst: BEVGrid, fill=False, dx: float = 0.0,
              dy: float = 0.0) -> np.ndarray:
    """values on grid src at the cell centres of grid dst (moved by dx, dy); `fill` outside src."""
    xs, ys = dst.center_grid()
    xs, ys = xs + dx, ys + dy
    inside = src.inside(xs, ys)
    ix, iy = src.index(np.where(inside, xs, src.x_min), np.where(inside, ys, src.y_min))
    return np.where(inside, values[ix, iy], fill)


def camera_counts(paint: np.ndarray, band: np.ndarray, fused: dict, visible_fine: np.ndarray, fine: BEVGrid,
                  grid: BEVGrid, cfg: LaneConfig) -> dict:
    """Fine-cell counts on the BEV grid's area, pooled over frames for the summary: camera-line cells by outcome, the
    LiDAR paint the camera can see, and of that the part with no camera line within camera_tolerance."""
    xs, ys = fine.center_grid()
    area = grid.inside(xs, ys)
    lid = paint & visible_fine & area
    near_band = ndimage.binary_dilation(band, structure=_disc(cfg.camera_tolerance, fine.res)) if band.any() else band
    return {"camera_cells": int((band & area).sum()),
            **{f"camera_{k}": int((fused[k] & area).sum()) for k in ("agree", "added", "conflict")},
            "lidar_paint_visible": int(lid.sum()), "lidar_only": int((lid & ~near_band).sum())}
