"""Lane inputs and targets of the student (branch lanes/v1); numpy only.

Inputs, from the current scan and the calibration only, as every other student input (built in
student_sample.build_sample when lanes are on):
  grid_uv_lane [400, 320, 2]  each lane-grid cell's ground point in the prepared image (grid_sample coordinates), at
                              the ground height of its 0.25 m cell
  M_C_lane     [400, 320]     the camera sees that ground point (M_C of the 0.25 m cell, inside the real image)
  P_L          [2, 400, 320]  paint_raster: the scan's road-surface returns (within surface_band of z_g), intensity
                              divided by its ring's road median as the lane teacher normalises it; channel 0 the mean
                              minus 1 (0 where empty), channel 1 log(1 + returns). One scan shows paint only near the
                              car (rings are 0.5-1 m apart on the road); the camera carries lanes farther out.
Targets, from the lane teacher's files (ocgf/teachers/lane; read here, never imported):
  lane_t [400, 320], dir_t [2, 400, 320], ego_t [200, 160]   as the teacher wrote them (NaN ignored)
  lane_img_t [H/4, W/4]   image_lane_target: the paint target in the prepared image at stride 4, so the image head
                          trains on the same teacher: each pixel's ray meets the ground surface (two passes: the
                          calibrated plane, then the scan's z_g there), and the pixel takes that lane cell's target;
                          NaN where the ray misses the lane grid, leaves the real image, or the camera cannot see the
                          ground there (M_C)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..geometry.bev_grid import BEVGrid
from ..geometry.transforms import invert_rigid

LANE_GRID = BEVGrid(res=0.125)               # twice the BEV grid's resolution, same extent (400 x 320)
LANE_STRIDE = 4                              # the image head's stride (the camera stem's stride-4 level)
SURFACE_BAND = 0.10                          # m, as the lane teacher's surface_band
MIN_RING_RETURNS = 20


def refine(values: np.ndarray) -> np.ndarray:
    """A [nx, ny] array of the 0.25 m grid on the 0.125 m lane grid (each cell repeated 2 x 2)."""
    return np.repeat(np.repeat(values, 2, axis=0), 2, axis=1)


def paint_raster(points, z_g: np.ndarray, grid: BEVGrid = BEVGrid(), lane: BEVGrid = LANE_GRID) -> np.ndarray:
    """[2, nx, ny] float32 on the lane grid from one scan [N, >= 4] (x, y, z, intensity, ring): see the module
    docstring. Without a ring column all points count as one ring."""
    p = np.asarray(points, np.float64)
    out = np.zeros((2,) + lane.shape, np.float32)
    inside = grid.inside(p[:, 0], p[:, 1])
    p = p[inside]
    ix, iy = grid.index(p[:, 0], p[:, 1])
    q = p[np.abs(p[:, 2] - z_g[ix, iy]) < SURFACE_BAND]
    if not len(q):
        return out
    ring = q[:, 4].astype(np.int64) if q.shape[1] > 4 else np.zeros(len(q), np.int64)
    contrast = np.full(len(q), np.nan)
    for r in np.unique(ring):
        m = ring == r
        med = np.median(q[m, 3])
        if m.sum() >= MIN_RING_RETURNS and med > 0:
            contrast[m] = q[m, 3] / med
    ok = np.isfinite(contrast)
    lx, ly = lane.index(q[ok, 0], q[ok, 1])
    cell = lx * lane.shape[1] + ly
    n = np.bincount(cell, minlength=lane.shape[0] * lane.shape[1])
    s = np.bincount(cell, weights=contrast[ok], minlength=n.size)
    out[0] = np.where(n > 0, s / np.maximum(n, 1) - 1.0, 0.0).reshape(lane.shape)
    out[1] = np.log1p(n).reshape(lane.shape)
    return out


def image_lane_target(lane_t: np.ndarray, z_g: np.ndarray, m_c: np.ndarray, camera, real_rows: int,
                      real_cols: tuple[int, int], plane_z0: float = -1.73, grid: BEVGrid = BEVGrid(),
                      lane: BEVGrid = LANE_GRID, stride: int = LANE_STRIDE) -> np.ndarray:
    """[H/stride, W/stride] float32: the lane target seen from the prepared camera (see the module docstring).
    camera: the prepared image's calibration; m_c [nx, ny] on `grid`."""
    h, w = camera.height // stride, camera.width // stride
    jj, ii = np.meshgrid(np.arange(w), np.arange(h))
    u = stride * jj + (stride - 1) / 2.0                     # pixel-area convention: feature j covers [4j, 4j + 4)
    v = stride * ii + (stride - 1) / 2.0
    rays = np.stack([u, v, np.ones_like(u)], axis=-1) @ np.linalg.inv(camera.K).T
    T = invert_rigid(np.asarray(camera.T_cam_lidar, np.float64))
    d, o = rays @ T[:3, :3].T, T[:3, 3]
    down = d[..., 2] < -1e-6
    z = np.full(u.shape, plane_z0)
    for _ in range(2):                                       # the plane first, then the scan's ground height there
        t = np.where(down, (z - o[2]) / np.where(down, d[..., 2], -1.0), np.nan)
        x, y = o[0] + t * d[..., 0], o[1] + t * d[..., 1]
        on = down & grid.inside(np.nan_to_num(x, nan=-1e9), np.nan_to_num(y, nan=-1e9))
        gx, gy = grid.index(np.where(on, x, grid.x_min), np.where(on, y, grid.y_min))
        z = np.where(on, z_g[gx, gy], plane_z0)
    real = (v < real_rows - 0.5) & (u >= real_cols[0] - 0.5) & (u < real_cols[1] - 0.5)
    ok = on & real & (t > 0) & m_c[gx, gy] & lane.inside(np.nan_to_num(x, nan=-1e9), np.nan_to_num(y, nan=-1e9))
    lx, ly = lane.index(np.where(ok, x, lane.x_min), np.where(ok, y, lane.y_min))
    return np.where(ok, lane_t[lx, ly], np.nan).astype(np.float32)


def empty_lane_targets(grid: BEVGrid = BEVGrid(), lane: BEVGrid = LANE_GRID) -> dict:
    """All-ignored lane targets, for a frame the lane teacher did not label."""
    return {"lane_t": np.full(lane.shape, np.nan, np.float32),
            "dir_t": np.full((2,) + lane.shape, np.nan, np.float32),
            "ego_t": np.full(grid.shape, np.nan, np.float32)}


def read_lane_targets(path) -> dict:
    """The lane teacher's targets for one frame (<lane_dir>/<frame>.npz); all ignored when the file is missing."""
    path = Path(path)
    if not path.is_file():
        return empty_lane_targets()
    with np.load(path) as f:
        return {"lane_t": f["paint"].astype(np.float32), "dir_t": f["direction"].astype(np.float32),
                "ego_t": f["ego_lane"].astype(np.float32)}
