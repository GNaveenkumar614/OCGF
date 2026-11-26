"""Road edges for a lane side without paint: kerbs and persistent obstacles from accumulated scans (OCGF code).

Many streets paint only a centre line: the car's lane ends at the kerb or at the parked cars on the other side. From the
same neighbouring scans as the paint (EdgeRaster.add, in the target frame's LiDAR frame):
- kerbs: a height map of the returns within ground_band of each scan's ground fit; a height change above kerb_step
  within kerb_span is a kerb (road camber of 2.5 % changes the height by under 1 cm over 0.3 m);
- persistent obstacles: cells where at least obstacle_scans scans, and at least obstacle_ratio of the scans that
  observe the cell, see a return obstacle_min to obstacle_max above the ground (parked cars, walls, poles). Traffic
  passing through a cell is above the ground in a few of the scans only, so it is not an edge.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ...geometry.bev_grid import BEVGrid
from .config import LaneConfig


class EdgeRaster:
    """Height sums and per-scan observation counts on an edge_res raster over the grid (extended by margin)."""

    def __init__(self, grid: BEVGrid, res: float, margin: float = 0.0):
        self.g = BEVGrid(grid.x_min - margin, grid.x_max + margin, grid.y_min, grid.y_max, res)
        n = self.g.shape[0] * self.g.shape[1]
        self.z_sum, self.z_count = np.zeros(n), np.zeros(n)
        self.high_scans, self.seen_scans = np.zeros(n, np.int64), np.zeros(n, np.int64)

    def _cells(self, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        inside = self.g.inside(xyz[:, 0], xyz[:, 1])
        ix, iy = self.g.index(xyz[inside, 0], xyz[inside, 1])
        return ix * self.g.shape[1] + iy, inside

    def add(self, ground: np.ndarray, high: np.ndarray) -> None:
        """One scan's near-ground and above-ground returns (target LiDAR frame)."""
        cg, inside = self._cells(ground)
        self.z_sum += np.bincount(cg, weights=ground[inside, 2], minlength=self.z_sum.size)
        self.z_count += np.bincount(cg, minlength=self.z_count.size)
        ch, _ = self._cells(high)
        self.high_scans[np.unique(ch)] += 1
        self.seen_scans[np.unique(np.r_[cg, ch])] += 1

    def height(self, sigma: float) -> np.ndarray:
        """[nx, ny] mean ground height, count-weighted Gaussian smoothing (sigma in m); NaN without support."""
        s = sigma / self.g.res
        w = ndimage.gaussian_filter(self.z_count.reshape(self.g.shape), s)
        v = ndimage.gaussian_filter(self.z_sum.reshape(self.g.shape), s)
        return np.where(w >= 0.5, v / np.maximum(w, 1e-9), np.nan)

    def obstacles(self, cfg: LaneConfig) -> np.ndarray:
        """[nx, ny] bool: persistent obstacles (see the module docstring)."""
        high, seen = self.high_scans.reshape(self.g.shape), self.seen_scans.reshape(self.g.shape)
        return (high >= cfg.obstacle_scans) & (high >= cfg.obstacle_ratio * seen)

    def edges(self, cfg: LaneConfig) -> tuple[np.ndarray, np.ndarray]:
        """(height, obstacle) for the boundary search: the height map is NaN within obstacle_clearance of an obstacle,
        where a car's lowest returns or a wall's base would pass for a kerb just before the obstacle itself."""
        obstacle = self.obstacles(cfg)
        r = int(np.ceil(cfg.obstacle_clearance / self.g.res))
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        near = ndimage.binary_dilation(obstacle, structure=(xx ** 2 + yy ** 2) <= r * r) if obstacle.any() else obstacle
        return np.where(near, np.nan, self.height(cfg.edge_res)), obstacle
