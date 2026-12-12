"""Road markings from accumulated LiDAR intensity (OCGF code).

One scan cannot show paint beyond a few metres: its rings are 0.5-1 m apart on the road, and a marking is 0.10-0.30 m
wide. Painted markings are retroreflective, though, so where scans are accumulated with the SLAM poses they stand out as
thin bright lines on a 5 cm raster (checked on drive 0000's dev sample, 2026-11-26). Steps:

1. scan_returns: a scan's returns within surface_band of the student's ground fit z_g, between min_range and
   max_range, with intensity divided by its ring's median over those returns (each laser has its own gain; the median
   road is about 1 afterwards); also its near-ground and above-ground returns for the road edges (edges.py).
2. FineRaster.add: those returns of neighbouring scans in the target frame's LiDAR frame, summed per 5 cm cell.
3. paint_evidence: the count-weighted mean at smooth_sigma minus the count-weighted background at background_sigma
   (residual), and the residual over its local spread (z). A plain top-hat on the raw cell means was tried first: with
   2-3 returns per cell their noise passed as paint all over the asphalt (dev sample, 2026-11-26).
4. detect_paint: paint where both are high, uncertain where either is only moderate (worn markings: the dev sample's
   parking-strip lines are about 10-20 % brighter than the asphalt); small specks removed.
5. paint_heatmap / paint_direction: the soft target on the lane grid (uncertain cells ignored) and the line direction.

Markings of every kind count as paint: lane lines, parking-bay lines, crossings, arrows. The ego lane (ego_lane.py)
picks the lines that bound the car's lane.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from ...geometry.bev_grid import BEVGrid
from ...geometry.ground import GroundConfig, ground_surface, height_above_ground
from .config import LaneConfig


def scan_returns(points: np.ndarray, cfg: LaneConfig, grid: BEVGrid = BEVGrid(),
                 ground: GroundConfig = GroundConfig()) -> dict:
    """The returns of one scan the teacher accumulates, in the scan's LiDAR frame, all inside the grid and between
    min_range and max_range: "surface" [M, 3] within surface_band of the ground fit z_g with "contrast" [M] (intensity
    relative to the ring's median road return); "ground" [G, 3] within ground_band, for the kerb height map; "high"
    [K, 3] obstacle_min to obstacle_max above z_g, for persistent obstacles."""
    p = np.asarray(points, np.float64)
    z_g, _ = ground_surface(p, grid, ground)
    inside, h = height_above_ground(p, z_g, grid)
    rng = np.hypot(p[:, 0], p[:, 1])
    near = inside & (rng >= cfg.min_range) & (rng <= cfg.max_range)
    h = np.nan_to_num(h, nan=np.inf)
    out = {"ground": p[near & (np.abs(h) < cfg.ground_band), :3],
           "high": p[near & (h >= cfg.obstacle_min) & (h <= cfg.obstacle_max), :3]}
    q = p[near & (np.abs(h) < cfg.surface_band)]
    ring = q[:, 4].astype(np.int64)
    contrast = np.full(len(q), np.nan)
    for r in np.unique(ring):
        m = ring == r
        med = np.median(q[m, 3])
        if m.sum() >= cfg.min_ring_returns and med > 0:
            contrast[m] = q[m, 3] / med
    ok = np.isfinite(contrast)
    out.update(surface=q[ok, :3], contrast=contrast[ok].astype(np.float32))
    return out


class FineRaster:
    """Summed contrast and return counts per raster_res cell over the grid's area (extended by margin behind and
    ahead), accumulated from many scans."""

    def __init__(self, grid: BEVGrid, res: float, margin: float = 0.0):
        self.fine = BEVGrid(grid.x_min - margin, grid.x_max + margin, grid.y_min, grid.y_max, res)
        n = self.fine.shape[0] * self.fine.shape[1]
        self.total, self.count = np.zeros(n), np.zeros(n, np.int64)

    def add(self, xyz: np.ndarray, contrast: np.ndarray) -> None:
        inside = self.fine.inside(xyz[:, 0], xyz[:, 1])
        ix, iy = self.fine.index(xyz[inside, 0], xyz[inside, 1])
        cell = ix * self.fine.shape[1] + iy
        self.total += np.bincount(cell, weights=contrast[inside], minlength=self.total.size)
        self.count += np.bincount(cell, minlength=self.count.size)

    def sums(self) -> np.ndarray:
        return self.total.reshape(self.fine.shape)

    def counts(self) -> np.ndarray:
        return self.count.reshape(self.fine.shape)

    def mean(self) -> np.ndarray:
        """[nx, ny] mean contrast per cell, NaN where no return fell (for display)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.count > 0, self.total / self.count, np.nan).reshape(self.fine.shape)


def _weighted_mean(total: np.ndarray, count: np.ndarray, sigma_cells: float) -> tuple[np.ndarray, np.ndarray]:
    """(Gaussian count-weighted mean, the smoothed count) of the per-cell sums: normalised convolution."""
    w = ndimage.gaussian_filter(count.astype(np.float64), sigma_cells)
    v = ndimage.gaussian_filter(total, sigma_cells)
    return v / np.maximum(w, 1e-9), w


def paint_evidence(total: np.ndarray, count: np.ndarray, cfg: LaneConfig) -> tuple[np.ndarray, np.ndarray]:
    """(residual, z) on the fine raster: the count-weighted mean contrast at smooth_sigma minus the background at
    background_sigma, and that residual over its count-weighted local spread (noise_sigma). NaN where the smoothed count
    is below min_support."""
    res = cfg.raster_res
    s, w = _weighted_mean(total, count, cfg.smooth_sigma / res)
    b, _ = _weighted_mean(total, count, cfg.background_sigma / res)
    resid = np.where(w >= cfg.min_support, s - b, np.nan)
    r0 = np.nan_to_num(resid)
    c = count.astype(np.float64)
    spread = np.sqrt(ndimage.gaussian_filter(r0 ** 2 * c, cfg.noise_sigma / res)
                     / np.maximum(ndimage.gaussian_filter(c, cfg.noise_sigma / res), 1e-9))
    return resid, resid / np.maximum(spread, 1e-3)


def _drop_specks(mask: np.ndarray, res: float, min_area: float) -> np.ndarray:
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if not n:
        return mask
    area = np.bincount(labels.ravel(), minlength=n + 1) * res ** 2
    return mask & (area[labels] >= min_area)


def detect_paint(resid: np.ndarray, z: np.ndarray, cfg: LaneConfig) -> tuple[np.ndarray, np.ndarray]:
    """(paint, uncertain) bool on the fine raster. Paint: residual above paint_contrast and z above paint_z, specks
    smaller than min_paint_area removed. Uncertain: not paint, but residual above uncertain_contrast and z above
    uncertain_z (faint or worn markings, or a speck); the lane target ignores it rather than calling it road."""
    r, zz = np.nan_to_num(resid, nan=-np.inf), np.nan_to_num(z, nan=-np.inf)
    strong = (r > cfg.paint_contrast) & (zz > cfg.paint_z)
    paint = _drop_specks(strong, cfg.raster_res, cfg.min_paint_area)
    uncertain = ((r > cfg.uncertain_contrast) & (zz > cfg.uncertain_z) | strong) & ~paint
    return paint, uncertain


def _fine_index(fine: BEVGrid, lane: BEVGrid):
    """Fine-raster indices of the lane grid's cell centres."""
    xs, ys = lane.center_grid()
    return fine.index(xs, ys)


def on_grid(values: np.ndarray, fine: BEVGrid, lane: BEVGrid) -> np.ndarray:
    """A fine-raster array sampled at the lane grid's cell centres."""
    ix, iy = _fine_index(fine, lane)
    return values[ix, iy]


def _disc(radius: float, res: float) -> np.ndarray:
    r = int(np.ceil(radius / res))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return (xx ** 2 + yy ** 2) <= r * r


def observed(counts: np.ndarray, fine: BEVGrid, radius: float) -> np.ndarray:
    """[nx, ny] bool on the fine raster: a cell within radius holds a return (bridges the gaps between rings)."""
    return ndimage.binary_dilation(counts > 0, structure=_disc(radius, fine.res))


def paint_heatmap(paint: np.ndarray, uncertain: np.ndarray, known: np.ndarray, fine: BEVGrid, lane: BEVGrid,
                  cfg: LaneConfig, added: np.ndarray | None = None, added_score: np.ndarray | None = None,
                  conflict: np.ndarray | None = None) -> np.ndarray:
    """[nx, ny] float32 on the lane grid: exp(-d^2 / 2 sigma^2), d = distance to the nearest paint cell; NaN where
    unknown, and where uncertain paint lies within heatmap_sigma of a cell whose target would be below 0.5.
    Lane teacher v2 (camera.py), all on the fine raster: camera paint the LiDAR could not decide (`added`) adds
    score x exp(-d^2 / 2 sigma^2) where that is higher (score: added_score at the nearest added cell) and makes the
    cells within 2 sigma of it known; camera paint on asphalt the LiDAR saw as clear (`conflict`) is ignored like
    uncertain paint. Without them the result is v1's."""
    s2 = 2 * cfg.heatmap_sigma ** 2
    if paint.any():
        d = ndimage.distance_transform_edt(~paint, sampling=fine.res)
        heat = np.exp(-on_grid(d, fine, lane) ** 2 / s2)
    else:
        heat = np.zeros(lane.shape)
    if added is not None and added.any():
        d, (ix, iy) = ndimage.distance_transform_edt(~added, sampling=fine.res, return_indices=True)
        heat = np.maximum(heat, on_grid(added_score[ix, iy] * np.exp(-d ** 2 / s2), fine, lane))
        known = known | on_grid(d <= 2 * cfg.heatmap_sigma, fine, lane)
    for ignore in (uncertain, conflict):
        if ignore is not None and ignore.any():
            near = on_grid(ndimage.binary_dilation(ignore, structure=_disc(cfg.heatmap_sigma, fine.res)), fine, lane)
            heat = np.where(near & (heat < 0.5), np.nan, heat)
    return np.where(known, heat, np.nan).astype(np.float32)


def line_orientation(paint: np.ndarray, res: float, cfg: LaneConfig) -> tuple[np.ndarray, np.ndarray]:
    """(2θ, coherence) on the fine raster from the structure tensor of the smoothed paint mask: θ is the line
    direction (from +x towards +y), coherence in [0, 1] is near 1 for lines and near 0 for blobs. 2θ, because a line
    has no front or back."""
    s = cfg.direction_sigma / res
    f = ndimage.gaussian_filter(paint.astype(np.float64), s)
    gx, gy = ndimage.sobel(f, axis=0), ndimage.sobel(f, axis=1)
    jxx, jyy, jxy = (ndimage.gaussian_filter(v, 2 * s) for v in (gx * gx, gy * gy, gx * gy))
    trace = jxx + jyy
    coherence = np.where(trace > 1e-12, np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / np.maximum(trace, 1e-12), 0.0)
    # the gradient runs across the line: the line is at the gradient's angle + 90 deg, so 2θ = 2φ + 180 deg
    two_theta = np.arctan2(2 * jxy, jxx - jyy) + np.pi
    return two_theta, coherence


def paint_direction(two_theta: np.ndarray, coherence: np.ndarray, heat: np.ndarray, fine: BEVGrid, lane: BEVGrid,
                    cfg: LaneConfig) -> np.ndarray:
    """[2, nx, ny] float32 on the lane grid: (cos 2θ, sin 2θ) where the lane target is above 0.5 and the paint is
    line-like (coherence above min_coherence); NaN elsewhere."""
    out = np.full((2,) + lane.shape, np.nan, np.float32)
    t, c = on_grid(two_theta, fine, lane), on_grid(coherence, fine, lane)
    ok = (np.nan_to_num(heat) > 0.5) & (c > cfg.min_coherence)
    out[0][ok], out[1][ok] = np.cos(t[ok]), np.sin(t[ok])
    return out
