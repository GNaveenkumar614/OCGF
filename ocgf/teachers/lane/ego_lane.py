"""The ego lane from the car's path, the detected paint and the road edges (OCGF code).

Along the path (from search_margin metres behind the car to its future, in the frame's LiDAR frame, over the fine
raster, which reaches search_margin beyond the grid at both ends), every slice_step metres a lateral slice looks to
the left and to the right, up to max_offset, for the first of:
- boundary paint (from min_offset): line-like paint running within max_angle of the path (blobs, arrows, crossings
  and stop lines are not lane boundaries);
- a kerb (from min_edge_offset): a height step in the height map (edges.py);
- a persistent obstacle such as a parked car (edges.py); nearer than min_edge_offset it blocks the side.
A side whose slice runs into unobserved cells first is unknown, and so is a slice whose own path cell is a persistent
obstacle. Paint boundaries missing over up to max_gap metres of path (the gaps of a dashed line) are bridged first, so
a dash gap never falls back to a kerb behind it; a median over smooth_slices removes single bad slices; slices whose
lane is narrower than min_width or wider than max_width are dropped, and with require_paint_side so are slices with no
paint on either side: an unmarked carriageway is not split into lanes. Stretches of lane shorter than min_lane_length
are dropped (the two ends of a crossing marking are not a lane). Each remaining slice marks the cells between its
boundaries as ego lane (1) and the cells up to outside_margin beyond them as not ego lane (0); every other cell is
unknown. Each side's kind is kept (NONE, PAINT, KERB, OBSTACLE), so a consumer can keep paint-only lanes.

"No lane" targets (lane teacher v3, branch lanes/ego-lane-1; no_line_slices): without them an unmarked street leaves
the whole ego target unknown, so a student never learns that there is no lane. A slice is a no-line slice when, on
both sides, its road span (from the path to the first kerb or obstacle, else max_offset) is covered by LiDAR returns
and seen by the camera (each at least no_lane_min_observed of it), and neither the LiDAR (paint or faint paint) nor
the camera (a drawn camera line) shows any marking in it, and no obstacle stands on the path. Each sensor misses real
paint sometimes (worn lines, pose blur, shadow), so the two must agree; one alone leaves the slice unknown. Runs of
no-line slices shorter than no_lane_min_length stay unknown; the others mark their road span as not ego lane (0).
They never touch a slice that has a lane. The slices array then gets an eighth column, 1 for a no-line slice.
"""
from __future__ import annotations

import warnings

import numpy as np

from ...geometry.bev_grid import BEVGrid
from .config import LaneConfig

NONE, PAINT, KERB, OBSTACLE = 0, 1, 2, 3        # the kind of a lane boundary


def resample_path(path: np.ndarray, step: float, grid: BEVGrid) -> np.ndarray:
    """[S, 3] (x, y, heading) every `step` metres along the path, over its first stretch on `grid`."""
    if len(path) < 2:
        return np.zeros((0, 3))
    seg = np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    t = np.arange(0.0, s[-1], step)
    x, y = np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])
    heading = np.interp(t, s, np.unwrap(path[:, 2]))
    on = (x >= grid.x_min) & (x < grid.x_max) & (y >= grid.y_min) & (y < grid.y_max)
    if not on.any():
        return np.zeros((0, 3))
    first = int(np.argmax(on))
    last = first + int(np.argmin(on[first:])) if not on[first:].all() else len(on)
    return np.column_stack([x, y, heading])[first:last]


def _sample(values: np.ndarray, g: BEVGrid, px: np.ndarray, py: np.ndarray, fill):
    """values at the points (px, py) of grid g; `fill` outside it."""
    inside = g.inside(px, py)
    ix, iy = g.index(np.where(inside, px, g.x_min), np.where(inside, py, g.y_min))
    return np.where(inside, values[ix, iy], fill)


def _first(mask: np.ndarray) -> np.ndarray:
    """Index of the first True per row, the row length where there is none."""
    return np.where(mask.any(1), mask.argmax(1), mask.shape[1])


def find_boundaries(samples: np.ndarray, boundary: np.ndarray, two_theta: np.ndarray, seen: np.ndarray,
                    fine: BEVGrid, cfg: LaneConfig, height: np.ndarray | None = None,
                    obstacle: np.ndarray | None = None, edge_grid: BEVGrid | None = None):
    """(offsets [S, 2] m, kinds [S, 2]) of the nearest boundary to the left and to the right of each sample (see the
    module docstring); NaN and NONE where none is found within max_offset, where unobserved cells come first, or where
    an obstacle blocks the side or the path cell. Without height and obstacle (edge_grid), paint only."""
    aligned_min = np.cos(2 * np.radians(cfg.max_angle))
    offsets = np.arange(0.0, cfg.max_offset + 1e-9, fine.res / 2)
    n = len(offsets)
    out, kinds = np.full((len(samples), 2), np.nan), np.full((len(samples), 2), NONE, np.int8)
    edges = edge_grid is not None
    if edges:
        on_path = _sample(obstacle, edge_grid, samples[:, 0], samples[:, 1], False)
    for side, sign in ((0, 1.0), (1, -1.0)):
        nx, ny = -np.sin(samples[:, 2]) * sign, np.cos(samples[:, 2]) * sign
        px = samples[:, 0, None] + nx[:, None] * offsets[None]
        py = samples[:, 1, None] + ny[:, None] * offsets[None]
        aligned = np.cos(_sample(two_theta, fine, px, py, 0.0) - 2 * samples[:, 2, None]) > aligned_min
        events = {PAINT: _first(_sample(boundary, fine, px, py, False) & aligned & (offsets >= cfg.min_offset))}
        visible = _sample(seen, fine, px, py, False)
        if edges:
            obst = _sample(obstacle, edge_grid, px, py, False)
            back = offsets - cfg.kerb_span                     # the height kerb_span nearer to the path
            h_here = _sample(height, edge_grid, px, py, np.nan)
            h_back = _sample(height, edge_grid, samples[:, 0, None] + nx[:, None] * back[None],
                             samples[:, 1, None] + ny[:, None] * back[None], np.nan)
            with np.errstate(invalid="ignore"):
                kerb = (np.abs(h_here - h_back) > cfg.kerb_step) & (back >= 0) & (offsets >= cfg.min_edge_offset)
            events[OBSTACLE] = _first(obst)                   # on a tie an obstacle wins: a car's lowest returns
            events[KERB] = _first(kerb)                       # also step the height map up where it stands
            visible = visible | obst                            # an obstacle is seen, its ground is not
        blind = _first(~visible)
        first = np.minimum.reduce(list(events.values()))
        for kind, idx in events.items():
            take = (idx == first) & (idx < blind) & (idx < n) & (kinds[:, side] == NONE)
            if kind == OBSTACLE:
                take &= offsets[np.minimum(idx, n - 1)] >= cfg.min_edge_offset       # nearer: blocked, unknown
            out[take, side] = offsets[idx[take]]
            kinds[take, side] = kind
    if edges:
        out[on_path], kinds[on_path] = np.nan, NONE
    return out, kinds


def bridge_gaps(values: np.ndarray, step: float, max_gap: float) -> np.ndarray:
    """Linear interpolation over runs of NaN no longer than max_gap metres with a value at both ends."""
    v = values.copy()
    ok = np.flatnonzero(np.isfinite(v))
    for a, b in zip(ok[:-1], ok[1:]):
        if 1 < b - a and (b - a) * step <= max_gap:
            v[a + 1:b] = np.interp(np.arange(a + 1, b), [a, b], [v[a], v[b]])
    return v


def nan_median_filter(values: np.ndarray, size: int) -> np.ndarray:
    """Running median over `size` samples, ignoring NaN; NaN samples stay NaN."""
    if size <= 1 or not np.isfinite(values).any():
        return values.copy()
    half = size // 2
    padded = np.pad(values, half, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)              # all-NaN windows give NaN
        med = np.nanmedian(windows, axis=1)
    return np.where(np.isfinite(values), med, np.nan)


def drop_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """mask with every run of True shorter than min_len samples set to False."""
    out = mask.copy()
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(np.int8), 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if b - a < min_len:
            out[a:b] = False
    return out


def no_line_slices(samples: np.ndarray, found: np.ndarray, kinds: np.ndarray, lidar_paint: np.ndarray,
                   seen: np.ndarray, camera_band: np.ndarray, camera_visible: np.ndarray, fine: BEVGrid,
                   cfg: LaneConfig, obstacle: np.ndarray | None = None,
                   edge_grid: BEVGrid | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(no_line [S] bool, spans [S, 2] m to the left and right) per slice (module docstring). found, kinds: the
    boundary search's raw result (find_boundaries); lidar_paint: paint or faint paint, camera_band: the drawn camera
    lines, camera_visible: the camera's view of the ground, seen: LiDAR coverage, all on the fine raster."""
    offsets = np.arange(0.0, cfg.max_offset + 1e-9, fine.res / 2)
    no_line = np.ones(len(samples), bool)
    spans = np.full((len(samples), 2), cfg.max_offset)
    for side, sign in ((0, 1.0), (1, -1.0)):
        edge = np.isin(kinds[:, side], (KERB, OBSTACLE)) & np.isfinite(found[:, side])
        spans[edge, side] = found[edge, side]                    # the road ends at the kerb or the parked car
        nx, ny = -np.sin(samples[:, 2]) * sign, np.cos(samples[:, 2]) * sign
        px = samples[:, 0, None] + nx[:, None] * offsets[None]
        py = samples[:, 1, None] + ny[:, None] * offsets[None]
        within = offsets[None] <= spans[:, side, None] + 1e-9
        n = within.sum(1)
        lidar = (_sample(seen, fine, px, py, False) & within).sum(1)
        camera = (_sample(camera_visible, fine, px, py, False) & within).sum(1)
        marked = ((_sample(lidar_paint, fine, px, py, False) | _sample(camera_band, fine, px, py, False))
                  & within).any(1)
        no_line &= (lidar >= cfg.no_lane_min_observed * n) & (camera >= cfg.no_lane_min_observed * n) & ~marked
    if edge_grid is not None and obstacle is not None:
        no_line &= ~_sample(obstacle, edge_grid, samples[:, 0], samples[:, 1], False)   # a car stands on the path
    return no_line, spans


def ego_lane(path: np.ndarray, boundary: np.ndarray, two_theta: np.ndarray, seen: np.ndarray, fine: BEVGrid,
             grid: BEVGrid, cfg: LaneConfig, height: np.ndarray | None = None, obstacle: np.ndarray | None = None,
             edge_grid: BEVGrid | None = None, no_lane: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(ego [nx, ny] float32 on `grid`: 1 ego lane, 0 not, NaN unknown; slices [S, 7]: x, y, heading, left, right,
    left kind, right kind). boundary: line-like paint on the fine raster; two_theta: its orientation
    (paint.line_orientation); height, obstacle on edge_grid: the road edges (edges.EdgeRaster). no_lane (lane teacher
    v3): {"lidar_paint", "camera_band", "camera_visible"} on the fine raster: no-line stretches become not ego lane,
    and slices gets an eighth column (1: a no-line slice)."""
    ego = np.full(grid.shape, np.nan, np.float32)
    samples = resample_path(path, cfg.slice_step, fine)                # the search area reaches beyond the grid
    if not len(samples):
        return ego, np.zeros((0, 7 if no_lane is None else 8))
    found, kinds = find_boundaries(samples, boundary, two_theta, seen, fine, cfg, height, obstacle, edge_grid)
    raw_found, raw_kinds = found.copy(), kinds.copy()
    bounds = np.full_like(found, np.nan)
    for side in (0, 1):
        paint = bridge_gaps(np.where(kinds[:, side] == PAINT, found[:, side], np.nan), cfg.slice_step, cfg.max_gap)
        kinds[np.isfinite(paint), side] = PAINT                        # a dash gap stays paint, never the kerb behind
        bounds[:, side] = nan_median_filter(np.where(np.isfinite(paint), paint, found[:, side]), cfg.smooth_slices)
    width = bounds.sum(1)
    ok = (width >= cfg.min_width) & (width <= cfg.max_width)
    if cfg.require_paint_side:
        ok &= (kinds == PAINT).any(1)
    bounds[~ok] = np.nan
    kinds[~ok] = NONE
    # short rejected stretches (a gap between parked cars, where the slice reaches the kerb behind them) are bridged
    # from the lane on both sides, with the kind of the boundary before the gap
    last = np.maximum.accumulate(np.where(ok, np.arange(len(ok)), 0))
    for side in (0, 1):
        bridged = bridge_gaps(bounds[:, side], cfg.slice_step, cfg.max_gap)
        new = np.isfinite(bridged) & ~ok
        bounds[new, side], kinds[new, side] = bridged[new], kinds[last[new], side]
    ok = drop_short_runs(np.isfinite(bounds).all(1), int(np.ceil(cfg.min_lane_length / cfg.slice_step - 1e-9)))
    bounds[~ok], kinds[~ok] = np.nan, NONE
    slices = np.column_stack([samples, bounds, kinds.astype(np.float64)])
    good = np.isfinite(bounds).all(1)
    none, spans = np.zeros(len(samples), bool), np.zeros((len(samples), 2))
    if no_lane is not None:
        no_line, spans = no_line_slices(samples, raw_found, raw_kinds, no_lane["lidar_paint"], seen,
                                        no_lane["camera_band"], no_lane["camera_visible"], fine, cfg, obstacle,
                                        edge_grid)
        none = drop_short_runs(no_line & ~good, int(np.ceil(cfg.no_lane_min_length / cfg.slice_step - 1e-9)))
        slices = np.column_stack([slices, none.astype(np.float64)])
    if not good.any() and not none.any():
        return ego, slices
    total = np.zeros(grid.shape)
    count = np.zeros(grid.shape)
    lateral = np.arange(-cfg.max_offset - cfg.outside_margin, cfg.max_offset + cfg.outside_margin + 1e-9, grid.res / 2)
    for x, y, h, left, right in slices[good, :5]:
        o = lateral[(lateral >= -right - cfg.outside_margin) & (lateral <= left + cfg.outside_margin)]
        px, py = x - np.sin(h) * o, y + np.cos(h) * o
        inside = grid.inside(px, py)
        ix, iy = grid.index(px[inside], py[inside])
        value = ((o > -right) & (o < left)).astype(np.float64)[inside]
        np.add.at(total, (ix, iy), value)
        np.add.at(count, (ix, iy), 1.0)
    for (x, y, h), (left, right) in zip(samples[none], spans[none]):
        o = lateral[(lateral >= -right) & (lateral <= left)]          # the road span: not ego lane
        px, py = x - np.sin(h) * o, y + np.cos(h) * o
        inside = grid.inside(px, py)
        np.add.at(count, grid.index(px[inside], py[inside]), 1.0)
    hit = count > 0
    ego[hit] = (total[hit] / count[hit]).astype(np.float32)
    return ego, slices
