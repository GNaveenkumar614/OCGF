"""The lane teacher for one drive: per-frame lane targets from accumulated road-surface intensity (OCGF code).

A training-time teacher only, like the road teacher: a frame's targets use scans up to window_ahead metres in the
future and the car's future path, so they are never a model input. Output per frame (npz):
  paint      float16 [400, 320] on the lane grid (0.125 m): soft marking target, NaN where no scan saw the road and
             next to uncertain (faint) paint
  direction  float16 [2, 400, 320]: (cos 2θ, sin 2θ) of the marking direction, NaN where not line-like
  ego_lane   float16 [200, 160] on the BEV grid (0.25 m): 1 ego lane, 0 not, NaN unknown
  slices     float32 [S, 7]: the path slices behind ego_lane (x, y, heading, left and right offsets, left and right
             kinds: 0 none, 1 paint, 2 kerb, 3 obstacle; ego_lane.py), for QA and for keeping paint-only lanes; they run
             search_margin beyond the grid at both ends. Lane teacher v3: [S, 8], the eighth column 1 for a no-line
             slice
  status     ok | no_surface (no road-surface returns near the frame)
  ego_status ok | no_path (future path shorter than trajectory_length) | no_lines (no lane boundaries found) |
             no_marked_lane (lane teacher v3: no lane, and a no-line stretch the LiDAR and the camera agree on, whose
             road is labelled not ego lane)
Lane teacher v3 (no_lane_targets, branch lanes/ego-lane-1) acts only on frames labelled with camera lines; elsewhere
its output is v2's (with camera lines) or v1's. v3a (no_lane_ignore_conflict): the camera lines the fusion rejected
(conflict) no longer block "no lane". Both give per-frame counts of what blocked each path slice (no_lane_blocked in
frames.jsonl; ego_lane.blocked_counts).
Lane teacher v2 (camera.py), only for frames labelled with camera lines; without them the output is v1's:
  camera_status   ok | missing (the camera step has no file for the frame: labelled from the LiDAR alone)
  camera_outcome  int8 [400, 320] on the lane grid: 0 agree, 1 added (camera paint the LiDAR could not decide),
                  2 conflict (camera paint on clear asphalt: ignored), -1 no camera line
KITTI-360 has no lane ground truth, so the teacher gets QA images, not an audit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ...datasets.lane_inputs import LANE_GRID
from ...geometry.bev_grid import BEVGrid
from ...geometry.ground import GroundConfig, plane_z
from ...geometry.transforms import invert_rigid, transform_points
from ..road.trajectory import future_path, path_positions
from .camera import camera_counts, draw_lines, fuse, lift_lines, outcome_on_grid, sample_on
from .config import LaneConfig
from .edges import EdgeRaster
from .ego_lane import PAINT, ego_lane
from .paint import (FineRaster, detect_paint, line_orientation, observed, on_grid, paint_direction, paint_evidence,
                    paint_heatmap, scan_returns)



def path_around(frame: int, frames: np.ndarray, positions: np.ndarray, T_world_lidar_now, back: float,
                ahead: float, extra: float = 0.0) -> np.ndarray:
    """[K, 3] (x, y, heading) of the vehicle's path from `back` metres before `frame` to `ahead` + `extra` metres after
    it (or the drive's end), in the LiDAR frame at `frame`. Empty when the future path is shorter than `ahead` (as
    future_path)."""
    if not len(future_path(frame, frames, positions, T_world_lidar_now, ahead)):
        return np.zeros((0, 3))
    i = int(np.searchsorted(frames, frame))
    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(positions[:, :2], axis=0), axis=1))]
    start = int(np.searchsorted(d, d[i] - back))
    end = int(np.searchsorted(d, d[i] + ahead + extra, side="right"))
    p = positions[start:min(end + 1, len(positions))]
    local = transform_points(invert_rigid(np.asarray(T_world_lidar_now, dtype=np.float64)), p)
    step = np.diff(local[:, :2], axis=0)
    heading = np.arctan2(step[:, 1], step[:, 0])
    return np.column_stack([local[:, 0], local[:, 1], np.r_[heading, heading[-1:]]])


class LaneTeacher:
    """Lane targets for the frames of a drive. seq: a Kitti360Sequence (points, T_world_lidar, posed_frames,
    scan_frames, T_pose_lidar). Frames should be labelled in driving order: each scan's road-surface returns are
    computed once and kept while the frames that use them come by."""

    def __init__(self, seq, cfg: LaneConfig = LaneConfig(), grid: BEVGrid = BEVGrid(), lane_grid: BEVGrid = LANE_GRID,
                 ground: GroundConfig = GroundConfig()):
        self.seq, self.cfg, self.grid, self.lane_grid, self.ground = seq, cfg, grid, lane_grid, ground
        T = {int(f): seq.T_world_lidar(int(f)) for f in seq.posed_frames()}
        self.path_frames, self.path_positions = path_positions(T, seq.T_pose_lidar)
        stored = {int(f) for f in seq.scan_frames()}
        self.frames = np.array(sorted(f for f in T if f in stored), dtype=np.int64)       # scans with a pose
        xy = np.array([T[int(f)][:2, 3] for f in self.frames]).reshape(-1, 2)
        self.odometer = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))][: len(self.frames)]
        self._cache: dict[int, dict] = {}

    def neighbours(self, frame: int) -> list[int]:
        """The scans accumulated for `frame`: from window_back metres of travel before it to window_ahead after it, at
        most one per neighbour_step metres, the frame itself always included."""
        i = int(np.searchsorted(self.frames, frame))
        if i == len(self.frames) or self.frames[i] != frame:
            raise KeyError(f"frame {frame} has no stored scan with a pose")
        odo = self.odometer
        window = np.flatnonzero((odo >= odo[i] - self.cfg.window_back) & (odo <= odo[i] + self.cfg.window_ahead))
        keep, last = [], -np.inf
        for j in window:
            if j == i or odo[j] - last >= self.cfg.neighbour_step:
                keep.append(int(j))
                last = odo[j]
        return self.frames[keep].tolist()

    def _returns(self, frame: int) -> dict:
        """The scan's returns (paint.scan_returns) in world coordinates (float32); cached."""
        if frame not in self._cache:
            r = scan_returns(self.seq.points(frame), self.cfg, self.grid, self.ground)
            T = self.seq.T_world_lidar(frame)
            for key in ("surface", "ground", "high"):
                r[key] = (r[key] @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
            self._cache[frame] = r
        return self._cache[frame]

    def _camera(self, frame: int, lines: dict, edge_raster: EdgeRaster, fine: BEVGrid) -> dict:
        """The frame's camera lines on the fine raster (camera.py): band, score, the lifted polylines, and the camera
        visibility of the current scan (M_C, from the car to the raster's far end) sampled on the fine raster."""
        from ...datasets.bev_inputs import BEVInputConfig, bev_inputs
        cfg = self.cfg
        vis_grid = BEVGrid(0.0, fine.x_max, self.grid.y_min, self.grid.y_max, self.grid.res)
        visible = bev_inputs(self.seq.points(frame), self.seq.camera, vis_grid, BEVInputConfig(ground=self.ground))["M_C"]
        z0 = float(plane_z(self.ground.plane, 0.0, 0.0))
        segments = lift_lines(lines["lines"], lines["scores"], self.seq.camera, edge_raster.height(cfg.camera_ground_sigma),
                              edge_raster.g, visible, vis_grid, fine, cfg, z0)
        band, score = draw_lines(segments, fine, cfg.camera_line_width)
        return {"band": band, "score": score, "segments": segments, "lines": len(lines["lines"]),
                "visible_fine": sample_on(visible, vis_grid, fine)}

    def label_frame(self, frame: int, camera_lines: dict | None = None) -> dict:
        """The frame's lane targets (module docstring). camera_lines: the frame's camera lines (camera.read_lines),
        fused with the LiDAR paint (lane teacher v2); None: the LiDAR alone (v1)."""
        cfg, lane = self.cfg, self.lane_grid
        frame = int(frame)
        nbrs = self.neighbours(frame)
        T_lidar_world = invert_rigid(self.seq.T_world_lidar(frame))
        raster = FineRaster(self.grid, cfg.raster_res, cfg.search_margin)
        edge_raster = EdgeRaster(self.grid, cfg.edge_res, cfg.search_margin)
        local = lambda xyz: xyz.astype(np.float64) @ T_lidar_world[:3, :3].T + T_lidar_world[:3, 3]
        for f in nbrs:
            r = self._returns(f)
            raster.add(local(r["surface"]), r["contrast"])
            edge_raster.add(local(r["ground"]), local(r["high"]))
        self._cache = {f: self._cache[f] for f in nbrs}          # frames are labelled in order: drop what is behind
        fine, counts = raster.fine, raster.counts()
        result = {"paint": np.full(lane.shape, np.nan, np.float32),
                  "direction": np.full((2,) + lane.shape, np.nan, np.float32),
                  "ego_lane": np.full(self.grid.shape, np.nan, np.float32), "slices": np.zeros((0, 7), np.float32),
                  "status": "ok", "ego_status": "no_lines", "neighbours": len(nbrs),
                  "contrast": raster.mean(), "paint_fine": np.zeros(fine.shape, bool),
                  "uncertain_fine": np.zeros(fine.shape, bool)}
        if camera_lines is not None:
            result["camera_status"] = "ok"
        if not counts.any():
            result["status"], result["ego_status"] = "no_surface", "no_lines"
            return result
        seen = observed(counts, fine, cfg.coverage_radius)
        paint, uncertain = detect_paint(*paint_evidence(raster.sums(), counts, cfg), cfg)
        fused_paint, extra, no_lane = paint, {}, None
        if camera_lines is not None:
            cam = self._camera(frame, camera_lines, edge_raster, fine)
            fused = fuse(paint, uncertain, seen, cam["band"], fine, cfg)
            if cfg.no_lane_targets:            # v3: the LiDAR's paint and faint paint; the camera lines the fusion
                no_lane = {"lidar_paint": paint | uncertain,              # kept, and those it rejected (v3a: these
                           "camera_band": cam["band"] & ~fused["conflict"],   # no longer block)
                           "camera_rejected": cam["band"] & fused["conflict"],
                           "camera_visible": cam["visible_fine"].astype(bool)}
            fused_paint = paint | fused["added"]
            uncertain = uncertain & ~fused["added"]                    # faint paint the camera confirms is paint
            extra = dict(added=fused["added"], added_score=cam["score"], conflict=fused["conflict"])
            result.update(camera_outcome=outcome_on_grid(fused, fine, lane), camera_segments=cam["segments"],
                          camera_added_fine=fused["added"], camera_conflict_fine=fused["conflict"],
                          camera_counts={"camera_lines": cam["lines"],
                                         **camera_counts(paint, cam["band"], fused, cam["visible_fine"], fine,
                                                         self.grid, cfg)})
        heat = paint_heatmap(paint, uncertain, on_grid(seen, fine, lane), fine, lane, cfg, **extra)
        two_theta, coherence = line_orientation(fused_paint, fine.res, cfg)
        result.update(paint=heat, direction=paint_direction(two_theta, coherence, heat, fine, lane, cfg),
                      paint_fine=paint, uncertain_fine=uncertain)
        path = path_around(frame, self.path_frames, self.path_positions, self.seq.T_world_lidar(frame),
                           cfg.search_margin, cfg.trajectory_length, cfg.search_margin)
        if not len(path):
            result["ego_status"] = "no_path"
            return result
        boundary = fused_paint & (coherence > cfg.min_coherence)
        blocked = {} if no_lane is not None else None
        result["ego_lane"], result["slices"] = ego_lane(path, boundary, two_theta, seen, fine, self.grid, cfg,
                                                        *edge_raster.edges(cfg), edge_raster.g, no_lane=no_lane,
                                                        blocked=blocked)
        if blocked:
            result["no_lane_blocked"] = blocked
        result["ego_status"] = ego_status(result["ego_lane"], result["slices"], no_lane is not None)
        return result


def ego_status(ego: np.ndarray, slices: np.ndarray, v3: bool) -> str:
    """ok (an ego lane on the grid), no_marked_lane (v3: none, but a no-line stretch labelled not ego lane) or
    no_lines. Without v3 a frame is ok wherever its ego target is known (v1 and v2 unchanged)."""
    if not v3:
        return "ok" if np.isfinite(ego).any() else "no_lines"
    if (np.nan_to_num(ego, nan=0.0) > 0.5).any():
        return "ok"
    if slices.shape[1] > 7 and slices[:, 7].any() and np.isfinite(ego).any():
        return "no_marked_lane"
    return "no_lines"


def save_result(path, result: dict) -> None:
    """The frame's npz (module docstring); the camera keys only for a frame labelled with camera lines."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    camera = {}
    if "camera_status" in result:
        camera["camera_status"] = np.array(result["camera_status"])
    if "camera_outcome" in result:
        camera["camera_outcome"] = result["camera_outcome"].astype(np.int8)
    np.savez_compressed(path, paint=result["paint"].astype(np.float16),
                        direction=result["direction"].astype(np.float16),
                        ego_lane=result["ego_lane"].astype(np.float16), slices=result["slices"].astype(np.float32),
                        status=np.array(result["status"]), ego_status=np.array(result["ego_status"]), **camera)


def load_result(path) -> dict:
    with np.load(path) as f:
        return {k: (str(f[k]) if k in ("status", "ego_status", "camera_status") else f[k]) for k in f.files}


def frame_stats(result: dict) -> dict:
    """Shares for frames.jsonl: lane-grid cells seen, cells that are paint (target > 0.5), ego-lane cells, slices with
    both boundaries, and of those the share with paint on both sides."""
    known = np.isfinite(result["paint"])
    slices = result["slices"]
    lane = np.isfinite(slices[:, 3:5]).all(1) if len(slices) else np.zeros(0, bool)
    both_paint = (slices[lane, 5:7] == PAINT).all(1) if lane.any() else np.zeros(0, bool)
    return {"status": result["status"], "ego_status": result["ego_status"], "neighbours": result["neighbours"],
            "seen": round(float(known.mean()), 4),
            "paint": round(float((np.nan_to_num(result["paint"]) > 0.5).sum() / max(known.sum(), 1)), 4),
            "ego_cells": int((np.nan_to_num(result["ego_lane"]) > 0.5).sum()),
            "slices_with_lane": round(float(lane.mean()), 4) if len(slices) else 0.0,
            "lane_both_paint": round(float(both_paint.mean()), 4) if both_paint.size else 0.0,
            **({"no_line_slices": round(float(slices[:, 7].mean()), 4) if len(slices) else 0.0,
                "not_ego_cells": int((result["ego_lane"] == 0).sum())} if slices.ndim == 2 and slices.shape[1] > 7
               else {}),
            **({"no_lane_blocked": result["no_lane_blocked"]} if "no_lane_blocked" in result else {}),
            **({"camera_status": result["camera_status"]} if "camera_status" in result else {}),
            **result.get("camera_counts", {})}
