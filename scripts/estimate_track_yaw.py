"""Heading correction of a KITTI raw drive's GPS/IMU -> Velodyne pose chain, estimated from the LiDAR alone.

    python scripts/estimate_track_yaw.py --kitti-raw /kaggle/input --sequence 2011_10_03_drive_0042_sync \
        --frames 24 --stage-dir /kaggle/temp/yaw_inputs --out /kaggle/working/track_yaw

Why (2026-12-11, branch lanes/v2-camera-teacher): notebook 11's offset diagnosis found the lane teacher's accumulated
paint turned right of where this scan alone (and every camera model) puts the lines, more with distance and the same in
almost every frame, while the camera models agreed with this scan. A constant heading error in the chain that places
the accumulated scans (the yaw of calib_imu_to_velo, or an OXTS heading bias) does exactly that. It also smears every
line sideways, since each scan puts it somewhere else, which lowers its contrast and hides paint from the teacher.

For every heading correction d of the grid (KittiRawSequence track_yaw_deg), each sample frame's window is accumulated
as the lane teacher does it (same config, same neighbours, same road-surface returns and contrast), and scored:
  sharpness  sum of the squared positive paint residual per observed fine-raster cell (the teacher's own evidence),
             relative to d = 0: the same contrast packed into sharp lines scores higher than smeared. THE ESTIMATE
  agreement  closeness of this scan's own bright road returns (5-25 m, no accumulation) to the accumulated paint lines
             (lane_model_check.closeness: 1 on a line, 0 at 0.375 m or more); a cross-check with a short lever arm
Both are LiDAR only: no camera, no model, no labels. (The count of paint cells is no criterion: a wider smear of strong
paint can put more cells above the threshold.) The sample frames are spread over the drive and need a full window
behind and ahead. Output in --out: summary.json (curves, the estimate, each score's best value, the spread of each
frame's own best), curves.png, and frames/<frame>.png (the accumulated contrast at 0 and at the estimate).
The estimate goes into configs/data_sources/kitti_raw_pose_corrections.yaml, or run_lane_teacher.py --track-yaw-deg.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from ocgf.datasets.kitti_raw import KittiRawSequence
from ocgf.datasets.lane_inputs import LANE_GRID
from ocgf.datasets.locate import find_kitti_raw
from ocgf.geometry.bev_grid import BEVGrid
from ocgf.geometry.ground import GroundConfig
from ocgf.geometry.transforms import invert_rigid
from ocgf.teachers.lane.config import LaneConfig
from ocgf.teachers.lane.label import LaneTeacher
from ocgf.teachers.lane.paint import FineRaster, detect_paint, paint_evidence, scan_returns

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import lane_model_check as lmc  # noqa: E402  (row_centres, nearest_line, closeness, pick_frames)

GRID_DEG = np.round(np.arange(-1.0, 1.0 + 1e-9, 0.1), 2) + 0.0
SCAN_RATIO = lmc.SCAN_PAINT_RATIO             # a road return this much brighter than its ring's median: paint
SCAN_RANGE_M = lmc.SCAN_RANGE_M               # where one scan shows paint
INK = "#2f5d8a"


def best_index(values: np.ndarray, grid: np.ndarray) -> int:
    """The highest value, ties to the grid value nearest 0."""
    return int(np.lexsort((np.abs(grid), -np.asarray(values, float)))[0])


def scan_reference(surface: np.ndarray, contrast: np.ndarray, ratio: float = SCAN_RATIO,
                   x_range=SCAN_RANGE_M) -> np.ndarray:
    """Lane-grid cells holding a bright road-surface return of one scan, in its own LiDAR frame."""
    keep = ((contrast >= ratio) & (surface[:, 0] >= x_range[0]) & (surface[:, 0] < x_range[1])
            & LANE_GRID.inside(surface[:, 0], surface[:, 1]))
    out = np.zeros(LANE_GRID.shape, bool)
    out[LANE_GRID.index(surface[keep, 0], surface[keep, 1])] = True
    return out


def accumulate(seq, frame: int, neighbours, returns: dict, cfg: LaneConfig, grid: BEVGrid = BEVGrid()) -> FineRaster:
    """The lane teacher's fine raster for `frame` (label.LaneTeacher.label_frame) from the neighbours' road-surface
    returns, kept in their own LiDAR frames, placed with seq's current poses (its current track_yaw_deg)."""
    T_now = invert_rigid(seq.T_world_lidar(frame))
    raster = FineRaster(grid, cfg.raster_res, cfg.search_margin)
    for n in neighbours:
        T = T_now @ seq.T_world_lidar(n)
        r = returns[n]
        raster.add(r["surface"].astype(np.float64) @ T[:3, :3].T + T[:3, 3], r["contrast"])
    return raster


def to_lane_grid(fine_mask: np.ndarray, fine: BEVGrid) -> np.ndarray:
    """Lane-grid cells holding any marked fine-raster cell (sampling only the lane cells' centres would miss thin,
    sharp lines and favour smeared ones)."""
    xs, ys = fine.centers()
    px, py = np.nonzero(fine_mask)
    x, y = xs[px], ys[py]
    ok = LANE_GRID.inside(x, y)
    out = np.zeros(LANE_GRID.shape, bool)
    out[LANE_GRID.index(x[ok], y[ok])] = True
    return out


def score(raster: FineRaster, reference: np.ndarray, cfg: LaneConfig) -> tuple[float, tuple[float, int]]:
    """(sharpness, (closeness sum, reference cells)) of one accumulation (module docstring)."""
    resid, z = paint_evidence(raster.sums(), raster.counts(), cfg)
    seen = np.isfinite(resid)
    sharp = float(np.sum(np.maximum(np.nan_to_num(resid), 0.0) ** 2) / max(int(seen.sum()), 1))
    paint, _ = detect_paint(resid, z, cfg)
    lines = lmc.row_centres(to_lane_grid(paint, raster.fine))
    agree = lmc.closeness(lmc.nearest_line(lines), lmc.row_centres(reference), *SCAN_RANGE_M)
    return sharp, agree


def sample_frames(teacher: LaneTeacher, usable, n: int, cfg: LaneConfig) -> list[int]:
    """n frames spread over the drive, each with a full window behind and ahead."""
    odo = dict(zip(teacher.frames.tolist(), teacher.odometer.tolist()))
    end = float(teacher.odometer[-1]) if len(teacher.odometer) else 0.0
    ok = [int(f) for f in usable if int(f) in odo
          and odo[int(f)] - cfg.window_back >= 0 and odo[int(f)] + cfg.window_ahead <= end]
    return lmc.pick_frames(ok, n) if ok else []


def _spread(values: list) -> dict:
    if not values:
        return {"frames": 0, "median": None, "p25": None, "p75": None}
    q = lambda p: round(float(np.percentile(values, p)), 3)
    return {"frames": len(values), "median": q(50), "p25": q(25), "p75": q(75)}


def summarise(sequence: str, frames: list, grid: np.ndarray, sharp: np.ndarray, agree: np.ndarray) -> dict:
    """sharp: [frames, grid]; agree: [frames, grid, 2] (closeness sum, reference cells)."""
    zero = int(np.argmin(np.abs(grid)))
    rel_sharp = (sharp / np.maximum(sharp[:, zero:zero + 1], 1e-12)).mean(0)
    closeness = agree[:, :, 0].sum(0) / np.maximum(agree[:, :, 1].sum(0), 1.0)
    best = {"sharpness": float(grid[best_index(rel_sharp, grid)]),
            "agreement": float(grid[best_index(closeness, grid)])}
    own = [float(grid[best_index(row, grid)]) for row in sharp if row.max() > 0]
    r = lambda a: [round(float(v), 4) for v in a]
    return {"sequence": sequence, "frames": frames, "grid_deg": r(grid), "estimate_deg": best["sharpness"],
            "best_deg": best, "sharpness_rel": r(rel_sharp), "agreement": r(closeness),
            "per_frame_best_deg": _spread(own),
            "note": "LiDAR only (no camera, no labels): the estimate is the heading correction with the sharpest "
                    "accumulated road paint; the agreement with this scan's own paint is a cross-check"}


def draw_curves(path: Path, s: dict) -> None:
    """Two small panels on one x axis (the scores have different units: no shared y axis)."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 3.2))
    axes = fig.subplots(1, 2, sharex=True)
    for ax, key, title in zip(axes, ("sharpness_rel", "agreement"),
                              ("sharpness of the accumulated paint (relative to 0)",
                               "this scan's paint on the accumulated lines (closeness)")):
        ax.plot(s["grid_deg"], s[key], "-o", color=INK, lw=2, ms=4)
        ax.axvline(s["estimate_deg"], color="#888888", ls="--", lw=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("heading correction (deg, + = left)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
    fig.suptitle(f"{s['sequence']}: estimate {s['estimate_deg']:+.1f} deg (dashed), {len(s['frames'])} frames",
                 fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)


def draw_frame(path: Path, title: str, rasters: dict) -> None:
    """The accumulated mean contrast (0-50 m ahead) at each given heading correction, side by side."""
    from matplotlib.figure import Figure
    fig = Figure(figsize=(4.2 * len(rasters), 5.6))
    for k, (deg, raster) in enumerate(rasters.items(), start=1):
        ax = fig.add_subplot(1, len(rasters), k)
        fine = raster.fine
        xs, _ = fine.centers()
        keep = (xs >= 0) & (xs < 50)
        ax.imshow(BEVGrid.to_display(raster.mean()[keep]), extent=[fine.y_max, fine.y_min, 0, 50], aspect="auto",
                  cmap="gray", vmin=0.8, vmax=1.8, interpolation="nearest")
        ax.set_title(f"heading correction {deg:+.1f} deg", fontsize=9)
        ax.set_xlabel("y (m)", fontsize=8)
        ax.set_ylabel("x (m)", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(title + ": accumulated road contrast (bright = paint)", fontsize=10)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kitti-raw", type=Path, required=True, help="the raw drive folder, or a folder to search")
    p.add_argument("--sequence", default="2011_10_03_drive_0042_sync")
    p.add_argument("--frames", type=int, default=24, help="sample frames spread over the drive")
    p.add_argument("--config", type=Path, default=REPO / "configs" / "teachers" / "lane_v1.yaml")
    p.add_argument("--max-deg", type=float, default=1.0, help="corrections tried: -max ... +max")
    p.add_argument("--step-deg", type=float, default=0.1)
    p.add_argument("--stage-dir", type=Path, help="copy the scans the sample frames accumulate here first")
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--figures", type=int, default=3, help="frames drawn at 0 and at the estimate")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    import yaml
    cfg = LaneConfig.from_dict(yaml.safe_load(args.config.read_text()) if args.config.exists() else {})
    grid = np.round(np.arange(-args.max_deg, args.max_deg + 1e-9, args.step_deg), 3) + 0.0
    drive = find_kitti_raw(args.kitti_raw, args.sequence)
    if drive is None:
        raise SystemExit(f"no KITTI raw drive {args.sequence} under {args.kitti_raw}")
    seq = KittiRawSequence(drive)
    teacher = LaneTeacher(seq, cfg)
    frames = sample_frames(teacher, seq.usable_frames(), args.frames, cfg)
    if not frames:
        raise SystemExit("no frame has a full window behind and ahead")
    windows = {f: teacher.neighbours(f) for f in frames}
    needed = sorted({n for w in windows.values() for n in w})
    print(f"{seq.sequence}: {len(frames)} sample frames, {len(needed)} scans, {len(grid)} heading corrections "
          f"({grid[0]:+.1f} ... {grid[-1]:+.1f} deg)", flush=True)
    if args.stage_dir:
        seq = seq.staged(needed, args.stage_dir, args.threads, images=False)

    t0, returns = time.time(), {}
    for k, n in enumerate(needed, start=1):
        r = scan_returns(seq.points(n), cfg, teacher.grid, GroundConfig())
        returns[n] = {"surface": r["surface"].astype(np.float32), "contrast": r["contrast"]}
        if k % 200 == 0 or k == len(needed):
            print(f"  road returns: {k}/{len(needed)} scans, {(time.time() - t0) / k:.2f} s per scan", flush=True)
    refs = {f: scan_reference(returns[f]["surface"], returns[f]["contrast"]) for f in frames}

    sharp = np.zeros((len(frames), len(grid)))
    agree = np.zeros((len(frames), len(grid), 2))
    t0 = time.time()
    for j, d in enumerate(grid):
        seq.track_yaw_deg = float(d)
        for i, f in enumerate(frames):
            sharp[i, j], agree[i, j] = score(accumulate(seq, f, windows[f], returns, cfg), refs[f], cfg)
        print(f"  {d:+.2f} deg: {j + 1}/{len(grid)}, {(time.time() - t0) / (j + 1):.1f} s per correction", flush=True)

    summary = summarise(seq.sequence, frames, grid, sharp, agree)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    draw_curves(args.out / "curves.png", summary)
    for f in lmc.pick_frames(frames, args.figures):
        rasters = {}
        for d in sorted({0.0, summary["estimate_deg"]}):
            seq.track_yaw_deg = d
            rasters[d] = accumulate(seq, f, windows[f], returns, cfg)
        draw_frame(args.out / "frames" / f"{f:010d}.png", seq.fid(f), rasters)
    seq.track_yaw_deg = 0.0
    print(json.dumps({k: summary[k] for k in ("estimate_deg", "best_deg", "per_frame_best_deg")}))
    print(f"estimate: track_yaw_deg = {summary['estimate_deg']:+.2f} for {seq.sequence}")


if __name__ == "__main__":
    main()
