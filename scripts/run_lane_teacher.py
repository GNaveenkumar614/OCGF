"""Lane teacher: road-marking and ego-lane targets for the training frames of a prepared KITTI-360 drive, or for a
KITTI raw drive read in place with OXTS poses (branch lanes/v1; see ocgf/teachers/lane/).

    python scripts/run_lane_teacher.py --dataset-map data/kitti360_dev/dev_sample/dataset_map.yaml \
        --out data/lane_labels --all-frames --qa 6
    python scripts/run_lane_teacher.py --input-root /kaggle/input --sequence 2013_05_28_drive_0002_sync \
        --out /kaggle/working/lane_labels --stage-dir /kaggle/temp/stage --qa 12
    python scripts/run_lane_teacher.py --kitti-raw /kaggle/input --sequence 2011_10_03_drive_0042_sync \
        --out /kaggle/working/lane_labels --stage-dir /kaggle/temp/stage --qa 12

Frames: usable frames sampled every 5 m (--all-frames: every stored usable frame; --frames A-B: a range), in driving
order. Each frame accumulates the road-surface returns of the scans within window_back / window_ahead metres of travel
(staged first with --stage-dir). A KITTI raw drive has no frame index: its usable frames have an image, a scan and an
OXTS pose, and the 5 m sampling follows the poses. Writes <out>/<sequence>/<frame>.npz, frames.jsonl, manifest.json
and qa/<frame>.png. Neither dataset has lane ground truth here: the QA images are the check, and nothing is tuned on
any labels.

KITTI raw poses take the drive's heading correction (--track-yaw-deg, else its entry in
configs/data_sources/kitti_raw_pose_corrections.yaml, else 0; see ocgf/datasets/kitti_raw.py). The manifest records it.

Lane teacher v2 (--camera-lines, with --config configs/teachers/lane_v2.yaml): the camera lane lines of
scripts/run_lane_camera.py (found under the given folder by their manifest) are fused with the LiDAR paint
(ocgf/teachers/lane/camera.py). A frame without a camera file is labelled from the LiDAR alone (camera_status
missing). frames.jsonl gets per-frame fine-cell counts (camera lines by outcome; LiDAR paint the camera can see, and
the part of it with no camera line), and the manifest the pooled shares.

Lane teacher v3 (--camera-lines with --config configs/teachers/lane_v3.yaml; branch lanes/ego-lane-1): along stretches
of the path where neither the LiDAR nor the camera sees any line, the road is labelled not ego lane (ego_status
no_marked_lane when the frame has no lane), so the student learns that an unmarked street has no lane 1. The QA
figures draw those stretches of the path in red; frames.jsonl and the manifest count them. With lane_v3a.yaml (v3a,
option A, 2026-12-31) the camera lines the fusion rejected (drawn on asphalt the LiDAR saw clearly without paint) no
longer block a no-lane stretch. Both record, per frame and pooled, what blocked the path slices without a lane (LiDAR
coverage, camera view, LiDAR paint or faint paint, a kept camera line, a rejected camera line, an obstacle on the
path), and how many slices each condition alone blocked. --qa-frames adds QA figures for chosen frames (e.g. a stretch
seen in a demo).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from ocgf.datasets.kitti360 import Kitti360Sequence, stage_drive
from ocgf.datasets.kitti_raw import KittiRawSequence
from ocgf.datasets.locate import describe_prepared, find_kitti_raw, find_outputs, prepared_drive
from ocgf.geometry.bev_grid import BEVGrid
from ocgf.geometry.ground import ground_surface
from ocgf.geometry.projection import project
from ocgf.teachers.lane.camera import read_lines
from ocgf.teachers.lane.config import LaneConfig
from ocgf.teachers.lane.ego_lane import BLOCK_REASONS
from ocgf.teachers.lane.label import LANE_GRID, LaneTeacher, frame_stats, save_result
from ocgf.utils.provenance import write_manifest

REPO = Path(__file__).resolve().parents[1]
POSE_CORRECTIONS = REPO / "configs" / "data_sources" / "kitti_raw_pose_corrections.yaml"
PAINT, EGO, PATH = (1.0, 0.85, 0.0), (0.0, 0.8, 1.0), (1.0, 0.2, 0.8)
CAM_ADDED, CAM_CONFLICT, CAM_LINE = (0.3, 0.6, 1.0), (0.9, 0.1, 0.1), (0.45, 0.75, 1.0)   # lane teacher v2
NO_LANE = (0.85, 0.0, 0.0)                                                                  # lane teacher v3


def track_yaw_for(sequence: str, given=None, path: Path = POSE_CORRECTIONS) -> float:
    """The KITTI raw drive's heading correction: `given` if set, else its entry in the corrections file, else 0."""
    if given is not None:
        return float(given)
    import yaml
    table = (yaml.safe_load(path.read_text()) if path.exists() else None) or {}
    return float((table.get(sequence) or {}).get("track_yaw_deg") or 0.0)
EDGE_COLOURS = {1: EGO, 2: (0.3, 1.0, 0.3), 3: (1.0, 0.25, 0.25)}    # ego_lane.py boundary kinds: paint, kerb, obstacle


def draw_qa(path, fid, image, points, result, camera, grid: BEVGrid, fine: BEVGrid, lines: dict | None = None):
    """Top left: accumulated road-surface contrast (5 cm) with paint (yellow), the path (magenta) and the ego-lane
    boundaries by kind; with camera lines (v2) also the camera paint the LiDAR could not decide (blue, added) and the
    camera paint on clear asphalt (red, ignored). Top right: the lane target and the ego lane. Bottom: both drawn on
    the camera image, with the camera model's lines (light blue)."""
    fig = Figure(figsize=(16, 10))
    ext = (fine.y_max, fine.y_min, fine.x_min, fine.x_max)
    ax = fig.add_axes([0.03, 0.42, 0.3, 0.54])
    ax.imshow(BEVGrid.to_display(np.nan_to_num(result["contrast"], nan=0.0)), extent=ext, cmap="gray", vmin=0.5,
              vmax=2.0, interpolation="nearest")
    rgba = np.zeros(fine.shape + (4,))
    rgba[result["uncertain_fine"]] = (1.0, 0.45, 0.0, 0.8)
    rgba[result["paint_fine"]] = PAINT + (1.0,)
    if "camera_added_fine" in result:
        rgba[result["camera_conflict_fine"]] = CAM_CONFLICT + (0.8,)
        rgba[result["camera_added_fine"]] = CAM_ADDED + (1.0,)
    ax.imshow(BEVGrid.to_display(rgba.transpose(2, 0, 1)).transpose(1, 2, 0), extent=ext, interpolation="nearest")
    s = result["slices"]
    if len(s):
        ax.plot(s[:, 1], s[:, 0], color=PATH, lw=1)
        if s.shape[1] > 7 and s[:, 7].any():                          # v3: no-line stretches (not ego lane)
            ax.plot(np.where(s[:, 7] > 0, s[:, 1], np.nan), s[:, 0], color=NO_LANE, lw=3, alpha=0.8)
        for sign, col in ((1, 3), (-1, 4)):
            off = sign * s[:, col]
            for kind, colour in EDGE_COLOURS.items():
                k = s[:, col + 2] == kind
                ax.plot(s[k, 1] + np.cos(s[k, 2]) * off[k], s[k, 0] - np.sin(s[k, 2]) * off[k], ".", color=colour,
                        ms=1.5)
    ax.axhline(0, color="white", lw=0.5, ls=":")
    camera_note = "; camera: added (blue), conflict (red)" if "camera_added_fine" in result else ""
    if len(s) and s.shape[1] > 7:
        camera_note += ";\nno line seen by LiDAR and camera: path in thick red (labelled not ego lane)"
    ax.set_title("road-surface contrast, paint (yellow), uncertain (orange), path (magenta)" + camera_note
                 + ";\nego-lane boundary at paint (cyan), kerb (green), obstacle (red)", fontsize=9)
    ax.set_xlabel("y (m, left)", fontsize=8)
    ax.set_ylabel("x (m, ahead)", fontsize=8)
    bx = fig.add_axes([0.37, 0.42, 0.3, 0.54])
    lane_ext = (LANE_GRID.y_max, LANE_GRID.y_min, LANE_GRID.x_min, LANE_GRID.x_max)
    bx.set_facecolor((0.2, 0.2, 0.25))
    bx.imshow(BEVGrid.to_display(np.ma.masked_invalid(result["paint"])), extent=lane_ext, cmap="magma", vmin=0, vmax=1,
              interpolation="nearest")
    ego = result["ego_lane"]
    if np.isfinite(ego).any():
        gx, gy = grid.center_grid()
        bx.contour(gy, gx, np.nan_to_num(ego, nan=0.0), levels=[0.5], colors=[EGO], linewidths=1.2)
    bx.set_title(f"lane target (paint, 0.125 m; grey unknown) and ego lane (cyan)\nstatus {result['status']}, "
                 f"ego {result['ego_status']}, {result['neighbours']} scans", fontsize=9)
    bx.set_xlabel("y (m, left)", fontsize=8)
    cx = fig.add_axes([0.01, 0.02, 0.98, 0.36])
    cx.imshow(image)
    for line in (lines or {}).get("lines", []):
        cx.plot(line[:, 0], line[:, 1], color=CAM_LINE, lw=0.8, alpha=0.9)
    for g, values, colour, size in ((LANE_GRID, result["paint"], PAINT, 3), (grid, ego, EGO, 6)):
        z_g, _ = ground_surface(points, g)
        xs, ys = g.center_grid()
        sel = np.nan_to_num(values) > 0.5
        uv, _, ok = project(np.column_stack([xs[sel], ys[sel], z_g[sel]]), camera)
        cx.scatter(uv[ok, 0], uv[ok, 1], s=size, c=[colour], marker="s", alpha=0.35 if g is grid else 0.8,
                   linewidths=0)
    cx.set_xlim(-0.5, camera.width - 0.5)
    cx.set_ylim(camera.height - 0.5, -0.5)
    cx.axis("off")
    cx.set_title(f"{fid}: paint target > 0.5 (yellow) and ego lane (cyan) at the ground surface"
                 + (", camera lines (light blue)" if lines is not None else ""), fontsize=9)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)


def camera_summary(rows: list) -> dict:
    """Lane teacher v2, pooled over the frames: camera statuses, and fine-cell shares on the BEV grid's area: of the
    camera-line cells, those that agree with LiDAR paint, are added (LiDAR undecided) or conflict (clear asphalt:
    ignored); of the LiDAR paint the camera can see, the share with no camera line near it."""
    count = lambda key: sum(r.get(key, 0) for r in rows)
    cam, lid = count("camera_cells"), count("lidar_paint_visible")
    share = lambda n, d: round(n / d, 4) if d else None
    return {"statuses": {s: sum(r.get("camera_status") == s for r in rows) for s in ("ok", "missing")},
            "lines_per_frame": round(count("camera_lines") / max(len(rows), 1), 2),
            "agree": share(count("camera_agree"), cam), "added": share(count("camera_added"), cam),
            "conflict": share(count("camera_conflict"), cam), "lidar_only": share(count("lidar_only"), lid),
            "camera_cells": cam, "lidar_paint_visible": lid}


def blocked_summary(rows: list) -> dict | None:
    """Lane teacher v3/v3a, pooled over the frames: path slices in all and without a lane; of those without a lane,
    the shares labelled no lane, no-line but in too short a run, and blocked; the share each condition blocks
    (blocked_by; a slice may fail several) and the share it alone blocks (blocked_only_by: these would pass without
    it). A rejected camera line is listed whether or not it blocks (v3: it does, v3a: it does not)."""
    tot: dict = {}
    for r in rows:
        for k, v in (r.get("no_lane_blocked") or {}).items():
            tot[k] = tot.get(k, 0) + v
    if not tot:
        return None
    free = tot["slices"] - tot["lane"]
    share = lambda n: round(n / free, 4) if free else None
    return {"slices": tot["slices"], "without_lane": free, "no_lane": share(tot["no_lane"]),
            "short": share(tot["short"]), "blocked": share(tot["blocked"]),
            "blocked_by": {k: share(tot[k]) for k in BLOCK_REASONS},
            "blocked_only_by": {k: share(tot[f"only_{k}"]) for k in BLOCK_REASONS}}


def every_metres(frames, teacher: LaneTeacher, step: float) -> list[int]:
    """Greedy pick along the odometer: the first frame, then each frame at least `step` metres after the last pick."""
    odo = dict(zip(teacher.frames.tolist(), teacher.odometer.tolist()))
    out, last = [], -np.inf
    for f in frames:
        if odo[f] - last >= step - 1e-6:                  # rounding must not push a pick to the next frame
            out.append(f)
            last = odo[f]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset-map", type=Path)
    src.add_argument("--input-root", type=Path)
    src.add_argument("--kitti-raw", type=Path, help="a KITTI raw drive folder, or a folder to search for --sequence")
    p.add_argument("--sequence")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=REPO / "configs" / "teachers" / "lane_v1.yaml")
    p.add_argument("--all-frames", action="store_true")
    p.add_argument("--frames", help="A-B: only frames in this range (e.g. a stretch with lane lines, for QA)")
    p.add_argument("--max-frames", type=int, help="stop after this many frames (trials)")
    p.add_argument("--qa", type=int, default=6)
    p.add_argument("--qa-frames", help="comma-separated frames to draw QA figures for, besides the --qa evenly spaced "
                                       "ones (e.g. 10427,10500); frames not labelled in this run are reported")
    p.add_argument("--stage-dir", type=Path, help="copy the scans the frames accumulate here first")
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--track-yaw-deg", type=float, default=None,
                   help="KITTI raw heading correction (default: the drive's entry in kitti_raw_pose_corrections.yaml)")
    p.add_argument("--camera-lines", type=Path, help="lane teacher v2: where run_lane_camera.py's output is")
    args = p.parse_args(argv)

    import yaml
    cfg = LaneConfig.from_dict(yaml.safe_load(args.config.read_text()) if args.config.exists() else {})
    if args.kitti_raw:
        drive = find_kitti_raw(args.kitti_raw, args.sequence)
        if drive is None:
            raise SystemExit(f"no KITTI raw drive {args.sequence or ''} under {args.kitti_raw}")
        seq = KittiRawSequence(drive, track_yaw_deg=track_yaw_for(drive.name, args.track_yaw_deg))
        teacher = LaneTeacher(seq, cfg)
        have = set(teacher.frames.tolist())
        frames = [int(f) for f in seq.usable_frames() if int(f) in have]
        if not args.all_frames:
            frames = every_metres(frames, teacher, 5.0)
        print(f"KITTI raw drive {drive}: {len(have)} scans with an OXTS pose; heading correction "
              f"{seq.track_yaw_deg:+.2f} deg", flush=True)
    else:
        seq = (Kitti360Sequence(args.dataset_map) if args.dataset_map else
               Kitti360Sequence(sequence=args.sequence, components=prepared_drive(args.input_root, args.sequence)))
        if args.input_root:
            print(describe_prepared(args.input_root, args.sequence), flush=True)
        idx = seq.index
        sel = idx["usable"] & idx.get("kept", True)
        if not args.all_frames:
            sel &= idx["sample_5m"]
        teacher = LaneTeacher(seq, cfg)
        have = set(teacher.frames.tolist())
        frames = [int(f) for f in idx["frame"][sel] if int(f) in have]
    if args.frames:
        lo, hi = (int(v) for v in args.frames.split("-"))
        frames = [f for f in frames if lo <= f <= hi]
    frames = frames[: args.max_frames]
    if args.stage_dir and isinstance(seq, KittiRawSequence):
        seq = seq.staged(sorted({n for f in frames for n in teacher.neighbours(f)}), args.stage_dir, args.threads)
        teacher = LaneTeacher(seq, cfg)
    elif args.stage_dir:
        needed = sorted({n for f in frames for n in teacher.neighbours(f)})
        keep = {k: v for k, v in seq.paths.items() if k not in ("images", "image_shards", "semantics2d")}
        staged = stage_drive(keep, needed, args.stage_dir / seq.sequence, args.threads)
        staged.update({k: v for k, v in seq.paths.items() if k in ("images", "image_shards")})   # QA frames only
        seq = Kitti360Sequence(sequence=seq.sequence, components=staged)
        teacher = LaneTeacher(seq, cfg)
    cam_dir, cam_manifest = None, None
    if args.camera_lines:
        found = find_outputs(args.camera_lines, seq.sequence, "teacher", "lane_camera")
        if not found:
            raise SystemExit(f"--camera-lines: no camera lines for {seq.sequence} under {args.camera_lines}")
        cam_dir = found[0]
        cam_manifest = json.loads((cam_dir / "manifest.json").read_text())
        print(f"camera lines: {cam_dir} ({cam_manifest.get('model')}, {cam_manifest.get('config')}, "
              f"{cam_manifest.get('frames')} frames)", flush=True)
    out = args.out / seq.sequence
    out.mkdir(parents=True, exist_ok=True)
    qa = set(np.array(frames)[np.linspace(0, len(frames) - 1, min(args.qa, len(frames))).astype(int)].tolist()) \
        if frames else set()
    if args.qa_frames:
        wanted = {int(v) for v in args.qa_frames.split(",") if v.strip()}
        missing = sorted(wanted - set(frames))
        qa |= wanted & set(frames)
        if missing:
            print(f"--qa-frames: not labelled in this run (not a sampled frame, or outside --frames): {missing}",
                  flush=True)
    print(f"{seq.sequence}: {len(frames)} frames -> {out}", flush=True)

    rows, t0 = [], time.time()
    for k, frame in enumerate(frames, start=1):
        lines = read_lines(cam_dir / f"{frame:010d}.json") if cam_dir else None
        result = teacher.label_frame(frame, lines)
        if cam_dir and lines is None:
            result["camera_status"] = "missing"
        save_result(out / f"{frame:010d}.npz", result)
        rows.append({"fid": seq.fid(frame), **frame_stats(result)})
        if frame in qa:
            draw_qa(out / "qa" / f"{frame:010d}.png", seq.fid(frame), seq.image(frame), seq.points(frame), result,
                    seq.camera, teacher.grid, BEVGrid(teacher.grid.x_min - cfg.search_margin,
                                                      teacher.grid.x_max + cfg.search_margin, teacher.grid.y_min,
                                                      teacher.grid.y_max, cfg.raster_res), lines)
        if k % 50 == 0 or k == len(frames):
            print(f"  {k}/{len(frames)} frames, {(time.time() - t0) / k:.2f} s per frame", flush=True)

    (out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    count = lambda key, value: sum(r[key] == value for r in rows)
    summary = {"statuses": {s: count("status", s) for s in ("ok", "no_surface")},
               "ego_statuses": {s: count("ego_status", s) for s in ("ok", "no_path", "no_lines", "no_marked_lane")},
               "mean_seen": round(float(np.mean([r["seen"] for r in rows])), 4) if rows else None,
               "mean_paint": round(float(np.mean([r["paint"] for r in rows])), 4) if rows else None,
               "frames_with_paint": sum(r["paint"] > 0 for r in rows)}
    if cam_dir:
        summary["camera"] = camera_summary(rows)
    v3 = cam_dir is not None and cfg.no_lane_targets
    if v3:                                    # the share of path slices labelled not ego lane, over the frames
        summary["no_line_slices"] = round(float(np.mean([r.get("no_line_slices", 0.0) for r in rows])), 4) \
            if rows else None
        summary["no_lane_blocked"] = blocked_summary(rows)
    write_manifest(out / "manifest.json", teacher="lane", dataset=seq.fid(0).split("/")[0], sequence=seq.sequence,
                   teacher_version=("v3a" if cfg.no_lane_ignore_conflict else "v3") if v3 else
                   ("v2" if cam_dir else "v1"),
                   poses="oxts" if isinstance(seq, KittiRawSequence) else "slam", config=cfg.to_dict(),
                   track_yaw_deg=seq.track_yaw_deg if isinstance(seq, KittiRawSequence) else None,
                   camera_lines=None if cam_dir is None else {
                       "source": cam_dir, **{k: cam_manifest.get(k) for k in ("model", "trained_on", "config",
                                                                               "weights", "weights_sha256",
                                                                               "ufld_commit", "code")}},
                   frames=len(rows), lane_grid=[LANE_GRID.res, *LANE_GRID.shape], **summary)
    print("done: " + json.dumps(summary))


if __name__ == "__main__":
    main()
