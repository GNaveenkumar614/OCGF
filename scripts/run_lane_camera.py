"""Camera lane lines for lane teacher v2: UFLD v2 with CurveLanes weights (MIT) on the frames of a KITTI raw drive or
a prepared KITTI-360 drive, offline, written as neutral files that the lane teacher fuses with its LiDAR paint
(run_lane_teacher.py --camera-lines; ocgf/teachers/lane/camera.py).

    python scripts/run_lane_camera.py --kitti-raw /kaggle/input --sequence 2011_10_03_drive_0042_sync \
        --ufld-repo /kaggle/temp/ufldv2 --weights /kaggle/temp/lane_weights/curvelanes_res34.pth \
        --out /kaggle/working/lane_camera
    python scripts/run_lane_camera.py --input-root /kaggle/input --sequence 2013_05_28_drive_0000_sync \
        --ufld-repo /kaggle/temp/ufldv2 --weights /kaggle/temp/lane_weights/curvelanes_res34.pth \
        --out /kaggle/working/lane_camera

Frames: a KITTI raw drive, every usable frame (image, scan and OXTS pose). A KITTI-360 drive (--input-root with
--sequence, or --dataset-map), its usable stored frames sampled every 5 m, the frames run_lane_teacher.py labels by
default (--all-frames: every usable stored frame, as run_lane_teacher.py --all-frames). Branch lanes/ego-lane-1 added
the KITTI-360 source, so the unmarked drive 0000 can join the lane path's training (CLAUDE.md, 2026-12-31).

Per frame <out>/<sequence>/<frame>.json: {"lines": [[[u, v], ...], ...], "scores": [...]}, the lines in the image's
pixels (the model's CurveLanes decoding: row and column anchors joined by a quadratic fit) and each line's existence
score (the mean existence probability of its anchors: uncalibrated, at least 0.5). Frames already written are kept,
so a stopped run resumes. manifest.json (written last) records the model, its config, the checkpoint's sha256 and
the UFLD code commit.

The model was trained on CurveLanes' human lane annotations (another domain): those labels enter the lane path
through these files, and only there. A GPU is expected; on the CPU it runs, slowly.
"""
import argparse
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ocgf.datasets.kitti360 import Kitti360Sequence
from ocgf.datasets.kitti_raw import KittiRawSequence
from ocgf.datasets.locate import find_kitti_raw, prepared_drive
from ocgf.utils.atomic import write_json
from ocgf.utils.provenance import write_manifest

CHUNK = 64                                   # images read ahead in parallel (/kaggle/input is slow per file)
RAW_DEFAULT = "2011_10_03_drive_0042_sync"   # the lane path's KITTI raw drive


def open_drive(args) -> tuple:
    """(sequence, frames, dataset name) for the source given: a KITTI raw drive read in place, or a prepared KITTI-360
    drive with the lane teacher's default frames (5 m samples; --all-frames: every usable stored frame)."""
    if args.kitti_raw:
        drive = find_kitti_raw(args.kitti_raw, args.sequence or RAW_DEFAULT)
        if drive is None:
            raise SystemExit(f"no KITTI raw drive {args.sequence or RAW_DEFAULT} under {args.kitti_raw}")
        seq = KittiRawSequence(drive)
        return seq, [int(f) for f in seq.usable_frames()], "kitti_raw"
    if args.dataset_map:
        seq = Kitti360Sequence(args.dataset_map)
    else:
        if not args.sequence:
            raise SystemExit("--input-root needs --sequence, e.g. 2013_05_28_drive_0000_sync")
        try:
            seq = Kitti360Sequence(sequence=args.sequence, components=prepared_drive(args.input_root, args.sequence))
        except FileNotFoundError as e:
            raise SystemExit(str(e))
    return seq, [int(f) for f in seq.usable_frames(sampled=not args.all_frames)], "kitti360"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def repo_commit(repo: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def lines_record(lines, scores) -> dict:
    return {"lines": [[[round(float(x), 1), round(float(y), 1)] for x, y in line] for line in lines],
            "scores": [round(float(s), 4) for s in scores]}


def frame_summary(out: Path, frames) -> dict:
    """Lines per frame and their scores over the written frames."""
    n, scores = [], []
    for f in frames:
        path = out / f"{f:010d}.json"
        if path.is_file():
            d = json.loads(path.read_text())
            n.append(len(d["lines"]))
            scores += d["scores"]
    return {"frames": len(n), "lines_per_frame": round(float(np.mean(n)), 2) if n else None,
            "frames_without_lines": int(sum(k == 0 for k in n)),
            "score_median": round(float(np.median(scores)), 3) if scores else None,
            "score_p10": round(float(np.percentile(scores, 10)), 3) if scores else None}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--kitti-raw", type=Path, help="a KITTI raw drive folder, or a folder to search for --sequence")
    src.add_argument("--input-root", type=Path, help="KITTI-360: the folder holding the prepared drive (notebook 01's "
                                                     "kitti360-d<drive>-supplement) and the raw inputs")
    src.add_argument("--dataset-map", type=Path, help="KITTI-360: a dataset_map.yaml (e.g. the dev sample)")
    p.add_argument("--sequence", help=f"the drive (KITTI raw default: {RAW_DEFAULT})")
    p.add_argument("--all-frames", action="store_true", help="KITTI-360: every usable stored frame, not the 5 m samples")
    p.add_argument("--ufld-repo", type=Path, required=True, help="a clone of Ultra-Fast-Lane-Detection-v2")
    p.add_argument("--weights", type=Path, required=True, help="the UFLD v2 checkpoint (CurveLanes ResNet-34)")
    p.add_argument("--config", default="curvelanes_res34", help="the repo's config the checkpoint belongs to")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", help="A-B: only frames in this range")
    p.add_argument("--max-frames", type=int, help="stop after this many frames (trials)")
    p.add_argument("--threads", type=int, default=16, help="parallel image readers")
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    import torch
    from ocgf.teachers.lane.ufld import LaneDetector

    seq, frames, dataset = open_drive(args)
    if args.frames:
        lo, hi = (int(v) for v in args.frames.split("-"))
        frames = [f for f in frames if lo <= f <= hi]
    frames = frames[: args.max_frames]
    out = args.out / seq.sequence
    todo = [f for f in frames if not (out / f"{f:010d}.json").is_file()]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    detector = LaneDetector(args.ufld_repo, args.weights, args.config, device)
    print(f"{seq.sequence}: {len(frames)} frames, {len(frames) - len(todo)} already written; UFLD v2 {args.config} "
          f"({detector.dataset}) on {device}", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(args.threads) as pool:
        for start in range(0, len(todo), CHUNK):
            chunk = todo[start:start + CHUNK]
            for f, image in zip(chunk, pool.map(seq.image, chunk)):
                lines, scores = detector.detect(image)
                write_json(out / f"{f:010d}.json", lines_record(lines, scores), indent=None)
            done = start + len(chunk)
            print(f"  {done}/{len(todo)} frames, {(time.time() - t0) / done:.3f} s per frame", flush=True)

    summary = frame_summary(out, frames)
    write_manifest(out / "manifest.json", teacher="lane_camera", dataset=dataset, sequence=seq.sequence,
                   model="UFLD v2 (Ultra-Fast-Lane-Detection-v2, MIT)", trained_on=detector.dataset,
                   config=args.config, weights=args.weights.name, weights_sha256=sha256(args.weights),
                   ufld_commit=repo_commit(args.ufld_repo), image_size=[seq.camera.width, seq.camera.height],
                   human_labels=f"{detector.dataset} lane annotations (the model's training set)", **summary)
    print("done: " + json.dumps(summary))


if __name__ == "__main__":
    main()
