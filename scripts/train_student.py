"""Train the student (E0 baselines, E1/E2 object arms) on road-labelled KITTI-360 frames.

    python scripts/train_student.py --config configs/student/e0_concat.yaml \
        --dataset-map data/kitti360_dev/dev_sample/dataset_map.yaml --road-labels data/road_labels \
        --split configs/splits/kitti360_d0000_dev_v1.json --records data/bev_records --out runs/dev_e0_concat \
        --backbone stub --workers 0 --smoke 4
    python scripts/train_student.py --config configs/student/e1_objects.yaml --input-root /kaggle/input \
        --sequence 2013_05_28_drive_0000_sync --road-labels /kaggle/input --objects /kaggle/input \
        --split configs/splits/kitti360_d0000_dev_v1.json --records /kaggle/temp/bev_records \
        --stage-dir /kaggle/temp/stage --out /kaggle/working/runs/e1_objects_s0 --seed 0
    python scripts/train_student.py --config configs/student/l1_lanes_frozen.yaml --input-root /kaggle/input \
        --sequence 2013_05_28_drive_0000_sync --road-labels /kaggle/input --lane-labels /kaggle/input \
        --init-from /kaggle/input/ocgf-runs-e0-s0/e0_concat_s0 --split configs/splits/kitti360_d0000_dev_v1.json \
        --records /kaggle/temp/bev_records --stage-dir /kaggle/temp/stage --out /kaggle/working/runs/l1_lanes_s0
    python scripts/train_student.py --config configs/student/l1_lanes_frozen.yaml --kitti-raw /kaggle/input \
        --sequence 2011_10_03_drive_0042_sync --lane-labels /kaggle/input \
        --init-from /kaggle/input/ocgf-runs-e0-s0/dev_e0_concat_s0 --split configs/splits/kitti_raw_0042_lanes_v1.json \
        --records /kaggle/temp/bev_records --stage-dir /kaggle/temp/stage --out /kaggle/working/runs/l1_lanes_0042_s0

Frames: the road-labelled frames in the split's train part (and its val part, for a loss against the teachers' labels
that only shows convergence). The split is frame-level for one drive (kitti360_d0000_dev_v1: starter phase, debugging
only) or drive-level (kitti360_paper_v1_frames for the paper runs: its four training drives; val/test frames near a
training route are excluded). BEV records are built for any frame that has none yet; a records folder
holds one configuration only (inputs, targets, object file). With objects (the config's `objects:` switches),
--objects is searched for each drive's MTrans object file. Writes train.log, metrics.jsonl, ckpt/last.pt and
manifest.json (resolved config, seed, git commit, frames, object file) to --out; the same command again resumes.
Lanes (branch lanes/v1, `model.lanes: true`): --lane-labels is searched for each drive's lane teacher output (frames
it did not label get all-ignored lane targets); with `model.lanes_only_training`, --init-from names a trained road run
whose weights start the model, and only the lane path trains. A lane-only run takes its frames from the lane teacher's
labels; road labels are optional there (without them the records carry no road targets: the road model is frozen).
KITTI raw drives (--kitti-raw, read in place, OXTS poses) train the lane path only (lanes_only_training, no objects;
decided 2026-11-28): the free-space model never trains on KITTI raw. A split given as a rule (kitti_raw_0042_lanes_v1)
is resolved on the drive's frame index; the frames and their sha256 go to train.log and manifest.json.
Lane labels come in versions (v1 LiDAR only; with the KITTI raw heading correction; lane teacher v2 with camera lines),
and runs trained on different versions share a folder name. So when --lane-labels holds more than one lane-label output
for a drive, the run stops and names them: pass the folder of the one to use. train.log and the manifest record the
source folder and what its teacher was made with (lane_teacher_summary).

Mixed lane-only runs (branch lanes/ego-lane-1, 2026-12-31): KITTI-360 drives (--input-root + --sequence, or
--dataset-map) and one KITTI raw drive (--kitti-raw + --raw-sequence) train the lane path together, e.g. the unmarked
residential drive 0000 with the highway 0042, so the ego head learns both lanes and "no marked lane":

    python scripts/train_student.py --config configs/student/l1_lanes_frozen.yaml \
        --input-root /kaggle/input --sequence 2013_05_28_drive_0000_sync \
        --kitti-raw /kaggle/input --raw-sequence 2011_10_03_drive_0042_sync --lane-labels /kaggle/input \
        --split configs/splits/kitti360_paper_v1_frames.json configs/splits/kitti_raw_0042_lanes_v1.json \
        --balance-drives --init-from /kaggle/input/ocgf-runs-e0-s0/dev_e0_concat_s0 \
        --records /kaggle/temp/bev_records --stage-dir /kaggle/temp/stage --out /kaggle/working/runs/l1_mix_s0

Each drive takes its frames from the one --split file that names it (more than one: refused). --balance-drives repeats
the frames of the smaller drives so every drive gives as many training samples per epoch as the largest (the frame
order is still shuffled per epoch). --lane-labels may name several folders (each drive's labels from its own notebook-10
output); per drive exactly one lane-label output must be found across them. The manifest then lists the splits, the
split of each drive (splits_by_drive) and the resolved rule splits by name.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from ocgf.datasets.bev_inputs import bev_inputs
from ocgf.datasets.kitti360 import Kitti360Sequence, stage_drive
from ocgf.datasets.kitti_raw import KittiRawSequence
from ocgf.datasets.locate import (describe_prepared, find_kitti_raw, find_object_file, find_outputs, list_outputs,
                                  prepared_drive)
from ocgf.datasets.objects import read_object_file
from ocgf.datasets.splits import part_frames, resolve_rule
from ocgf.geometry.bev_grid import BEVGrid
from ocgf.models.student import LANE_PREFIX, Student
from ocgf.training.data import StudentFrames, previous_frames
from ocgf.training.experiment import load_config, resolve
from ocgf.training.targets import build_targets, read_road_label, save_record
from ocgf.training.train import load_trainable_state, seed_everything, train
from ocgf.utils.atomic import remove_stale_tmp
from ocgf.utils.provenance import write_manifest
from ocgf.utils.staging import parallel_copy


def file_logger(path: Path):
    """Print and append to a timestamped log file (a saved Kaggle run shows its cell output only at the end)."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
    return log


def find_label_dir(root: Path, sequence: str) -> Path:
    """The road teacher's folder for the sequence under root (wherever Kaggle mounted it): its manifest says so."""
    found = find_outputs(root, sequence, "teacher", "road")
    if not found:
        raise FileNotFoundError(f"no road labels for {sequence} under {root}: attach the road teacher's output")
    return found[0]


def find_lane_dir(root, sequence: str) -> Path:
    """The lane teacher's folder for the sequence under root (a folder, or a list of folders searched together): its
    manifest says so."""
    roots = [Path(r) for r in root] if isinstance(root, (list, tuple)) else [Path(root)]
    found = sorted({p for r in roots for p in find_outputs(r, sequence, "teacher", "lane")})
    if not found:
        others = [p.name for r in roots for p in list_outputs(r, "teacher", "lane")]
        raise FileNotFoundError(
            f"no lane labels for {sequence} under {root}"
            + (f" (lane teacher outputs attached: {', '.join(others)})" if others else " (no lane teacher output is "
               "attached)") + ": run notebook 10 on this drive (SOURCE = 'kitti360' for a KITTI-360 drive, "
            "'kitti_raw' for a KITTI raw one) and attach its output; each drive trains on its own labels only")
    if len(found) > 1:
        listed = "; ".join(f"{p} ({lane_teacher_summary(p)['teacher']})" for p in found)
        raise FileNotFoundError(
            f"{len(found)} lane-label outputs for {sequence} under {root}: {listed}. Runs trained on different labels "
            f"share a folder name, so pick one: pass the folder that holds its {sequence}/ as --lane-labels "
            "(notebook 07: LANE_LABELS)")
    return found[0]


def lane_teacher_summary(lane_dir: Path) -> dict:
    """What a lane-label folder was made with, from its manifest: the teacher version (v2 when camera lines were fused,
    else v1), the camera model, the KITTI raw heading correction, the code commit and the creation time."""
    try:
        m = json.loads((Path(lane_dir) / "manifest.json").read_text())
    except (OSError, ValueError):
        m = {}
    cam = m.get("camera_lines") or {}
    no_lane = bool(cam) and bool((m.get("config") or {}).get("no_lane_targets"))
    option_a = no_lane and bool((m.get("config") or {}).get("no_lane_ignore_conflict"))
    teacher = ("v3a, camera lines fused, no-lane targets, rejected camera lines don't block" if option_a else
               "v3, camera lines fused, no-lane targets" if no_lane else
               "v2, camera lines fused" if cam else "v1, LiDAR only")
    return {"source": str(lane_dir), "teacher": teacher,
            "camera_model": " ".join(str(cam[k]) for k in ("model", "trained_on", "config") if cam.get(k)) or None,
            "camera_weights_sha256": cam.get("weights_sha256"), "track_yaw_deg": m.get("track_yaw_deg"),
            "code": (m.get("code") or {}).get("commit"), "created_utc": m.get("created_utc"), "frames": m.get("frames")}


def lane_frames(lane_dir: Path) -> np.ndarray:
    """Frames the lane teacher labelled (one <frame>.npz each), sorted."""
    return np.array(sorted(int(f.stem) for f in lane_dir.glob("*.npz")), np.int64)


def names_drive(split: dict, sequence: str) -> bool:
    """Whether a split assigns the drive's frames: a frame-level split (or rule) of that drive, or a drive-level split
    listing it in a part."""
    if "splits" in split or "rule" in split:
        return split.get("sequence") == sequence
    return any(sequence in (split.get(p) or []) for p in ("train", "val", "test"))


def balance(sets: list) -> tuple[list, int]:
    """Every dataset brought to the largest one's length by repeating its own frames in order (np.resize), so each
    drive gives as many samples per epoch; the training sampler still shuffles them every epoch."""
    n = max(len(s) for s in sets)
    return [s if len(s) == n else torch.utils.data.Subset(s, np.resize(np.arange(len(s)), n).tolist())
            for s in sets], n


def object_source(path: Path) -> dict:
    """Provenance of an object file: its MTrans checkpoint and detections (from the manifest beside it)."""
    m = json.loads(path.with_name(path.stem + ".manifest.json").read_text())
    return {"file": str(path), **{k: m.get(k) for k in ("checkpoint_sha256", "epoch", "detections_sha256", "min_score")}}


def ensure_records(seq, frames, label_dir: Path | None, rec_dir: Path, res, objects, obj_src, log,
                   stage_dir: Path | None = None, threads: int = 32) -> None:
    """Build the BEV record of every frame that has none; refuse records built with another configuration. With
    stage_dir, the road labels are copied there first with parallel readers (read one by one from /kaggle/input they
    took about 1 s each). label_dir None (a lane-only run without road labels): no road targets (all NaN), so no
    occupancy negatives either; the records' config says so, and such records never mix with road-labelled ones."""
    rec_dir.mkdir(parents=True, exist_ok=True)
    remove_stale_tmp(rec_dir)                             # records are written atomically; a killed run leaves .tmp
    uses_boxes = res.inputs.box_occluders or res.targets.box_targets
    want = {"bev_inputs": res.inputs.to_dict(), "targets": res.targets.to_dict(),
            "objects": obj_src if uses_boxes else None}
    if label_dir is None:
        want["road_labels"] = None
    cfg_file = rec_dir / "config.json"
    if cfg_file.exists():
        if json.loads(cfg_file.read_text()) != json.loads(json.dumps(want)):
            raise ValueError(f"{rec_dir} holds records built with another configuration: use another --records folder")
    else:
        cfg_file.write_text(json.dumps(want, indent=1))
    todo = [f for f in frames if not (rec_dir / f"{f:010d}.npz").exists()]
    if not todo:
        return
    if stage_dir is not None and label_dir is not None:
        log(f"{seq.sequence}: staging {len(todo)} road labels to {stage_dir}")
        parallel_copy([(label_dir / f"{f:010d}.npz", stage_dir / f"{f:010d}.npz") for f in todo], threads, log, every=500)
        label_dir = stage_dir
    grid, t0 = BEVGrid(), time.time()
    log(f"{seq.sequence}: building {len(todo)} BEV records in {rec_dir}"
        + (" (no road labels: no road targets)" if label_dir is None else ""))
    for k, f in enumerate(todo, start=1):
        points = seq.points(f)
        objs = objects.get(f) if objects is not None else None
        if label_dir is None:
            label = np.full((seq.camera.height, seq.camera.width), np.nan, np.float32)
            scores = np.full(len(points), np.nan, np.float32)
        else:
            label, scores, _ = read_road_label(label_dir / f"{f:010d}.npz")
        inp = bev_inputs(points, seq.camera, grid, res.inputs, objs)
        save_record(rec_dir / f"{f:010d}.npz", inp, build_targets(inp, label, scores, points, seq.camera, grid,
                                                                    res.targets, res.inputs.ground_band, objs))
        if k % 200 == 0 or k == len(todo):
            log(f"  {k}/{len(todo)} records, {(time.time() - t0) / k:.2f} s each")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, required=True)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--dataset-map", type=Path)
    src.add_argument("--input-root", type=Path)
    p.add_argument("--kitti-raw", type=Path, help="lane-only training: a KITTI raw drive folder, or a folder to search "
                                                  "for the drive (alone or with KITTI-360 drives: a mixed run)")
    p.add_argument("--sequence", nargs="+", help="with --input-root: the KITTI-360 drives; with --kitti-raw alone: one "
                                                 "KITTI raw drive")
    p.add_argument("--raw-sequence", help="with --kitti-raw: the KITTI raw drive (needed in a mixed run)")
    p.add_argument("--road-labels", type=Path, help="the road teacher's output (optional for lane-only training)")
    p.add_argument("--objects", type=Path, help="where to find <sequence>.jsonl MTrans object files")
    p.add_argument("--split", type=Path, nargs="+", required=True,
                   help="split file(s); each drive takes its frames from the one that names it")
    p.add_argument("--balance-drives", action="store_true",
                   help="repeat the smaller drives' training frames so every drive gives as many samples per epoch")
    p.add_argument("--records", type=Path, required=True, help="BEV records folder, shared between runs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stage-dir", type=Path, help="copy the frames' scans and images here first")
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--seed", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--time-budget-hours", type=float, help="stop cleanly before this many hours (resume later)")
    p.add_argument("--checkpoint-minutes", type=float, help="also checkpoint inside epochs this often (0: epoch ends)")
    p.add_argument("--records-only", action="store_true", help="build the BEV records of the frames, then stop "
                   "(the paper pipeline builds each records folder once, before the runs that share it)")
    p.add_argument("--backbone", help="override the model backbone (e.g. stub)")
    p.add_argument("--max-frames", type=int, help="use at most this many train frames per drive (trials)")
    p.add_argument("--device")
    p.add_argument("--smoke", type=int, default=0, help="N steps of one epoch and a checkpoint reload check")
    p.add_argument("--lane-labels", type=Path, nargs="+",
                   help="lanes: where to find the lane teacher's output per drive (one or more folders)")
    p.add_argument("--init-from", type=Path, help="a trained run (ckpt/last.pt) whose weights start the model")
    args = p.parse_args(argv)

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    for key, val in (("epochs", args.epochs), ("batch_size", args.batch_size), ("num_workers", args.workers),
                     ("time_budget_hours", args.time_budget_hours), ("checkpoint_minutes", args.checkpoint_minutes)):
        if val is not None:
            cfg["train"][key] = val
    if args.backbone:
        cfg["model"]["backbone"] = args.backbone
    res = resolve(cfg)
    seed = int(cfg.get("seed", 0))
    log = file_logger(args.out / "train.log")
    log(f"config {args.config} (seed {seed}): {json.dumps({k: cfg.get(k) for k in ('model', 'objects', 'loss', 'train')})}")
    if res.uses_objects and args.objects is None:
        sys.exit(f"the config uses objects {res.switches}: pass --objects (where the MTrans object files are)")
    if res.model.lanes and args.lane_labels is None:
        sys.exit("the config has the lane path: pass --lane-labels (the lane teacher's output, notebook 10)")
    lanes_only = res.model.lanes_only_training
    if args.kitti_raw and not lanes_only:
        sys.exit("KITTI raw drives train the lane path only (a lanes_only_training config such as l1_lanes_frozen): "
                 "the free-space model never trains on KITTI raw")
    if args.road_labels is None and not lanes_only:
        sys.exit("pass --road-labels (the road teacher's output); only lane-only training goes without")
    if args.kitti_raw and (res.uses_objects or res.model.objects):
        sys.exit("KITTI raw drives have no MTrans objects: take a config without objects")
    kitti360 = args.dataset_map is not None or args.input_root is not None
    if not kitti360 and args.kitti_raw is None:
        sys.exit("give the drives: --input-root (or --dataset-map) for KITTI-360 drives, --kitti-raw for a KITTI raw "
                 "drive, or both (a mixed lane-only run)")
    mixed = kitti360 and args.kitti_raw is not None
    if args.input_root is not None and not args.sequence:
        sys.exit("--input-root needs --sequence: the KITTI-360 drives")
    raw_drive = None
    if args.kitti_raw is not None and mixed:
        if not args.raw_sequence:
            sys.exit("a mixed run names its KITTI raw drive with --raw-sequence, e.g. 2011_10_03_drive_0042_sync "
                     "(--sequence lists the KITTI-360 drives)")
        raw_drive = args.raw_sequence
    elif args.kitti_raw is not None:
        names = [args.raw_sequence] if args.raw_sequence else (args.sequence or [])
        if len(names) != 1:
            sys.exit("--kitti-raw takes one drive: --sequence <drive>, e.g. 2011_10_03_drive_0042_sync")
        raw_drive = names[0]
    own_ckpt = (args.out / "ckpt" / "last.pt").exists()
    if res.model.lanes_only_training and args.init_from is None and not own_ckpt:
        sys.exit("lanes_only_training starts from a trained road model: pass --init-from <run folder>")
    if args.init_from and not (args.init_from / "ckpt" / "last.pt").exists():
        sys.exit(f"--init-from {args.init_from}: no ckpt/last.pt there")
    seed_everything(seed)               # the initial weights follow the seed too
    model = None if args.records_only else Student(res.model)   # first: a failed backbone download stops in seconds
    if args.init_from and not own_ckpt and not args.records_only:
        init = torch.load(args.init_from / "ckpt" / "last.pt", map_location="cpu", weights_only=False)
        load_trainable_state(model, init["model"], allow_missing=(LANE_PREFIX,))
        log(f"weights from {args.init_from} (epoch {init['epoch']} of {init['epochs']}); the lane path starts fresh")

    seqs = []
    if args.dataset_map:
        seqs.append(Kitti360Sequence(args.dataset_map))
    elif args.input_root:
        seqs += [Kitti360Sequence(sequence=s, components=prepared_drive(args.input_root, s)) for s in args.sequence]
        for s in args.sequence:
            log(describe_prepared(args.input_root, s))
    if args.kitti_raw is not None:
        drive = find_kitti_raw(args.kitti_raw, raw_drive)
        if drive is None:
            sys.exit(f"no KITTI raw drive {raw_drive} under {args.kitti_raw} (a drive folder holds velodyne_points/)")
        seqs.append(KittiRawSequence(drive))
        log(f"KITTI raw drive {drive}: camera image_02, OXTS poses; lane path only")
    splits = []
    for path in args.split:
        sp = json.loads(path.read_text())
        if "rule" in sp:
            on = [s for s in seqs if s.sequence == sp.get("sequence")]
            if not on:
                sys.exit(f"split {sp.get('name')} is a rule on drive {sp.get('sequence')}, which is not trained here")
            sp = resolve_rule(sp, on[0].index)
            log(f"split {sp['name']} resolved on {on[0].sequence}: {sp['report']['counts']} frames, "
                f"odometer {sp['report']['odometer_m']} m; sha256 {sp['sha256']}; ranges {sp['splits']}")
        splits.append(sp)
    split_of = {}
    for s in seqs:                                            # each drive: the one split that names it
        hits = [sp for sp in splits if names_drive(sp, s.sequence)]
        if len(hits) > 1:
            sys.exit(f"drive {s.sequence} is named by more than one split ({[sp.get('name') for sp in hits]}): "
                     "give each drive one split")
        if not hits and len(splits) > 1:
            log(f"WARNING: no split names {s.sequence}: it gets no frames")
        split_of[s.sequence] = hits[0] if hits else splits[0]
    lane_dirs = {s.sequence: find_lane_dir(args.lane_labels, s.sequence) for s in seqs} if res.model.lanes else {}
    train_sets, val_sets, frames_info, object_files, lane_files = [], [], {}, {}, {}
    for seq in seqs:
        label_dir = find_label_dir(args.road_labels, seq.sequence) if args.road_labels else None
        if lanes_only:                                    # the lane teacher's frames (and the road teacher's, if given)
            labelled = lane_frames(lane_dirs[seq.sequence])
            if label_dir is not None:
                labelled = labelled[np.isin(labelled, [int(f.stem) for f in label_dir.glob("*.npz")])]
        else:
            labelled = np.array(sorted(int(f.stem) for f in label_dir.glob("*.npz")), np.int64)
        parts = {}
        for part in ("train", "val"):
            parts[part] = part_frames(split_of[seq.sequence], seq.sequence, part, labelled)
        parts["train"] = parts["train"][: args.max_frames]
        frames_info[seq.sequence] = {k: len(v) for k, v in parts.items()}
        needed = np.concatenate([parts["train"], parts["val"]]).astype(int).tolist()
        if not needed:
            continue
        objects, obj_src = None, None
        if res.uses_objects:
            path = find_object_file(args.objects, seq.sequence, res.object_source)
            if path is None:
                sys.exit(f"no {res.object_source} object file for {seq.sequence} under {args.objects} (notebook 04's output)")
            objects, obj_src = read_object_file(path, res.objects.min_score), object_source(path)
            object_files[seq.sequence] = obj_src
            with_objects = float(np.mean([f in objects for f in needed]))
            origin = (f"MTrans epoch {obj_src['epoch']}" if res.object_source != "oracle3d"
                      else "ORACLE: ground-truth 3D boxes")
            if res.object_source == "oracle2d":
                origin += ", on ORACLE ground-truth 2D boxes"
            log(f"{seq.sequence}: {res.object_source} objects from {path} ({origin}); "
                f"{with_objects:.0%} of the frames have detections")
            if with_objects < 0.5:
                log("  WARNING: under half the frames have detections: was the detector run on these frames?")
        if args.stage_dir and isinstance(seq, KittiRawSequence):
            seq = seq.staged(needed, args.stage_dir, args.threads, log)
        elif args.stage_dir:
            keep = {k: v for k, v in seq.paths.items() if k != "semantics2d"}
            staged = stage_drive(keep, needed, args.stage_dir / seq.sequence, args.threads, log)
            seq = Kitti360Sequence(sequence=seq.sequence, components=staged)
        rec_dir = args.records / seq.sequence
        ensure_records(seq, needed, label_dir, rec_dir, res, objects, obj_src, log,
                       args.stage_dir / "road_labels" / seq.sequence if args.stage_dir else None, args.threads)
        if args.records_only:
            continue
        lane_dir = None
        if res.model.lanes:
            lane_dir = lane_dirs[seq.sequence]                # found before staging and records: fails fast
            have = [f for f in needed if (lane_dir / f"{f:010d}.npz").exists()]
            summary = lane_teacher_summary(lane_dir)
            log(f"{seq.sequence}: lane labels from {lane_dir} for {len(have)} of {len(needed)} frames "
                f"(the others get all-ignored lane targets)")
            log(f"{seq.sequence}: lane teacher {summary['teacher']}"
                + (f" ({summary['camera_model']})" if summary["camera_model"] else "")
                + f", heading correction {summary['track_yaw_deg']}, code {summary['code']}, made {summary['created_utc']}")
            if args.stage_dir:
                dst = args.stage_dir / "lane_labels" / seq.sequence
                parallel_copy([(lane_dir / f"{f:010d}.npz", dst / f"{f:010d}.npz") for f in have], args.threads, log,
                              every=500)
                lane_dir = dst
            lane_files[seq.sequence] = {**summary, "read_from": str(lane_dir)}   # the source, and the staged copy read
        plane = res.inputs.ground.plane
        model_objects = objects if res.model.objects else None
        for part, sets in (("train", train_sets), ("val", val_sets)):
            if len(parts[part]):
                # lane-only: the temporal term acts on the frozen road head, so its frame pairs are left out
                prev = previous_frames(seq, parts[part], parts[part]) if res.loss.temporal and not lanes_only else None
                if prev is not None:
                    log(f"{seq.sequence} {part}: {len(prev)} of {len(parts[part])} frames paired with an earlier frame "
                        f"(temporal consistency)")
                sets.append(StudentFrames(seq, parts[part], rec_dir, plane=plane, objects=model_objects,
                                          obj_cfg=res.objects, prev=prev, lanes=res.model.lanes, lane_dir=lane_dir))
    log(f"frames per drive: {frames_info}")
    if args.records_only:
        log(f"records built in {args.records}; no training (--records-only)")
        return
    if not train_sets:
        sys.exit("no training frames: check --split, --road-labels (or the lane labels) and --sequence")
    if args.balance_drives and len(train_sets) > 1:
        train_sets, n = balance(train_sets)
        log(f"balanced drives: each gives {n} training samples per epoch (smaller drives' frames repeated); training "
            f"frames per drive: { {s: i['train'] for s, i in frames_info.items() if i.get('train')} }")
        for info in frames_info.values():
            if info.get("train"):
                info["train_balanced"] = n
    train_set = torch.utils.data.ConcatDataset(train_sets)
    val_set = torch.utils.data.ConcatDataset(val_sets) if val_sets else None

    names = [sp.get("name") for sp in splits]
    run = {"config": cfg, "seed": seed, "frames": frames_info, "split": names[0] if len(splits) == 1 else names,
           "road_labels": str(args.road_labels) if args.road_labels else None, "records": str(args.records),
           "object_files": object_files, "lane_labels": lane_files or None,
           "init_from": str(args.init_from) if args.init_from else None,
           "dataset": "kitti_raw+kitti360" if mixed else ("kitti_raw" if args.kitti_raw else "kitti360")}
    resolved = {sp["name"]: {k: sp[k] for k in ("sha256", "splits", "report")} for sp in splits if "rule" in sp}
    if len(splits) == 1 and resolved:
        run["split_resolved"] = resolved[names[0]]
    elif len(splits) > 1:
        run["splits_by_drive"] = {s: sp.get("name") for s, sp in split_of.items()}
        if resolved:
            run["split_resolved"] = resolved                      # by split name
    if args.balance_drives:
        run["balance_drives"] = True
    write_manifest(args.out / "manifest.json", kind="student_run", **run)
    result = train(model, train_set, val_set, res.train, res.loss, args.out, args.device, seed, args.smoke, run, log)
    write_manifest(args.out / "manifest.json", kind="student_run", result=result, **run)
    log(f"result: {result}")


if __name__ == "__main__":
    main()
