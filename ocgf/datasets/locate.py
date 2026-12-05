"""Find datasets inside a Kaggle input folder (/kaggle/input), wherever Kaggle mounts them.

- KITTI 3D Object: the folders under 'training' (image_2, velodyne, calib, label_2).
- A prepared KITTI-360 drive: the output of data-prep notebook 01 (scans/<seq>, frame_index/<seq>.csv, image shards for
  every drive but 0000) combined with the raw inputs it still needs (calibration, poses, starter images for drive 0000,
  boxes, semantics), rediscovered here because mount paths may differ from the run that prepared it.
- A KITTI raw drive (<date>/<drive>_sync with image_0c/, velodyne_points/), read in place for demos.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .dataset_map import discover_kitti360

KITTI_FOLDERS = ("image_2", "velodyne", "calib", "label_2")
_SKIP = {"image_2", "image_3", "velodyne", "velodyne_reduced", "calib", "label_2", "planes", "gt_database",
         "data_rect", "data_raw", "semantic", "semantic_rgb", "instance", "confidence"}


def find_kitti_object(root) -> dict[str, Path]:
    """{folder: path} for KITTI 3D Object 'training/<folder>' found under root (several datasets may share the work)."""
    found = {}
    for dirpath, dirnames, _ in os.walk(root, followlinks=True):
        here = Path(dirpath)
        if here.name == "training":
            for name in KITTI_FOLDERS:
                if name in dirnames:
                    found.setdefault(name, here / name)
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP)
    return found


def find_all_prepared(root, sequence: str) -> list[Path]:
    """Every data-prep output folder for a sequence under root (each holds frame_index/<seq>.csv and scans/<seq>/)."""
    found = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        here = Path(dirpath)
        if here.name == "frame_index" and f"{sequence}.csv" in filenames and (here.parent / "scans" / sequence).is_dir():
            found.append(here.parent)
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP and d != "scans" and d != "images")
    return found


def prepared_info(prepared: Path, sequence: str) -> dict:
    """What a data-prep output holds: its settings (a trial has max_frames) and how many frames it stores."""
    from . import frame_index as fi
    idx = fi.read_csv(Path(prepared) / "frame_index" / f"{sequence}.csv")
    kept = idx["usable"] & idx.get("kept", True)
    settings = {}
    manifest = Path(prepared) / "manifest.json"
    if manifest.exists():
        try:
            settings = json.loads(manifest.read_text()).get("settings", {})
        except ValueError:
            pass
    return {"path": str(prepared), "max_frames": settings.get("max_frames"), "keep_every_m": settings.get("keep_every_m"),
            "usable_kept": int(kept.sum()), "sampled_5m": int((kept & idx["sample_5m"]).sum())}


def find_prepared(root, sequence: str) -> Path | None:
    """The data-prep output for a sequence. If several are attached (a trial and the full run), the one storing the
    most frames: picking the first found once trained a model on a 200-frame trial."""
    found = find_all_prepared(root, sequence)
    if len(found) <= 1:
        return found[0] if found else None
    return max(found, key=lambda p: prepared_info(p, sequence)["usable_kept"])


def describe_prepared(root, sequence: str) -> str:
    """One line for logs: which prepared output is used, its frame counts, and a warning for trials or duplicates."""
    found = find_all_prepared(root, sequence)
    if not found:
        return f"{sequence}: no prepared output found"
    use = find_prepared(root, sequence)
    info = prepared_info(use, sequence)
    line = (f"{sequence}: prepared output {info['path']} ({info['usable_kept']} usable stored frames, "
            f"{info['sampled_5m']} sampled every 5 m)")
    lines = [line]
    if info["max_frames"]:
        lines.append(f"  WARNING: a TRIAL data-prep run (max_frames = {info['max_frames']}), not the full drive")
    for other in found:
        if other != use:
            o = prepared_info(other, sequence)
            lines.append(f"  also attached, not used: {o['path']} ({o['usable_kept']} frames)")
    return "\n".join(lines)


def prepared_drive(root, sequence: str) -> dict[str, Path]:
    """Dataset-map components of a prepared drive: the prepared folders plus the rediscovered raw inputs."""
    prepared = find_prepared(root, sequence)
    if prepared is None:
        raise FileNotFoundError(f"no prepared output for {sequence} under {root}: attach its kitti360-d<drive>-supplement")
    components = {k: v for k, v in discover_kitti360(root, sequence).items() if k != "semantics2d_zip"}
    components.update(scans=prepared / "scans" / sequence, frame_index=prepared / "frame_index" / f"{sequence}.csv")
    if (prepared / "images" / sequence).is_dir():
        components["image_shards"] = prepared / "images" / sequence
    for name in ("velodyne_timestamps", "image_timestamps"):
        if (prepared / name / f"{sequence}.txt").exists():
            components[name] = prepared / name / f"{sequence}.txt"
    if "images" not in components and "image_shards" not in components:
        raise FileNotFoundError(f"no images for {sequence}: neither starter images nor image shards were found")
    return components


def _pruned_walk(root):
    """os.walk over root that skips the large per-frame folders (images, scans, semantics, shards)."""
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP and d not in ("scans", "images", "qa", "preds")
                             and not d.startswith("shard_"))
        yield Path(dirpath), dirnames, filenames


def find_outputs(root, sequence: str, key: str, value: str) -> list[Path]:
    """Folders named <sequence> under root whose manifest.json has manifest[key] == value, e.g. the road teacher's
    labels (key 'teacher', value 'road') or the evaluation ground truth ('kind', 'eval_gt'). /kaggle/input is slow per
    file, so the walk never enters per-frame folders (a plain rglob over the inputs took minutes)."""
    found = []
    for here, dirnames, filenames in _pruned_walk(root):
        if here.name == sequence and "manifest.json" in filenames:
            try:
                if json.loads((here / "manifest.json").read_text()).get(key) == value:
                    found.append(here)
            except (OSError, ValueError):
                pass
            dirnames[:] = []
    return found


def list_outputs(root, key: str, value: str) -> list[Path]:
    """Every folder under root whose manifest.json has manifest[key] == value, whatever its name (e.g. all the lane
    teacher's outputs, to say which drives are attached when the one asked for is not)."""
    found = []
    for here, dirnames, filenames in _pruned_walk(root):
        if "manifest.json" in filenames:
            try:
                if json.loads((here / "manifest.json").read_text()).get(key) == value:
                    found.append(here)
                    dirnames[:] = []
            except (OSError, ValueError):
                pass
    return found


KITTI_RAW_FOLDERS = ("image_00", "image_01", "image_02", "image_03", "velodyne_points", "oxts")


def find_kitti_raw(root, sequence: str | None = None) -> Path | None:
    """A KITTI raw drive folder (it holds velodyne_points/), e.g. 2011_10_03_drive_0042_sync: root itself when it is
    one, else the first folder named `sequence` under root. The walk never enters a drive's per-frame folders."""
    root = Path(root)
    if (root / "velodyne_points").is_dir() and sequence in (None, root.name):
        return root
    if sequence is None:
        return None
    for here, dirnames, _ in _pruned_walk(root):
        if sequence in dirnames and (here / sequence / "velodyne_points").is_dir():
            return here / sequence
        dirnames[:] = [d for d in dirnames if d not in KITTI_RAW_FOLDERS]
    return None


def find_runs(root, name: str) -> list[Path]:
    """Training-run folders named `name` under root (they hold ckpt/last.pt), e.g. a previous session's output."""
    found = []
    for here, dirnames, _ in _pruned_walk(root):
        if here.name == name and (here / "ckpt" / "last.pt").exists():
            found.append(here)
            dirnames[:] = []
    return found


OBJECT_SOURCES = ("detector", "oracle2d", "oracle3d")


def _object_source(manifest: dict) -> str | None:
    if manifest.get("teacher") == "oracle_gt3d":
        return "oracle3d"
    if manifest.get("teacher") == "mtrans":
        return manifest.get("box_source", "detector")
    return None


def find_object_file(root, sequence: str, source: str = "detector") -> Path | None:
    """The object file of a sequence under root: <sequence>.jsonl beside a <sequence>.manifest.json. source:
    "detector" (MTrans on the 2D detector's boxes: the real pipeline), "oracle2d" (MTrans on ground-truth 2D boxes,
    E3) or "oracle3d" (the ground-truth 3D boxes themselves, E3's oracle). If several match, the most recent wins."""
    if source not in OBJECT_SOURCES:
        raise ValueError(f"object source {source!r} is not one of {OBJECT_SOURCES}")
    found = []
    for here, _, filenames in _pruned_walk(root):
        if f"{sequence}.jsonl" in filenames and f"{sequence}.manifest.json" in filenames:
            try:
                manifest = json.loads((here / f"{sequence}.manifest.json").read_text())
            except (OSError, ValueError):
                continue
            if _object_source(manifest) == source:
                found.append((manifest.get("created_utc", ""), here / f"{sequence}.jsonl"))
    return max(found)[1] if found else None


def detection_frames(path) -> int:
    """How many frames a detector file covers (distinct frame ids)."""
    with open(path) as f:
        return len({line.split(maxsplit=1)[0] for line in f if line.strip()})


def find_all_detections(root, sequence: str) -> list[Path]:
    """Every 2D-detector file for a KITTI-360 sequence under root: kitti360/<sequence>.txt (notebook 02's output)."""
    return [here / f"{sequence}.txt" for here, _, filenames in _pruned_walk(root)
            if here.name == "kitti360" and f"{sequence}.txt" in filenames]


def find_detections(root, sequence: str, log=print) -> Path | None:
    """The 2D detector's file for a KITTI-360 sequence under root. If several are attached (an earlier run's file can
    sit inside another dataset), the one covering the most frames: the detector's frame choice was widened on
    2026-10-24 to include every student frame, so an older file covers fewer. The others are listed."""
    found = find_all_detections(root, sequence)
    if len(found) <= 1:
        return found[0] if found else None
    counts = {p: detection_frames(p) for p in found}
    use = max(found, key=counts.get)
    if log:
        log(f"{sequence}: {len(found)} detector files attached; using {use} ({counts[use]} frames)")
        for p in found:
            if p != use:
                log(f"  not used: {p} ({counts[p]} frames)")
    return use


def find_evaluations(root, part: str) -> dict[tuple[str, str], Path]:
    """{(run folder, perturbation folder): folder} of every student evaluation under root for one split part: notebook
    08's layout <run>/<part>/<perturbation>/ with metrics.json and frames.jsonl ('clean' for no perturbation). The
    first one found wins."""
    found = {}
    for here, _, filenames in _pruned_walk(root):
        if "metrics.json" in filenames and "frames.jsonl" in filenames and here.parent.name == part:
            found.setdefault((here.parent.parent.name, here.name), here)
    return found
