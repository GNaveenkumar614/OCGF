"""Scene-level splits.

Paper (configs/splits/kitti360_paper_v1.json, decided 2026-10-18): split by drive.
  train 0000, 0002, 0004, 0005 · val 0006 · test 0009, 0010 · unused 0003, 0007.
  Chosen with scripts/drive_stats.py. Test holds the most pedestrians/cyclists and parked cars and lies in its own
  area; val/test frames within 50 m (GPS) of any train frame are dropped, since 0006 passes 0004/0005 on 5-13 % of its
  route.

Starter phase (one drive, kitti360_d0000_dev_v1, debugging only): distance_split below. The drive is cut into
consecutive train | val | test stretches by odometer (default 70/15/15 of the usable distance). Frames within buffer_m/2
of a cut are dropped, so neighbouring splits are at least buffer_m apart along the route. Val/test frames closer than
revisit_m (world x/y) to any train frame are dropped too, which catches route revisits.

Lanes (branch lanes/v1, kitti_raw_0042_lanes_v1): the same distance split, stored as a rule (resolve_rule) because the
KITTI raw drive is not on the dev machine; it resolves on the drive's OXTS frame index at training time.

Paper runs (kitti360_paper_v1_frames, 2026-12-05, scripts/make_paper_split.py): kitti360_paper_v1's drives, each
drive's data-prep settings ("drives": role and frame spacing), and the revisit rule written out as "exclude" ranges:
the val/test frames whose GPS position lies within revisit_m of any point of a train drive's route. Computed from
the OXTS of every frame, so it needs no data-prep output and is frozen before any run; using the whole route of the
train drives (not only their training frames) makes it slightly stricter than the starter rule. part_frames applies
it for training, evaluation and the status check alike.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.spatial import cKDTree


def to_ranges(frames) -> list[list[int]]:
    """Sorted frame ids -> [[start, end], ...] of consecutive runs."""
    frames = np.unique(np.asarray(frames, dtype=np.int64))
    if not len(frames):
        return []
    breaks = np.flatnonzero(np.diff(frames) > 1)
    starts, ends = frames[np.r_[0, breaks + 1]], frames[np.r_[breaks, len(frames) - 1]]
    return [[int(s), int(e)] for s, e in zip(starts, ends)]


def from_ranges(ranges) -> np.ndarray:
    return np.concatenate([np.arange(s, e + 1) for s, e in ranges]).astype(np.int64) if ranges else np.zeros(0, np.int64)


def content_hash(splits: dict) -> str:
    """sha256 of the split contents, independent of key order."""
    canonical = json.dumps({k: to_ranges(v) for k, v in splits.items()}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def distance_split(index: dict, fractions=(0.70, 0.15, 0.15), names=("train", "val", "test"),
                   buffer_m: float = 100.0, revisit_m: float = 50.0) -> tuple[dict, dict]:
    """Returns ({name: frame ids}, report) from a frame index (needs frame, usable, odometer_m, x_world, y_world)."""
    use = index["usable"] & np.isfinite(index["odometer_m"])
    frames, odo = index["frame"][use], index["odometer_m"][use]
    xy = np.column_stack([index["x_world"][use], index["y_world"][use]])
    lo, hi = float(odo.min()), float(odo.max())
    cuts = lo + (hi - lo) * np.cumsum(fractions)[:-1]
    part = np.digitize(odo, cuts)
    near_cut = np.zeros(len(odo), dtype=bool)
    for c in cuts:
        near_cut |= np.abs(odo - c) < buffer_m / 2
    splits = {n: frames[(part == k) & ~near_cut] for k, n in enumerate(names)}

    train = np.isin(frames, splits[names[0]])
    tree = cKDTree(xy[train])
    revisits = {}
    for n in names[1:]:
        rows = np.isin(frames, splits[n])
        dist, _ = tree.query(xy[rows])
        revisits[n] = int((dist < revisit_m).sum())
        splits[n] = frames[rows][dist >= revisit_m]

    report = {
        "usable_frames": int(use.sum()), "usable_distance_m": round(hi - lo, 1),
        "cuts_odometer_m": [round(float(c), 1) for c in cuts], "dropped_near_cuts": int(near_cut.sum()),
        "dropped_as_revisits": revisits, "counts": {n: int(len(f)) for n, f in splits.items()},
        "odometer_m": {n: [round(float(odo[np.isin(frames, f)].min()), 1), round(float(odo[np.isin(frames, f)].max()), 1)]
                       for n, f in splits.items() if len(f)},
    }
    return splits, report


def part_frames(split: dict, sequence: str, part: str, frames) -> np.ndarray:
    """The frames among `frames` that belong to `part` of the split, for one drive.
    Frame-level split of one drive ("sequence" + "splits", also a resolved rule): its ranges for `part`.
    Drive-level split: every frame of a drive listed under `part`, minus the split's "exclude" ranges for that drive
    (kitti360_paper_v1_frames: val/test frames near a train drive's route); no frames for a drive not in `part`."""
    frames = np.asarray(frames, dtype=np.int64)
    if "splits" in split:
        if split.get("sequence") != sequence:
            return frames[:0]
        return frames[np.isin(frames, from_ranges(split["splits"].get(part, [])))]
    if sequence not in split.get(part, []):
        return frames[:0]
    excluded = (split.get("exclude") or {}).get(sequence)
    return frames[~np.isin(frames, from_ranges(excluded))] if excluded else frames


def drive_settings(split: dict, sequence: str) -> dict:
    """{"role", "keep_every_m"} of a drive, from a split that lists its drives' data-prep settings under "drives"
    (kitti360_paper_v1_frames), for the data-prep notebook."""
    drives = split.get("drives") or {}
    if sequence not in drives:
        raise KeyError(f"{sequence} is not a drive of split {split.get('name')} (its drives: {sorted(drives)})")
    s = drives[sequence]
    return {"role": s["role"], "keep_every_m": s.get("keep_every_m")}


def revisit_exclusions(routes: dict, train: list, others: list, revisit_m: float = 50.0) -> tuple[dict, dict]:
    """Frames of the `others` drives within revisit_m of any point of a `train` drive's route.
    routes: {sequence: (frames [N], xy [N, 2])}, xy in metres in one frame shared by every drive (from GPS).
    Returns ({sequence: [[start, end], ...]}, {sequence: {"frames", "excluded", "share", "nearest_train_m"}})."""
    tree = cKDTree(np.concatenate([np.asarray(routes[s][1], dtype=np.float64) for s in train]))
    exclude, report = {}, {}
    for s in others:
        frames, xy = np.asarray(routes[s][0], dtype=np.int64), np.asarray(routes[s][1], dtype=np.float64)
        dist, _ = tree.query(xy)
        near = frames[dist < revisit_m]
        exclude[s] = to_ranges(near)
        report[s] = {"frames": int(len(frames)), "excluded": int(len(near)),
                     "share": round(float(len(near)) / max(len(frames), 1), 4),
                     "nearest_train_m": round(float(dist.min()), 1) if len(dist) else None}
    return exclude, report


def resolve_rule(split: dict, index: dict) -> dict:
    """A split file given as a rule on one drive, resolved on that drive's frame index into a frame-level split
    ({"splits": {part: [[start, end], ...]}}), plus "sha256" (content_hash) and the rule's "report". A split without a
    rule comes back unchanged. Rule {"kind": "distance", "fractions", "names", "buffer_m", "revisit_m"}: distance_split.
    Used where the frame list cannot be frozen in advance (a KITTI raw drive that is not on the dev machine); the same
    drive always resolves to the same frames, and the run's manifest keeps them."""
    rule = split.get("rule")
    if rule is None:
        return split
    if rule.get("kind") != "distance":
        raise ValueError(f"split {split.get('name')}: unknown rule kind {rule.get('kind')!r}")
    parts, report = distance_split(index, tuple(rule["fractions"]), tuple(rule["names"]),
                                   float(rule.get("buffer_m", 100.0)), float(rule.get("revisit_m", 50.0)))
    return {**split, "splits": {k: to_ranges(v) for k, v in parts.items()}, "sha256": content_hash(parts),
            "report": report}
