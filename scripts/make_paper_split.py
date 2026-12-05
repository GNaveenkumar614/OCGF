"""Write the paper split as the runs use it: configs/splits/kitti360_paper_v1_frames.json.

    python scripts/make_paper_split.py                     # reads data/kitti360_meta/data_poses_oxts.zip

It keeps kitti360_paper_v1's drive assignment (decided 2026-10-18) and adds
  - "drives": each drive's data-prep settings (role, frame spacing), read by notebook 01;
  - "exclude": the val/test frames whose GPS position lies within --revisit-m of any point of a train drive's route
    (the split's revisit rule: 0006 passes 0004/0005 on part of its route), from the OXTS of every frame, so the file
    is frozen before any data-prep or run. tests/test_splits.py pins its hash.
Frame ids come from the OXTS file names, so a gap in a drive's OXTS cannot shift them.
Result (2026-12-05): 1,705 of 0006's 9,699 frames are excluded (17.6 %; by frame count, stops included); 0009 and 0010
lie more than 2 km from any train drive and lose none.
"""
import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np

from ocgf.datasets.splits import content_hash, from_ranges, revisit_exclusions

REPO = Path(__file__).resolve().parents[1]
EARTH_RADIUS_M = 6378137.0
FIRST_DRIVE = "2013_05_28_drive_0000_sync"          # prepared first (2026-10-18), keeps every frame
PAIR = re.compile(r"\[\s+(-?\d+),\s+(-?\d+)\s+\]")


def read_gps(z: zipfile.ZipFile, sequence: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """frames, lat, lon (deg) of every OXTS file of the sequence, in frame order."""
    prefix = f"data_poses/{sequence}/oxts/data/"
    names = sorted(n for n in z.namelist() if n.startswith(prefix) and n.endswith(".txt"))
    if not names:
        raise SystemExit(f"no OXTS files for {sequence} in {z.filename}")
    frames = np.array([int(Path(n).stem) for n in names], dtype=np.int64)
    values = np.array([z.read(n).split()[:2] for n in names], dtype=np.float64)
    return frames, values[:, 0], values[:, 1]


def local_xy(lat, lon, lat0, lon0) -> np.ndarray:
    """Equirectangular metres around (lat0, lon0), as scripts/drive_stats.py: accurate enough over one city."""
    return np.column_stack([np.radians(lon - lon0) * EARTH_RADIUS_M * np.cos(np.radians(lat0)),
                            np.radians(lat - lat0) * EARTH_RADIUS_M])


def build(base: dict, gps: dict, revisit_m: float) -> dict:
    """The run split from the drive split `base` and {sequence: (frames, lat, lon)} of its train/val/test drives."""
    used = base["train"] + base["val"] + base["test"]
    lat0 = float(np.mean(np.concatenate([gps[s][1] for s in used])))
    lon0 = float(np.mean(np.concatenate([gps[s][2] for s in used])))
    routes = {s: (gps[s][0], local_xy(gps[s][1], gps[s][2], lat0, lon0)) for s in used}
    held_out = base["val"] + base["test"]
    exclude, report = revisit_exclusions(routes, base["train"], held_out, revisit_m)
    drives = {}
    for part in ("train", "val", "test"):
        for s in base[part]:
            drives[s] = {"role": part, "keep_every_m": None if s == FIRST_DRIVE else 2.5}
    if FIRST_DRIVE in drives:
        drives[FIRST_DRIVE]["note"] = ("prepared on 2026-10-18 as 'dev' (every frame kept, semantic window required, "
                                       "before the window rule by role); its data-prep output is reused")
    return {
        "name": "kitti360_paper_v1_frames",
        "base": base["name"],
        "decided": "2026-12-05",
        "level": "drive",
        "dataset": base.get("dataset", "kitti360"),
        "train": base["train"], "val": base["val"], "test": base["test"], "unused": base.get("unused", []),
        "drives": drives,
        "revisit_m": revisit_m,
        "exclude": exclude,
        "exclude_sha256": content_hash({s: from_ranges(r) for s, r in exclude.items()}),
        "report": report,
        "source": "OXTS lat/lon of every frame (data_poses_oxts.zip); every OXTS point of the train drives counts as "
                  "route; scripts/make_paper_split.py",
        "frame_rules": base.get("frame_rules", {}),
    }


def dumps(split: dict) -> str:
    """JSON with each [start, end] pair on one line (indent=1 alone puts every number on its own line)."""
    return PAIR.sub(lambda m: f"[{m.group(1)}, {m.group(2)}]", json.dumps(split, indent=1)) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, default=REPO / "configs" / "splits" / "kitti360_paper_v1.json")
    p.add_argument("--oxts", type=Path, default=REPO / "data" / "kitti360_meta" / "data_poses_oxts.zip")
    p.add_argument("--revisit-m", type=float, default=50.0)
    p.add_argument("--out", type=Path, default=REPO / "configs" / "splits" / "kitti360_paper_v1_frames.json")
    args = p.parse_args(argv)

    base = json.loads(args.base.read_text())
    with zipfile.ZipFile(args.oxts) as z:
        gps = {s: read_gps(z, s) for s in base["train"] + base["val"] + base["test"]}
    split = build(base, gps, args.revisit_m)
    args.out.write_text(dumps(split))
    for s, r in split["report"].items():
        print(f"{s}: {r['excluded']} of {r['frames']} frames within {args.revisit_m:g} m of a train drive "
              f"({r['share']:.1%}); nearest train route {r['nearest_train_m']} m")
    print(f"wrote {args.out} (exclude sha256 {split['exclude_sha256']})")


if __name__ == "__main__":
    main()
