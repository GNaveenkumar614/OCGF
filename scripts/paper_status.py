"""What the paper split's drives have under an input root, and what to run next (any notebook, or locally).

    python scripts/paper_status.py --input-root /kaggle/input
    python scripts/paper_status.py --input-root /kaggle/input --json /kaggle/working/paper_status.json

Per drive of configs/splits/kitti360_paper_v1_frames.json:
  data-prep   notebook 01 (kitti360-d<drive>-supplement): stored usable frames, frames sampled every 5 m; a trial
              (max_frames) or a frame spacing other than the split's is flagged
  road labels train drives, notebook 05: labelled frames against the 5 m samples
  eval GT     val/test drives, notebook 06: frames in the drive's part (revisit exclusions applied), and whether it
              has the layers added on 2026-12-04 (moving, object_shadow)
  detections, objects   notebooks 02 and 04, for the object models only (the E0 and E4 arms take no objects)
"H3 ready" = what the E0a/E0c/E4 runs and their evaluation need: data-prep, plus road labels (train) or eval GT
(val/test).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ocgf.datasets.locate import (find_all_prepared, find_detections, find_object_file, find_outputs, find_prepared,
                                  prepared_info)
from ocgf.datasets.splits import drive_settings, part_frames

REPO = Path(__file__).resolve().parents[1]
NEW_LAYERS = ("moving", "object_shadow")


def _manifest(folder: Path) -> dict:
    try:
        return json.loads((folder / "manifest.json").read_text())
    except (OSError, ValueError):
        return {}


def drive_status(root: Path, split: dict, seq: str) -> dict:
    s = drive_settings(split, seq)
    role = s["role"]
    out = {"drive": seq, "role": role}
    prepared = find_prepared(root, seq)
    if prepared is None:
        out.update(prep=None, next="notebook 01 (data-prep)")
        return out
    info = prepared_info(prepared, seq)
    flags = []
    if info["max_frames"]:
        flags.append(f"TRIAL (max_frames {info['max_frames']})")
    if s["keep_every_m"] is not None and info["keep_every_m"] not in (None, s["keep_every_m"]):
        flags.append(f"keep_every_m {info['keep_every_m']} (split: {s['keep_every_m']})")
    if len(find_all_prepared(root, seq)) > 1:
        flags.append("several data-prep outputs attached (the largest is used)")
    out["prep"] = {"stored": info["usable_kept"], "sampled_5m": info["sampled_5m"], "flags": flags}
    todo = ["notebook 01 again (full run)"] if info["max_frames"] else []

    if role == "train":
        labels = find_outputs(root, seq, "teacher", "road")
        n = len(list(labels[0].glob("*.npz"))) if labels else 0
        out["road_labels"] = {"frames": n, "of": info["sampled_5m"]} if labels else None
        if not labels or n < 0.95 * info["sampled_5m"]:
            todo.append("notebook 05 (road labels)")
    else:
        gt = find_outputs(root, seq, "kind", "eval_gt")
        if gt:
            frames = np.array(sorted(int(f.stem) for f in gt[0].glob("*.npz")), np.int64)
            layers = _manifest(gt[0]).get("layers") or []
            out["eval_gt"] = {"frames": int(len(frames)), "in_part": int(len(part_frames(split, seq, role, frames))),
                              "new_layers": all(k in layers for k in NEW_LAYERS)}
            if not out["eval_gt"]["new_layers"]:
                todo.append("notebook 06 again (GT without the 2026-12-04 layers)")
        else:
            out["eval_gt"] = None
            todo.append("notebook 06 (evaluation GT)")
    out["h3_ready"] = not todo
    det = find_detections(root, seq, log=None)
    obj = find_object_file(root, seq, "detector")
    out["detections"], out["objects"] = det is not None, obj is not None
    if det is None:
        todo.append("notebook 02 (detector; object models only)")
    elif obj is None:
        todo.append("notebook 04 (MTrans; object models only)")
    out["next"] = "; ".join(todo) or "done"
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-root", type=Path, required=True)
    p.add_argument("--split", type=Path, default=REPO / "configs" / "splits" / "kitti360_paper_v1_frames.json")
    p.add_argument("--json", type=Path)
    args = p.parse_args(argv)

    split = json.loads(args.split.read_text())
    rows = [drive_status(args.input_root, split, seq) for seq in split["drives"]]
    print(f"{'drive':28} {'role':5} {'data-prep (5 m)':>16} {'road labels':>12} {'eval GT (part)':>15} {'objects':>8} "
          f"{'H3':>3}  next")
    for r in rows:
        prep = f"{r['prep']['sampled_5m']}" if r.get("prep") else "-"
        labels = f"{r['road_labels']['frames']}" if r.get("road_labels") else ("-" if r["role"] == "train" else "")
        gt = (f"{r['eval_gt']['in_part']}" + ("" if r['eval_gt']['new_layers'] else " old") if r.get("eval_gt")
              else ("-" if r["role"] != "train" else ""))
        objects = "yes" if r.get("objects") else ("det" if r.get("detections") else "-")
        print(f"{r['drive']:28} {r['role']:5} {prep:>16} {labels:>12} {gt:>15} {objects:>8} "
              f"{'yes' if r.get('h3_ready') else 'no':>3}  {r['next']}")
        for flag in (r.get("prep") or {}).get("flags", []):
            print(f"    {flag}")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    return rows


if __name__ == "__main__":
    main()
