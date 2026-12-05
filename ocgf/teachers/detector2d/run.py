"""Run the detector over frame sources and write the detection files.

Per source, under the output folder:  <dataset>/<sequence>.txt      our classes   'fid cls score l t r b'
                                      <dataset>/<sequence>_raw.txt  COCO classes  (same format, for audits/other mappings)
Sources:
  - KITTI 3D Object: all 7,481 'training' images (the train/val split is applied by whoever reads the file);
  - KITTI-360 paper drives: usable frames every 2.5 m of travel. The new drives store exactly those; drive 0000 keeps
    every frame, so it is thinned here to match.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ...datasets.frame_index import sample_every
from ...datasets.ids import frame_id
from .mapping import OUR_CLASSES, format_lines, to_our_classes
from ...utils.atomic import write_text
from ...utils.progress import clear_progress, items_key, load_progress, save_progress


def kitti_object_items(image_dir) -> list[tuple[str, Path]]:
    """(fid, png path) for every KITTI 3D Object training image."""
    return [(frame_id("kitti", "training", int(p.stem)), p) for p in sorted(Path(image_dir).glob("*.png"))]


def kitti360_frames(seq, every_m: float = 2.5) -> np.ndarray:
    """Usable frames of a prepared drive: one every every_m metres among the stored ones, plus every frame sampled
    every 5 m (the student's frames). Both picks are greedy along the odometer, so on a drive that stores every frame
    (drive 0000) a 5 m pick is not always a 2.5 m pick; the union never leaves a student frame without detections."""
    index = seq.index
    stored = index["usable"] & index.get("kept", np.ones(len(index["frame"]), dtype=bool))
    student = index.get("sample_5m", np.zeros(len(index["frame"]), dtype=bool))
    pick = sample_every(index["odometer_m"], stored, every_m) | (stored & student)
    return index["frame"][pick]


def prefetched_batches(items, load, batch_size: int, workers: int = 4):
    """Yield (items, loaded) batches, loading the next batch in background threads while the current one runs."""
    batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]
    with ThreadPoolExecutor(workers) as pool:
        future = pool.map(load, batches[0]) if batches else None
        for k, batch in enumerate(batches):
            loaded = list(future)
            future = pool.map(load, batches[k + 1]) if k + 1 < len(batches) else None
            yield batch, loaded


def _keep_lines(path: Path, fids: set) -> None:
    """Rewrite a detection file keeping only the lines of the given frames (drops a batch cut short by a stop)."""
    if path.exists():
        lines = [l for l in path.read_text().splitlines(keepends=True) if l.split(" ", 1)[0] in fids]
        write_text(path, "".join(lines))


def run_source(detector, items, load, out_dir, dataset: str, sequence: str, batch_size: int = 8,
               log=print, resume: bool = False, checkpoint_every: int = 20) -> dict:
    """Detect on items [(fid, ref)] with load(ref) -> HxWx3 uint8; write both files; return per-class counts.

    resume: continue from <dataset>/<sequence>.progress.npz, which lists the frames finished (saved every
    checkpoint_every batches, after their lines are flushed); lines of frames after the last checkpoint are dropped
    and those frames run again. The progress file is removed when the source is complete."""
    out_dir = Path(out_dir) / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    ours_path, raw_path = out_dir / f"{sequence}.txt", out_dir / f"{sequence}_raw.txt"
    progress, key = out_dir / f"{sequence}.progress.npz", items_key([fid for fid, _ in items], sequence)
    finished = []
    if resume and (saved := load_progress(progress, key)) is not None:
        finished = list(saved[0]["done"])
        _keep_lines(ours_path, set(finished))
        _keep_lines(raw_path, set(finished))
        log(f"  {dataset}/{sequence}: resumed, {len(finished)} of {len(items)} images done")
    done_set = set(finished)
    todo = [it for it in items if it[0] not in done_set]
    mode = "a" if finished else "w"
    t0, done = time.time(), len(finished)
    with open(ours_path, mode) as ours, open(raw_path, mode) as raw:
        for k, (batch, images) in enumerate(prefetched_batches(todo, lambda it: load(it[1]), batch_size), start=1):
            for (fid, _), dets in zip(batch, detector(images)):
                raw.writelines(line + "\n" for line in format_lines(fid, dets))
                ours.writelines(line + "\n" for line in format_lines(fid, to_our_classes(dets)))
                finished.append(fid)
            done += len(batch)
            if k % checkpoint_every == 0:
                for f in (ours, raw):
                    f.flush()
                    os.fsync(f.fileno())
                save_progress(progress, key, {"done": finished})
            if done % (50 * batch_size) < batch_size or done == len(items):
                rate = (done - len(items) + len(todo)) / max(time.time() - t0, 1e-6)
                log(f"  {dataset}/{sequence}: {done}/{len(items)} images, {rate:.1f} img/s, "
                    f"{(len(items) - done) / max(rate, 1e-6) / 60:.1f} min left")
    clear_progress(progress)
    counts = {c: 0 for c in OUR_CLASSES}
    for line in ours_path.read_text().splitlines():
        if line.strip():
            counts[line.split()[1]] += 1
    return {"images": len(items), "detections": counts, "seconds": round(time.time() - t0, 1)}


def load_png(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))
