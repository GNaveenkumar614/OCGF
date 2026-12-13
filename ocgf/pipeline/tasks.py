"""Small jobs of the paper pipeline itself, run like any other job:  python -m ocgf.pipeline.tasks <task> ...

  download  --url U --dest D            one file, resumable (D.part), size checked
  packages  --dir P --into I --split S  unpack the official small packages placed in P (each zip once; the 2D
                                        semantics zip stays zipped: data-prep reads it), then check that every drive
                                        of the split finds its calibration, poses, 3D boxes and (val/test) 3D semantics
  weights   --mtrans F [--sha256 H] --record R [--dinov2 M ...] [--detector]
                                        check the MTrans teacher (and its hash), fetch the DINOv2 and Faster R-CNN
                                        weights into the torch cache, so a missing weight fails here and not hours later
  ufld      --url U --commit C --repo D --weights F [--sha256 H] --config N --record R [--no-load]
                                        lanes (lane teacher v2): clone the UFLD v2 code at the pinned commit (once),
                                        check the CurveLanes checkpoint (and its hash) and load the model once, so a
                                        missing file or package fails here and not in the camera step
  delete    --paths A B ...             delete files (a drive's zips once its data-prep is done)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from ..utils.atomic import write_json

KEEP_ZIPPED = ("data_2d_semantics.zip",)


def sha256_file(path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    from ..datasets.remote_zip import download as fetch
    step = {"next": 0.0}

    def progress(done, total):
        if done >= step["next"] or done == total:
            print(f"  {dest.name}: {done / 1e9:.2f} / {total / 1e9:.2f} GB", flush=True)
            step["next"] = done + total / 20
    fetch(url, dest, progress=progress)
    print(f"downloaded {dest}")


def unpack_packages(folder: Path, into: Path) -> list[str]:
    """Unpack every zip in folder into `into`, once (a marker per zip); returns the names unpacked now."""
    done = []
    for z in sorted(Path(folder).glob("*.zip")):
        marker = Path(into) / f".unpacked_{z.name}.json"
        if z.name in KEEP_ZIPPED or marker.exists():
            continue
        with zipfile.ZipFile(z) as zf:
            print(f"unpacking {z.name} ({len(zf.namelist())} entries) into {into}", flush=True)
            zf.extractall(into)
        write_json(marker, {"zip": z.name, "size": z.stat().st_size})
        done.append(z.name)
    return done


def check_inputs(into: Path, split: dict) -> list[str]:
    """Missing components per drive (empty: everything found)."""
    from ..datasets.dataset_map import discover_kitti360
    problems = []
    for seq, d in split["drives"].items():
        need = ["calibration", "poses", "boxes3d"] + (["semantics3d"] if d["role"] != "train" else [])
        found = discover_kitti360(into, seq)
        missing = [c for c in need if c not in found]
        if missing:
            problems.append(f"{seq} ({d['role']}): {', '.join(missing)} not found")
        else:
            print(f"{seq} ({d['role']}): " + ", ".join(f"{c} {found[c]}" for c in need), flush=True)
        if "semantics2d" not in found and "semantics2d_zip" not in found:
            print(f"  note: no 2D semantics for {seq} (only the road teacher's audit uses them)", flush=True)
    return problems


def warm_weights(mtrans: Path, sha256: str | None, record: Path, dinov2: list[str], detector: bool) -> None:
    out = {}
    if not Path(mtrans).exists():
        sys.exit(f"MTrans teacher not found: {mtrans}. Copy the 50-epoch checkpoint of Kaggle's 03-mtrans-teacher "
                 f"(ckpt/last.pt) there; it is the teacher of record and is never retrained.")
    digest = sha256_file(mtrans)
    if sha256 and digest != sha256:
        sys.exit(f"{mtrans}: sha256 {digest} differs from the pinned {sha256}: not the teacher of record")
    out["mtrans"] = {"path": str(mtrans), "sha256": digest, "pinned": bool(sha256)}
    print(f"MTrans teacher {mtrans}: sha256 {digest}" + (" (matches the pin)" if sha256 else " (not pinned yet)"))
    import torch
    for name in dinov2:
        torch.hub.load("facebookresearch/dinov2:main", name, verbose=False)
        out[name] = "cached"
        print(f"{name}: in the torch hub cache", flush=True)
    if detector:
        import torchvision
        torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
        out["fasterrcnn_resnet50_fpn_v2"] = "cached"
        print("Faster R-CNN v2 (COCO): in the torch cache", flush=True)
    write_json(record, out)


def prepare_ufld(url: str, commit: str, repo: Path, weights: Path, sha256: str | None, config: str, record: Path,
                 load: bool = True) -> None:
    import subprocess
    repo, weights = Path(repo), Path(weights)
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True)
    if not (repo / ".git").exists():
        repo.parent.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(["git", "clone", "-q", url, str(repo)], capture_output=True, text=True)
        if done.returncode:
            sys.exit(f"could not clone the UFLD v2 code from {url}: {done.stderr.strip()}")
    if git("checkout", "-q", commit).returncode:
        git("fetch", "-q", "origin")
        if git("checkout", "-q", commit).returncode:
            sys.exit(f"{repo}: commit {commit} not found (lanes.ufld_commit)")
    head = git("rev-parse", "HEAD").stdout.strip()
    if not weights.exists():
        sys.exit(f"UFLD checkpoint not found: {weights}. Download {config}.pth from the UFLD v2 README's Google Drive "
                 f"link and place it there (lanes.ufld_weights)")
    digest = sha256_file(weights)
    if sha256 and digest != sha256:
        sys.exit(f"{weights}: sha256 {digest} differs from the pinned {sha256} (lanes.ufld_weights_sha256)")
    print(f"UFLD v2 code {repo} at {head}; checkpoint {weights}: sha256 {digest}"
          + (" (matches the pin)" if sha256 else " (not pinned yet)"), flush=True)
    if load:
        try:
            from ..teachers.lane.ufld import LaneDetector
            LaneDetector(repo, weights, config, "cpu")
        except ModuleNotFoundError as err:
            sys.exit(f"the UFLD v2 code needs {err.name}: pip install -e \".[lanes]\"")
        print(f"UFLD v2 {config}: the model loads", flush=True)
    write_json(record, {"repo": str(repo), "commit": head, "weights": str(weights), "sha256": digest,
                        "pinned": bool(sha256), "config": config, "loaded": load})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="task", required=True)
    d = sub.add_parser("download")
    d.add_argument("--url", required=True)
    d.add_argument("--dest", type=Path, required=True)
    k = sub.add_parser("packages")
    k.add_argument("--dir", type=Path, required=True)
    k.add_argument("--into", type=Path, required=True)
    k.add_argument("--split", type=Path, required=True)
    w = sub.add_parser("weights")
    w.add_argument("--mtrans", type=Path, required=True)
    w.add_argument("--sha256")
    w.add_argument("--record", type=Path, required=True)
    w.add_argument("--dinov2", nargs="*", default=[])
    w.add_argument("--detector", action="store_true")
    u = sub.add_parser("ufld")
    u.add_argument("--url", required=True)
    u.add_argument("--commit", required=True)
    u.add_argument("--repo", type=Path, required=True)
    u.add_argument("--weights", type=Path, required=True)
    u.add_argument("--sha256")
    u.add_argument("--config", default="curvelanes_res34")
    u.add_argument("--record", type=Path, required=True)
    u.add_argument("--no-load", action="store_true", help="skip loading the model (tests)")
    x = sub.add_parser("delete")
    x.add_argument("--paths", type=Path, nargs="+", required=True)
    args = p.parse_args(argv)

    if args.task == "download":
        download(args.url, args.dest)
    elif args.task == "packages":
        args.dir.mkdir(parents=True, exist_ok=True)
        unpack_packages(args.dir, args.into)
        problems = check_inputs(args.into, json.loads(args.split.read_text()))
        if problems:
            sys.exit("inputs missing under " + str(args.into) + ":\n  " + "\n  ".join(problems) +
                     f"\nPlace the official KITTI-360 zips (calibration, data_poses, data_3d_bboxes, data_3d_semantics, "
                     f"data_2d_semantics) in {args.dir} and run again.")
    elif args.task == "weights":
        warm_weights(args.mtrans, args.sha256, args.record, args.dinov2, args.detector)
    elif args.task == "ufld":
        prepare_ufld(args.url, args.commit, args.repo, args.weights, args.sha256, args.config, args.record,
                     load=not args.no_load)
    elif args.task == "delete":
        for path in args.paths:
            if path.exists():
                path.unlink()
                print(f"deleted {path}")


if __name__ == "__main__":
    main()
