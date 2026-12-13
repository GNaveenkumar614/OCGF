"""Where the paper pipeline keeps everything: one versioned folder, numbered step folders, explicit names.

<root>/<name>/                          e.g. /data/ocgf/paper_v1
  state/state.json, state/done/*.json   pinned commit, gate approvals, job history; one marker per finished job
  state/machine.json, sources_local.yaml
  logs/<job>.log                        one log per job (appended per attempt)
  inputs/kitti360/packages/*.zip        official small packages, placed by hand (unpacked beside them)
  inputs/kitti360/zips/*.zip            downloaded scan and image_00 zips (zips: download)
  inputs/weights/mtrans_v1/last.pt      the MTrans teacher of record
  inputs/weights/ufld_v2/               lanes: UFLD v2 code (cloned) and its CurveLanes checkpoint (placed by hand)
  inputs/kitti_raw/                     KITTI raw drive 0042 (lanes only)
  scratch/                              temporary (data-prep scratch, MTrans point cache)
  01_prep/<sequence>/                   data-prep output: scans and image shards, frame index, report
  02_detections/kitti360/<sequence>.txt 2D detector
  04_objects/{detector,oracle2d,oracle3d}/<sequence>.jsonl (+ .manifest.json)   MTrans and oracle object files
  04_teacher_quality/<sequence>.json    G4 report
  05_road_labels/<sequence>/<frame>.npz road teacher
  05_lane_camera/<drive>/<frame>.json   lane teacher v2's camera lines (UFLD v2 CurveLanes; lanes only)
  05_lane_labels/<drive>/               lane teacher (KITTI raw, lanes only; v2: the camera lines fused)
  06_eval_gt/<sequence>/<frame>.npz     evaluation ground truth
  07_records/<records key>/<sequence>/  BEV records, shared by runs with the same inputs and targets
  07_runs/paper_<config>_s<seed>/       training runs (ckpt/last.pt, prev.pt, train.log, manifest.json)
  08_eval/<run>[+posthoc]_s<seed>/<part>/<perturbation>/   evaluations (metrics.json, frames.jsonl, qa/)
  09_aggregate/<part>/                  mean +- std over seeds, bootstrap contrasts
  10_figures/                           figures (PDF) and tables (LaTeX)
  11_demo/<run>/                        demo videos
The base folder doubles as the scripts' --input-root: the raw packages (inputs/kitti360) and the data-prep outputs
(01_prep) are the only copies there, so discovery cannot pick a wrong one.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

RUN_PREFIX = "paper"


def run_name(config: str, seed: int | None = None, post_hoc: bool = False) -> str:
    """'paper_<config>' (an arm), with '+posthoc' for the post-hoc evaluation and '_s<seed>' for one seed."""
    name = f"{RUN_PREFIX}_{config}" + ("+posthoc" if post_hoc else "")
    return name if seed is None else f"{name}_s{seed}"


@dataclass(frozen=True)
class Layout:
    root: Path
    name: str

    @property
    def base(self) -> Path:
        return Path(self.root) / self.name

    # ---- bookkeeping
    @property
    def state_dir(self) -> Path:
        return self.base / "state"

    @property
    def done_dir(self) -> Path:
        return self.state_dir / "done"

    @property
    def logs(self) -> Path:
        return self.base / "logs"

    @property
    def scratch(self) -> Path:
        return self.base / "scratch"

    # ---- inputs
    @property
    def kitti360(self) -> Path:
        return self.base / "inputs" / "kitti360"

    @property
    def packages(self) -> Path:
        return self.kitti360 / "packages"

    @property
    def zips(self) -> Path:
        return self.kitti360 / "zips"

    @property
    def weights(self) -> Path:
        return self.base / "inputs" / "weights"

    @property
    def kitti_raw(self) -> Path:
        return self.base / "inputs" / "kitti_raw"

    # ---- steps
    def prep(self, sequence: str) -> Path:
        return self.base / "01_prep" / sequence

    @property
    def detections(self) -> Path:
        return self.base / "02_detections"

    def detection_file(self, sequence: str) -> Path:
        return self.detections / "kitti360" / f"{sequence}.txt"

    @property
    def objects(self) -> Path:
        return self.base / "04_objects"

    def object_file(self, source: str, sequence: str) -> Path:
        return self.objects / source / f"{sequence}.jsonl"

    def teacher_quality(self, sequence: str) -> Path:
        return self.base / "04_teacher_quality" / f"{sequence}.json"

    @property
    def road_labels(self) -> Path:
        return self.base / "05_road_labels"

    @property
    def lane_camera(self) -> Path:
        return self.base / "05_lane_camera"

    @property
    def lane_labels(self) -> Path:
        return self.base / "05_lane_labels"

    @property
    def eval_gt(self) -> Path:
        return self.base / "06_eval_gt"

    def records(self, key: str) -> Path:
        return self.base / "07_records" / key

    def run(self, config: str, seed: int) -> Path:
        return self.base / "07_runs" / run_name(config, seed)

    @property
    def runs(self) -> Path:
        return self.base / "07_runs"

    @property
    def evals(self) -> Path:
        return self.base / "08_eval"

    def evaluation(self, config: str, seed: int, part: str, spec_folder: str, post_hoc: bool = False) -> Path:
        return self.evals / run_name(config, seed, post_hoc) / part / spec_folder

    def aggregate(self, part: str) -> Path:
        return self.base / "09_aggregate" / part

    @property
    def figures(self) -> Path:
        return self.base / "10_figures"

    def demo(self, name: str) -> Path:
        return self.base / "11_demo" / name
