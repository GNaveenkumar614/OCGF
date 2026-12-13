"""The paper pipeline's job graph: every step x drive, run x seed and evaluation, with its command and dependencies.

Order (also the launch order when several jobs are ready):
  inputs       downloads (zips: download), packages (unpack + input check), weights (teacher + caches)
  prep         data-prep per drive (01)                                         -> gate prep_review
  teachers     detector (02), MTrans per drive and source (04), oracle inputs (E3 only), G4 report (val/test),
               road labels (05, train drives), evaluation GT (06, val/test)    -> gate teacher_review
  records      one BEV-records folder per records key (07_records)
  timing       one epoch of training.timing_config                             -> gate epochs (EPOCHS for all)
  train        every enabled run x seed (07_runs)
  eval         every run x seed on val (clean, E5 for evaluation.e5_runs, post-hoc for evaluation.post_hoc)
                                                                                -> gate freeze
               then the same on test
  report       aggregate per part (09), figures and tables (10), demo videos (11)
  lanes        (lanes.enabled) lane teacher v2 on KITTI raw: UFLD code and weights (lanes/ufld), camera lines
               (lanes/camera, GPU), the lane teacher with them fused (lanes/teacher); lane-only training, lane demo.
               lanes.camera false: the lane teacher on the LiDAR alone
Object jobs appear only if an enabled run needs that object source; the teacher-quality report needs the detector's.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import yaml

from ..evaluation.perturb import perturbation_set, spec_name
from ..training.experiment import load_config, records_key, resolve
from .config import REPO, PipelineConfig
from .layout import Layout, run_name
from .state import State, signature

PY = sys.executable
EPOCHS_PLACEHOLDER = "<epochs: approve the epochs gate>"


@dataclass
class Job:
    name: str
    stage: str
    resource: str                                  # gpu | cpu | net | gate
    cmd: list | None = None
    deps: tuple = ()
    check: Callable[[], str | None] | None = None  # None when the outputs look complete, else what is missing
    gate: str | None = None
    note: str = ""

    @property
    def signature(self) -> str:
        return signature(self.cmd) if self.cmd else ""


def script(name: str) -> str:
    return str(REPO / "scripts" / name)


def needs(*paths) -> Callable[[], str | None]:
    """A check that every path exists."""
    def check():
        missing = [str(p) for p in paths if not Path(p).exists()]
        return f"missing: {', '.join(missing)}" if missing else None
    return check


def trained(run_dir: Path, epochs) -> Callable[[], str | None]:
    def check():
        import json
        p = Path(run_dir) / "ckpt" / "progress.json"
        if not p.exists():
            return f"{p} missing"
        done = json.loads(p.read_text())["epoch"] + 1
        return None if isinstance(epochs, int) and done >= epochs else f"{done} of {epochs} epochs done"
    return check


def drive_number(sequence: str) -> str:
    return sequence.split("_")[4]


def epochs_value(cfg: PipelineConfig, state: State):
    e = cfg.training.get("epochs") or state.gate_value("epochs")
    return int(e) if e is not None else None


def build(cfg: PipelineConfig, layout: Layout, state: State, workers: int = 4) -> list[Job]:
    split = cfg.split()
    split_path = str(cfg.repo_path(cfg.data["split"]))
    train, val, test = split["train"], split["val"], split["test"]
    seqs = train + val + test
    roles = {s: split["drives"][s]["role"] for s in seqs}
    keep_every = {s: split["drives"][s].get("keep_every_m") for s in seqs}
    data_root = str(layout.base)
    jobs: list[Job] = []
    add = jobs.append
    W = str(workers)
    ckpt_minutes = str(cfg.checkpoint_minutes())

    # ------------------------------------------------------------------ inputs
    mode, sources_path, zip_jobs = cfg.data["zips"], cfg.repo_path(cfg.data["sources"]), {s: [] for s in seqs}
    if mode == "download":
        src = yaml.safe_load(sources_path.read_text())
        local = {"velodyne": {}, "images_00": {}}
        for s in seqs:
            for kind in ("velodyne", "images_00"):
                url = src[kind][s]
                dest = layout.zips / url.rsplit("/", 1)[-1]
                name = f"download/{s}/{kind}"
                add(Job(name, "inputs", "net", [PY, "-m", "ocgf.pipeline.tasks", "download", "--url", url, "--dest",
                                                 str(dest)], check=needs(dest)))
                local[kind][s] = str(dest)
                zip_jobs[s].append(name)
        for kind in ("velodyne_timestamps", "image_timestamps"):
            dest = layout.zips / src[kind].rsplit("/", 1)[-1]
            add(Job(f"download/{kind}", "inputs", "net", [PY, "-m", "ocgf.pipeline.tasks", "download", "--url",
                                                          src[kind], "--dest", str(dest)], check=needs(dest)))
            local[kind] = str(dest)
            for s in seqs:
                zip_jobs[s].append(f"download/{kind}")
        sources_path = layout.state_dir / "sources_local.yaml"
        sources_path.parent.mkdir(parents=True, exist_ok=True)
        text = "# written by the paper pipeline: the downloaded zips (data.zips: download)\n" + yaml.safe_dump(local)
        if not sources_path.exists() or sources_path.read_text() != text:
            sources_path.write_text(text)
    add(Job("packages", "inputs", "cpu", [PY, "-m", "ocgf.pipeline.tasks", "packages", "--dir", str(layout.packages),
                                          "--into", str(layout.kitti360), "--split", split_path],
            note="unpacks the official small packages placed by hand and checks every drive's inputs"))
    ckpt = layout.base / cfg.data["mtrans_checkpoint"]
    weights_cmd = [PY, "-m", "ocgf.pipeline.tasks", "weights", "--mtrans", str(ckpt), "--record",
                   str(layout.state_dir / "weights.json"), "--dinov2", "dinov2_vits14_reg",
                   cfg.teachers.get("road_camera", "dinov2_vitg14_reg"), "--detector"]
    if cfg.data.get("mtrans_checkpoint_sha256"):
        weights_cmd += ["--sha256", cfg.data["mtrans_checkpoint_sha256"]]
    add(Job("weights", "inputs", "net", weights_cmd, check=needs(layout.state_dir / "weights.json")))

    # ------------------------------------------------------------------ data-prep
    for s in seqs:
        cmd = [PY, script("prepare_kitti360.py"), "--input-root", str(layout.kitti360), "--out", str(layout.prep(s)),
               "--scratch", str(layout.scratch / "prep" / s), "--sequence", s, "--role", roles[s],
               "--mode", "auto" if mode == "download" else mode, "--sources", str(sources_path), "--dev-frames", "0",
               "--resume"]
        if keep_every[s]:
            cmd += ["--keep-every-m", str(keep_every[s])]
        add(Job(f"prep/{s}", "prep", "cpu", cmd, ("packages", *zip_jobs[s]),
                needs(layout.prep(s) / "manifest.json", layout.prep(s) / "frame_index" / f"{s}.csv")))
        if mode == "download" and cfg.data.get("delete_zips_after_prep"):
            zips = [layout.zips / Path(p).name for p in (yaml.safe_load(sources_path.read_text())["velodyne"][s],
                                                          yaml.safe_load(sources_path.read_text())["images_00"][s])]
            add(Job(f"cleanup/{s}", "prep", "cpu", [PY, "-m", "ocgf.pipeline.tasks", "delete", "--paths",
                                                    *map(str, zips)], (f"prep/{s}",)))
    prep_jobs = tuple(f"prep/{s}" for s in seqs)
    add(Job("gate/prep_review", "prep", "gate", deps=prep_jobs, gate="prep_review",
            note=f"read {layout.base / '01_prep'}/<drive>/report/report.md for every drive"))

    # ------------------------------------------------------------------ teachers
    runs = cfg.enabled_runs()
    resolved = {r.config: resolve(load_config(r.path)) for r in runs}
    timing_cfg = cfg.training.get("timing_config", "e0_concat")
    if timing_cfg not in resolved:
        resolved[timing_cfg] = resolve(load_config(REPO / "configs" / "student" / f"{timing_cfg}.yaml"))
    sources_needed = {res.object_source for res in resolved.values() if res.uses_objects or res.model.objects}
    if cfg.evaluation.get("post_hoc"):
        sources_needed.add("detector")
    tq_on = bool(cfg.teachers.get("teacher_quality"))
    object_jobs = {"detector": [], "oracle2d": [], "oracle3d": []}
    teacher_jobs = []
    if "detector" in sources_needed or tq_on:
        add(Job("detector", "teachers", "gpu",
                [PY, script("run_detector.py"), "--input-root", data_root, "--out", str(layout.detections),
                 "--drives", *map(drive_number, seqs), "--every-m", str(cfg.teachers.get("detector_every_m", 2.5)),
                 "--resume"], ("gate/prep_review", "weights"),
                needs(*(layout.detection_file(s) for s in seqs), layout.detections / "manifest.json")))
        teacher_jobs.append("detector")
        for s in seqs:
            out = layout.object_file("detector", s)
            name = f"mtrans/detector/{s}"
            add(Job(name, "teachers", "gpu",
                    [PY, script("run_mtrans.py"), "--checkpoint", str(ckpt), "--input-root", data_root, "--detections",
                     str(layout.detection_file(s)), "--sequence", s, "--out", str(out), "--cache",
                     str(layout.scratch / "mtrans_cache"), "--num-workers", W, "--resume"], ("detector", "weights"),
                    needs(out, out.with_suffix(".manifest.json"))))
            object_jobs["detector"].append(name)
    if sources_needed & {"oracle2d", "oracle3d"}:
        for s in seqs:
            name = f"oracle/{s}"
            add(Job(name, "teachers", "cpu", [PY, script("make_oracle_objects.py"), "--input-root", data_root,
                                              "--sequence", s, "--out", str(layout.objects)], ("gate/prep_review",),
                    needs(layout.object_file("oracle3d", s), layout.objects / "oracle2d" / f"{s}.txt"),
                    note="ORACLE inputs from the KITTI-360 ground truth (E3 upper bounds only)"))
            object_jobs["oracle3d"].append(name)
            if "oracle2d" in sources_needed:
                out = layout.object_file("oracle2d", s)
                add(Job(f"mtrans/oracle2d/{s}", "teachers", "gpu",
                        [PY, script("run_mtrans.py"), "--checkpoint", str(ckpt), "--input-root", data_root,
                         "--detections", str(layout.objects / "oracle2d" / f"{s}.txt"), "--sequence", s, "--out",
                         str(out), "--box-source", "oracle2d", "--cache", str(layout.scratch / "mtrans_cache"),
                         "--num-workers", W, "--resume"], (name, "weights"), needs(out)))
                object_jobs["oracle2d"].append(f"mtrans/oracle2d/{s}")
    if tq_on:
        for s in val + test:
            out = layout.teacher_quality(s)
            add(Job(f"teacher_quality/{s}", "teachers", "cpu",
                    [PY, script("teacher_quality.py"), "--input-root", data_root, "--sequence", s, "--detections",
                     str(layout.detection_file(s)), "--objects", str(layout.objects / "detector"), "--out", str(out)],
                    (f"mtrans/detector/{s}",), needs(out)))
            teacher_jobs.append(f"teacher_quality/{s}")
    for s in train:
        cmd = [PY, script("run_road_teacher.py"), "--input-root", data_root, "--sequence", s, "--out",
               str(layout.road_labels), "--camera", cfg.teachers.get("road_camera", "dinov2_vitg14_reg"), "--qa", "8",
               "--resume"] + (["--save-parts"] if cfg.teachers.get("road_save_parts", True) else [])
        add(Job(f"road/{s}", "teachers", "gpu", cmd, ("gate/prep_review", "weights"),
                needs(layout.road_labels / s / "manifest.json")))
        teacher_jobs.append(f"road/{s}")
    for s in val + test:
        add(Job(f"eval_gt/{s}", "teachers", "cpu",
                [PY, script("build_eval_gt.py"), "--input-root", data_root, "--sequence", s, "--out",
                 str(layout.eval_gt), "--qa", "6", "--resume"], ("gate/prep_review",),
                needs(layout.eval_gt / s / "manifest.json")))
        teacher_jobs.append(f"eval_gt/{s}")
    all_objects = [j for v in object_jobs.values() for j in v]
    add(Job("gate/teacher_review", "teachers", "gate", deps=tuple(teacher_jobs + all_objects), gate="teacher_review",
            note="audit numbers (road teacher manifests, teacher-quality reports) and QA images"))

    # ------------------------------------------------------------------ records, timing, training
    def object_deps(res) -> tuple:
        if not (res.uses_objects or res.model.objects):
            return ()
        return tuple(object_jobs["detector"] if res.object_source == "detector" else
                     object_jobs["oracle3d"] + object_jobs.get(res.object_source, []))

    def train_cmd(config: str, records: Path, out: Path, seed: int, epochs, extra=()) -> list:
        res = resolved[config]
        cmd = [PY, script("train_student.py"), "--config", str(REPO / "configs" / "student" / f"{config}.yaml"),
               "--input-root", data_root, "--sequence", *train, "--road-labels", str(layout.road_labels),
               "--split", split_path, "--records", str(records), "--out", str(out), "--seed", str(seed),
               "--workers", W, "--checkpoint-minutes", ckpt_minutes, "--time-budget-hours", "100000", *extra]
        if res.uses_objects or res.model.objects:
            cmd += ["--objects", str(layout.objects)]
        return cmd + ["--epochs", str(epochs) if epochs is not None else EPOCHS_PLACEHOLDER]

    keys = {}
    for config in [r.config for r in runs] + [timing_cfg]:
        keys.setdefault(records_key(resolved[config]), config)
    for key, config in keys.items():
        res = resolved[config]
        add(Job(f"records/{key}", "records", "cpu",
                train_cmd(config, layout.records(key), layout.records(key).parent / f"_build_{key}", 0, 1,
                          ["--records-only"]),
                ("gate/teacher_review", *object_deps(res)), needs(*(layout.records(key) / s / "config.json"
                                                                    for s in train))))
    epochs = epochs_value(cfg, state)
    epochs_gate_deps = ()
    if cfg.training.get("epochs") is None:
        timing_out = layout.runs / f"_timing_{timing_cfg}"
        add(Job("timing", "train", "gpu",
                train_cmd(timing_cfg, layout.records(records_key(resolved[timing_cfg])), timing_out, 0, 1),
                (f"records/{records_key(resolved[timing_cfg])}",), trained(timing_out, 1),
                note="one epoch on the four training drives: its time sets EPOCHS"))
        epochs_gate_deps = ("timing",)
    add(Job("gate/epochs", "train", "gate", deps=epochs_gate_deps, gate="epochs",
            note="approve epochs --value N (one value for every run)"))
    train_jobs = {}
    order = sorted({s for r in runs for s in r.seeds})
    for seed in order:                                     # seed 0 of every run first: early results for all arms
        for r in runs:
            if seed not in r.seeds:
                continue
            res, out = resolved[r.config], layout.run(r.config, seed)
            name = f"train/{run_name(r.config, seed)}"
            add(Job(name, "train", "gpu", train_cmd(r.config, layout.records(records_key(res)), out, seed, epochs),
                    ("gate/epochs", f"records/{records_key(res)}", *object_deps(res)), trained(out, epochs)))
            train_jobs[(r.config, seed)] = name

    # ------------------------------------------------------------------ evaluations
    ev = cfg.evaluation
    specs = perturbation_set(cfg.repo_path(ev["perturbation_set"])) if ev.get("perturbation_set") else []
    e5, post_hoc, keep_preds = set(ev.get("e5_runs") or []), set(ev.get("post_hoc") or []), set(ev.get("save_preds") or [])
    qa = str(ev.get("qa", 4))
    eval_jobs = {"val": [], "test": []}
    for part in ev.get("parts", ["val", "test"]):
        for seed in order:
            for r in runs:
                if seed not in r.seeds:
                    continue
                res = resolved[r.config]
                for ph in ([False, True] if r.config in post_hoc else [False]):
                    for spec in [""] + (specs if r.config in e5 else []):
                        out = layout.evaluation(r.config, seed, part, spec_name(spec), ph)
                        cmd = [PY, script("evaluate_student.py"), "--run", str(layout.run(r.config, seed)),
                               "--input-root", data_root, "--sequence", *split[part], "--eval-gt", str(layout.eval_gt),
                               "--split", split_path, "--part", part, "--objects", str(layout.objects), "--out",
                               str(out), "--qa", qa if not spec else "1", "--workers", W]
                        if spec:
                            cmd += ["--perturb", spec]
                        if ph:
                            cmd += ["--post-hoc-boxes"]
                        if r.config in keep_preds and part == "test" and not spec and not ph and seed == r.seeds[0]:
                            cmd += ["--save-preds"]
                        deps = [train_jobs[(r.config, seed)], *object_deps(res)]
                        if ph:
                            deps += object_jobs["detector"]
                        if part == "test":
                            deps.append("gate/freeze")
                        name = f"eval/{run_name(r.config, seed, ph)}/{part}/{spec_name(spec)}"
                        add(Job(name, "eval", "gpu", cmd, tuple(dict.fromkeys(deps)),
                                needs(out / "metrics.json", out / "frames.jsonl")))
                        eval_jobs.setdefault(part, []).append(name)
        if part == "val" or "val" not in ev.get("parts", []):
            if not any(j.name == "gate/freeze" for j in jobs):
                add(Job("gate/freeze", "eval", "gate", deps=tuple(eval_jobs["val"] or train_jobs.values()),
                        gate="freeze", note="no config changes from here on; then the test evaluations"))

    # ------------------------------------------------------------------ report
    arms = [run_name(r.config) for r in runs] + [run_name(r.config, post_hoc=True) for r in runs if r.config in post_hoc]
    enabled = {r.config for r in runs}
    for part in ev.get("parts", ["val", "test"]):
        cmd = [PY, script("aggregate_runs.py"), "--root", str(layout.evals), "--runs", *arms, "--seeds",
               *map(str, order), "--part", part, "--perturbations", *specs, "--out", str(layout.aggregate(part))]
        if ev.get("reference") in enabled:
            cmd += ["--reference", run_name(ev["reference"])]
        if ev.get("floor") in enabled:
            cmd += ["--floor", run_name(ev["floor"])]
        add(Job(f"aggregate/{part}", "report", "cpu", cmd, tuple(eval_jobs.get(part, [])),
                needs(layout.aggregate(part) / "results.json")))
    out_cfg = cfg.outputs
    if out_cfg.get("figures", True):
        parts = ev.get("parts", ["val", "test"])
        add(Job("figures", "report", "cpu",
                [PY, script("paper_figures.py"), "--base", str(layout.base), "--pipeline-config", str(cfg.path),
                 "--out", str(layout.figures)], tuple(f"aggregate/{p}" for p in parts),
                needs(layout.figures / "manifest.json")))
    for config in out_cfg.get("demo") or []:
        if config not in enabled:
            continue
        r = next(r for r in runs if r.config == config)
        out = layout.demo(run_name(config))
        add(Job(f"demo/{config}", "report", "gpu",
                [PY, script("predict.py"), "--run", str(layout.run(config, r.seeds[0])), "--input-root", data_root,
                 "--sequence", test[0], "--split-part", "test", "--max-frames", str(out_cfg.get("demo_frames", 300)),
                 "--video", "--objects", str(layout.objects), "--out", str(out), "--workers", W],
                (train_jobs[(config, r.seeds[0])], "gate/freeze"), needs(out / "demo.gif")))

    # ------------------------------------------------------------------ lanes (optional)
    if cfg.lanes_on:
        ln = cfg.raw["lanes"]
        drive, lcfg = ln["drive"], ln["config"]
        tag = f"raw{drive.split('_')[-2]}"
        teacher_cmd = [PY, script("run_lane_teacher.py"), "--kitti-raw", str(layout.kitti_raw), "--sequence", drive,
                       "--out", str(layout.lane_labels), "--all-frames", "--qa", "6",
                       "--config", str(cfg.repo_path(ln.get("teacher_config", "configs/teachers/lane_v2.yaml")))]
        if ln.get("track_yaw_deg") is not None:
            teacher_cmd += ["--track-yaw-deg", str(ln["track_yaw_deg"])]
        teacher_deps = ()
        if ln.get("camera", True):                     # lane teacher v2: UFLD v2 CurveLanes lines, fused per cell
            ufld = layout.base / ln["ufld_repo"]
            weights = layout.base / ln["ufld_weights"]
            ufld_cmd = [PY, "-m", "ocgf.pipeline.tasks", "ufld", "--url", ln["ufld_url"], "--commit",
                        ln["ufld_commit"], "--repo", str(ufld), "--weights", str(weights), "--config",
                        ln.get("ufld_config", "curvelanes_res34"), "--record", str(layout.state_dir / "ufld.json")]
            if ln.get("ufld_weights_sha256"):
                ufld_cmd += ["--sha256", ln["ufld_weights_sha256"]]
            add(Job("lanes/ufld", "lanes", "net", ufld_cmd, check=needs(layout.state_dir / "ufld.json"),
                    note="clones the UFLD v2 code at its pinned commit, checks the CurveLanes checkpoint, loads it"))
            add(Job("lanes/camera", "lanes", "gpu",
                    [PY, script("run_lane_camera.py"), "--kitti-raw", str(layout.kitti_raw), "--sequence", drive,
                     "--ufld-repo", str(ufld), "--weights", str(weights), "--config",
                     ln.get("ufld_config", "curvelanes_res34"), "--out", str(layout.lane_camera), "--threads", W],
                    ("lanes/ufld",), needs(layout.lane_camera / drive / "manifest.json"),
                    note="lane lines on every usable frame (resumes: frames already written are kept)"))
            teacher_cmd += ["--camera-lines", str(layout.lane_camera)]
            teacher_deps = ("lanes/camera",)
        add(Job("lanes/teacher", "lanes", "cpu", teacher_cmd, teacher_deps,
                needs(layout.lane_labels / drive / "manifest.json")))
        init = next((r for r in runs if r.config == ln.get("init_from", "e0_concat")), None)
        lane_res = resolve(load_config(REPO / "configs" / "student" / f"{lcfg}.yaml"))
        out = layout.runs / f"{run_name(lcfg)}_{tag}_s0"
        deps = ["lanes/teacher", "gate/epochs"] + ([train_jobs[(init.config, init.seeds[0])]] if init else [])
        init_dir = layout.run(init.config, init.seeds[0]) if init else layout.run(ln.get("init_from", "e0_concat"), 0)
        add(Job("lanes/train", "lanes", "gpu",
                [PY, script("train_student.py"), "--config", str(REPO / "configs" / "student" / f"{lcfg}.yaml"),
                 "--kitti-raw", str(layout.kitti_raw), "--sequence", drive, "--lane-labels", str(layout.lane_labels),
                 "--split", str(cfg.repo_path(ln["split"])), "--records", str(layout.records(records_key(lane_res))),
                 "--out", str(out), "--init-from", str(init_dir), "--seed", "0", "--workers", W,
                 "--checkpoint-minutes", ckpt_minutes, "--time-budget-hours", "100000",
                 "--epochs", str(epochs) if epochs is not None else EPOCHS_PLACEHOLDER], tuple(deps),
                trained(out, epochs)))
        add(Job("lanes/demo", "lanes", "gpu",
                [PY, script("predict.py"), "--run", str(out), "--kitti-raw", str(layout.kitti_raw), "--sequence", drive,
                 "--split-part", "val", "--max-frames", str(out_cfg.get("demo_frames", 300)), "--video", "--out",
                 str(layout.demo(f"{run_name(lcfg)}_{tag}")), "--workers", W], ("lanes/train",),
                needs(layout.demo(f"{run_name(lcfg)}_{tag}") / "demo.gif")))

    names = [j.name for j in jobs]
    assert len(names) == len(set(names)), "duplicate job names"
    known = set(names)
    for j in jobs:
        missing = [d for d in j.deps if d not in known]
        assert not missing, f"{j.name} depends on unknown jobs {missing}"
    return jobs
