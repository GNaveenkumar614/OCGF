"""The paper pipeline: its config and run matrix, the job graph, the runner (with stand-in jobs), the commit pin and the
figures script on synthetic evaluation outputs."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ocgf.pipeline.config import REPO, PipelineConfig
from ocgf.pipeline.jobs import EPOCHS_PLACEHOLDER, Job, build
from ocgf.pipeline.layout import Layout, run_name
from ocgf.pipeline.runner import Runner, describe
from ocgf.pipeline.state import State

CONFIG = REPO / "configs" / "paper" / "pipeline_v1.yaml"
CORE = ["e0_camera_ipm", "e0_lidar", "e0_concat", "e1_posthoc", "e1_objects", "e2_gate", "e4_fixed", "e4_gate_noq",
        "e4_gate_q"]


def raw():
    return copy.deepcopy(PipelineConfig.load(CONFIG).raw)


def graph(tmp_path, r=None, approve_epochs=None):
    cfg = PipelineConfig(r or raw(), CONFIG)
    layout = Layout(tmp_path, cfg.name)
    state = State(layout)
    if approve_epochs:
        state.approve("epochs", approve_epochs)
    jobs = build(cfg, layout, state, workers=2)
    return cfg, layout, state, {j.name: j for j in jobs}, jobs


def test_the_run_matrix_has_the_core_on_and_the_optional_runs_off():
    cfg = PipelineConfig.load(CONFIG)
    assert [r.config for r in cfg.enabled_runs()] == CORE
    assert all(r.seeds == (0, 1, 2) for r in cfg.enabled_runs())
    optional = [n for n, e in cfg.runs.items() if not e["enabled"]]
    assert {"e3_gt3d", "t1_quality0", "t1_quality05", "a2_flat_plane", "s3_no_consistency"} <= set(optional)
    bad = raw()
    bad["evaluation"]["e5_runs"] = ["no_such_run"]
    with pytest.raises(ValueError, match="not in the run matrix"):
        PipelineConfig(bad)
    bad = raw()
    bad["runs"]["e2_gate"] = {"enable": True}
    with pytest.raises(ValueError, match="enabled"):
        PipelineConfig(bad)


def test_the_graph_covers_every_step_and_waits_for_the_gates(tmp_path):
    cfg, layout, state, jobs, _ = graph(tmp_path)
    split = cfg.split()
    drives = split["train"] + split["val"] + split["test"]
    assert all(f"prep/{s}" in jobs and f"mtrans/detector/{s}" in jobs for s in drives)
    assert {f"road/{s}" for s in split["train"]} <= set(jobs) and not any(f"road/{s}" in jobs for s in split["test"])
    assert {f"eval_gt/{s}" for s in split["val"] + split["test"]} <= set(jobs)
    assert sum(n.startswith("train/") for n in jobs) == 27
    assert {"gate/prep_review", "gate/teacher_review", "gate/epochs", "gate/freeze"} <= set(jobs)
    t = jobs[f"train/{run_name('e2_gate', 1)}"]
    assert EPOCHS_PLACEHOLDER in t.cmd and "gate/epochs" in t.deps and "--objects" in t.cmd
    assert "--objects" not in jobs[f"train/{run_name('e4_fixed', 0)}"].cmd           # no objects in E4
    val = jobs[f"eval/{run_name('e4_gate_q', 0)}/val/clean"]
    test = jobs[f"eval/{run_name('e4_gate_q', 0)}/test/rings4"]
    assert "gate/freeze" not in val.deps and "gate/freeze" in test.deps and "rings=4" in test.cmd
    assert f"eval/{run_name('e0_lidar', 0)}/val/rings4" not in jobs                 # E5 only for evaluation.e5_runs
    ph = jobs[f"eval/{run_name('e1_posthoc', 0, post_hoc=True)}/test/clean"]
    assert "--post-hoc-boxes" in ph.cmd
    keep = jobs[f"eval/{run_name('e2_gate', 0)}/test/clean"]
    assert "--save-preds" in keep.cmd and "--save-preds" not in jobs[f"eval/{run_name('e2_gate', 1)}/test/clean"].cmd
    records = [n for n in jobs if n.startswith("records/")]
    assert len(records) == 3                                         # plain, box targets only, boxes in and out
    assert all("--records-only" in jobs[n].cmd for n in records)
    prep = jobs["prep/2013_05_28_drive_0000_sync"].cmd
    assert prep[prep.index("--keep-every-m") + 1] == "2.5" and "--resume" in prep   # 0000 at 2.5 m too
    _, _, _, again, _ = graph(tmp_path)
    assert all(again[n].signature == j.signature for n, j in jobs.items())      # stable commands, stable markers


def test_approving_the_epochs_sets_one_value_for_every_run(tmp_path):
    _, _, _, jobs, _ = graph(tmp_path, approve_epochs=40)
    for n, j in jobs.items():
        if n.startswith("train/"):
            assert j.cmd[j.cmd.index("--epochs") + 1] == "40"
    r = raw()
    r["training"]["epochs"] = 25                                     # set in the config: no timing run needed
    _, _, _, jobs, _ = graph(tmp_path, r)
    assert "timing" not in jobs and jobs["gate/epochs"].deps == ()


def test_optional_runs_and_modes_add_or_drop_their_jobs(tmp_path):
    r = raw()
    for name in ("e1_posthoc", "e1_objects", "e2_gate"):
        r["runs"][name]["enabled"] = False
    r["evaluation"].update(e5_runs=["e0_concat", "e4_fixed"], post_hoc=[], save_preds=[])
    r["outputs"]["demo"] = []
    r["teachers"]["teacher_quality"] = False
    r["data"]["zips"] = "remote"
    _, _, _, jobs, _ = graph(tmp_path, r)
    assert not any(n.startswith(("detector", "mtrans/", "download/")) for n in jobs)   # no objects, no downloads
    prep = jobs["prep/2013_05_28_drive_0009_sync"].cmd
    assert prep[prep.index("--mode") + 1] == "remote" and prep[prep.index("--sources") + 1].endswith("kitti360.yaml")
    r = raw()
    r["runs"]["e3_gt3d"]["enabled"] = True
    r["runs"]["t1_quality05"]["enabled"] = True
    _, _, _, jobs, _ = graph(tmp_path, r)
    assert "oracle/2013_05_28_drive_0009_sync" in jobs and "mtrans/oracle2d/2013_05_28_drive_0009_sync" not in jobs
    assert sum(n.startswith("records/") for n in jobs) == 5           # + the oracle 3D and the threshold records
    t = jobs[f"train/{run_name('e3_gt3d', 0)}"]
    assert "oracle/2013_05_28_drive_0000_sync" in t.deps


def test_lanes_on_build_lane_teacher_v2_from_ufld_camera_lines(tmp_path):
    """lanes.enabled: the UFLD code and weights are prepared once, the camera step runs on the GPU, and the lane teacher
    fuses its lines with the v2 config; with lanes.camera false the teacher runs on the LiDAR alone. A given heading
    correction reaches the teacher; none given leaves it to the corrections file."""
    r = raw()
    r["lanes"]["enabled"] = True
    cfg, layout, _, jobs, _ = graph(tmp_path, r, approve_epochs=30)
    drive = r["lanes"]["drive"]
    ufld, cam, teacher = jobs["lanes/ufld"], jobs["lanes/camera"], jobs["lanes/teacher"]
    assert ufld.resource == "net" and r["lanes"]["ufld_commit"] in ufld.cmd and "--sha256" not in ufld.cmd
    assert cam.resource == "gpu" and cam.deps == ("lanes/ufld",) and "run_lane_camera.py" in cam.cmd[1]
    assert cam.cmd[cam.cmd.index("--out") + 1] == str(layout.lane_camera)
    assert teacher.deps == ("lanes/camera",)
    assert teacher.cmd[teacher.cmd.index("--camera-lines") + 1] == str(layout.lane_camera)
    assert teacher.cmd[teacher.cmd.index("--config") + 1].endswith("lane_v2.yaml") and "--track-yaw-deg" not in teacher.cmd
    assert teacher.check() is not None                     # done only once its manifest is written, not its folder
    (layout.lane_labels / drive).mkdir(parents=True)
    assert teacher.check() is not None
    (layout.lane_labels / drive / "manifest.json").write_text("{}")
    assert teacher.check() is None
    train = jobs["lanes/train"]
    assert "lanes/teacher" in train.deps and train.cmd[train.cmd.index("--lane-labels") + 1] == str(layout.lane_labels)
    r["lanes"].update(camera=False, track_yaw_deg=0.4, ufld_weights_sha256="ab" * 32)
    _, _, _, jobs, _ = graph(tmp_path, r, approve_epochs=30)
    assert "lanes/ufld" not in jobs and "lanes/camera" not in jobs and jobs["lanes/teacher"].deps == ()
    t = jobs["lanes/teacher"].cmd
    assert "--camera-lines" not in t and t[t.index("--track-yaw-deg") + 1] == "0.4"
    r["lanes"]["camera"] = True
    _, _, _, jobs, _ = graph(tmp_path, r, approve_epochs=30)
    assert jobs["lanes/ufld"].cmd[jobs["lanes/ufld"].cmd.index("--sha256") + 1] == "ab" * 32


def test_the_ufld_task_clones_the_pinned_commit_and_checks_the_checkpoint(tmp_path):
    import subprocess
    from ocgf.pipeline.tasks import main as task
    src = tmp_path / "ufld_src"                          # a stand-in for the UFLD v2 repository
    src.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(src), *a], check=True, capture_output=True, text=True)
    git("init", "-q")
    (src / "README.md").write_text("ufld")
    git("add", "README.md")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "one")
    commit = git("rev-parse", "HEAD").stdout.strip()
    repo, weights, record = tmp_path / "w" / "code", tmp_path / "w" / "curvelanes_res34.pth", tmp_path / "ufld.json"
    args = ["ufld", "--url", str(src), "--commit", commit, "--repo", str(repo), "--weights", str(weights),
            "--record", str(record), "--no-load"]
    with pytest.raises(SystemExit, match="UFLD checkpoint not found"):
        task(args)
    assert (repo / "README.md").exists() and not record.exists()          # cloned, then stopped at the checkpoint
    weights.write_bytes(b"weights")
    with pytest.raises(SystemExit, match="differs from the pinned"):
        task(args + ["--sha256", "0" * 64])
    task(args)
    rec = json.loads(record.read_text())
    assert rec["commit"] == commit and len(rec["sha256"]) == 64 and rec["pinned"] is False and rec["loaded"] is False
    with pytest.raises(SystemExit, match="not found"):
        task(["ufld", "--url", str(src), "--commit", "f" * 40, "--repo", str(repo), "--weights", str(weights),
              "--record", str(record), "--no-load"])


def fake_job(name, path, deps=(), fail=False, resource="cpu"):
    code = ("import sys; sys.exit(3)" if fail else f"from pathlib import Path; Path({str(path)!r}).write_text('ok')")
    return Job(name, "test", resource, [sys.executable, "-c", code], tuple(deps),
               check=(lambda: None if Path(path).exists() else "no output"))


def test_the_runner_respects_dependencies_gates_failures_and_resumes(tmp_path):
    cfg = PipelineConfig(raw(), CONFIG)
    layout = Layout(tmp_path, "p")
    state = State(layout)
    out = tmp_path / "out"
    out.mkdir()
    jobs = [fake_job("a", out / "a"), fake_job("b", out / "b", ["a"], resource="gpu"),
            Job("gate/freeze", "test", "gate", deps=("b",), gate="freeze"),
            fake_job("c", out / "c", ["gate/freeze"]), fake_job("bad", out / "bad", ["a"], fail=True),
            fake_job("after_bad", out / "x", ["bad"])]
    lines = []
    res = Runner(jobs, cfg, state, layout, [""], cpu_slots=2, net_slots=1, log=lines.append, poll=0.05).run()
    assert set(res["done"]) == {"a", "b"} and res["failed"] == ["bad"]
    assert res["status"]["gate/freeze"] == "gate" and res["status"]["c"] == "waiting"
    assert res["status"]["after_bad"] == "waiting" and not (out / "x").exists()
    assert any("exit 3" in l for l in lines) and (layout.logs / "bad.log").exists()
    state.approve("freeze")
    (out / "a").unlink()                                             # a finished job is not rerun: its marker stands
    res = Runner(jobs, cfg, state, layout, [""], log=lambda m: None, poll=0.05).run(only=lambda n: n != "bad")
    assert "c" in res["done"] and not (out / "a").exists()
    jobs[0] = fake_job("a", out / "a2")                              # another command: the job runs again
    Runner(jobs, cfg, state, layout, [""], log=lambda m: None, poll=0.05).run(only=lambda n: n == "a")
    assert (out / "a2").exists()
    assert describe(jobs, cfg, state)["bad"] == "failed"


def test_the_commit_is_pinned_on_the_first_run(tmp_path):
    state = State(Layout(tmp_path, "p"))
    assert "pinned" in state.check_commit("abc123", None)
    assert state.check_commit("abc123", None) is None
    with pytest.raises(SystemExit, match="pinned to commit abc123"):
        state.check_commit("def456", None)
    assert "changed" in state.check_commit("def456", None, allow_change=True)
    assert state.data["commit"] == "def456" and any("changed" in h["event"] for h in state.data["history"])


def test_the_command_line_status_dry_run_and_gate_refusal(tmp_path, capsys):
    sys.path.insert(0, str(REPO / "scripts"))
    import paper_pipeline
    paper_pipeline.main(["--root", str(tmp_path), "status"])
    assert "ready" in capsys.readouterr().out
    paper_pipeline.main(["--root", str(tmp_path), "run", "--dry-run", "--only", "prep/*0010*"])
    out = capsys.readouterr().out
    assert "prepare_kitti360.py" in out and "train_student.py" not in out
    assert not json.loads((tmp_path / "paper_v1" / "state" / "state.json").read_text()
                          if (tmp_path / "paper_v1" / "state" / "state.json").exists() else '{"commit": null}')["commit"]
    with pytest.raises(SystemExit, match="not finished"):
        paper_pipeline.main(["--root", str(tmp_path), "approve", "freeze"])


# ---------------------------------------------------------------- figures on synthetic evaluation outputs

def write_eval(layout, config, seed, part, spec, rng, posthoc=False, gate=False):
    from ocgf.evaluation.metrics import Evaluator
    from test_metrics import GRID, street_layers
    ev, rows = Evaluator(), []
    out = layout.evaluation(config, seed, part, spec, posthoc)
    for k in range(3):
        layers = street_layers()
        probs = {h: rng.uniform(size=GRID.shape) for h in ("road", "occ", "unk")}
        fr = ev.add(probs, layers)
        fid = f"kitti360/2013_05_28_drive_0009_sync/{k:010d}"
        rows.append({"fid": fid, **{f"{r}/{kk}": v for r, d in fr.items() for kk, v in d.items()}})
    out.mkdir(parents=True, exist_ok=True)
    (out / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    g = None
    if gate:
        from ocgf.evaluation.gate_log import EDGES, Q_CHANNELS
        g = {"mean_w_C": float(rng.uniform(0.4, 0.6)),
             "by_channel": {c: [{"lo": float(EDGES[c][i]), "hi": float(EDGES[c][i + 1]), "cells": 10,
                                 "mean_w_C": float(rng.uniform(0.3, 0.7))} for i in range(len(EDGES[c]) - 1)]
                            for c in Q_CHANNELS}}
    (out / "metrics.json").write_text(json.dumps({"part": part, "split": "kitti360_paper_v1_frames",
                                                  "metrics": ev.result(), "gate": g}))


def test_figures_and_tables_come_from_the_evaluation_outputs(tmp_path):
    pytest.importorskip("matplotlib")
    sys.path.insert(0, str(REPO / "scripts"))
    import aggregate_runs
    import paper_figures
    r = raw()
    for name in r["runs"]:
        r["runs"][name]["enabled"] = name in ("e0_camera_ipm", "e0_concat", "e2_gate", "e4_fixed", "e4_gate_q")
        r["runs"][name]["seeds"] = [0, 1]
    r["evaluation"].update(e5_runs=["e0_concat", "e2_gate", "e4_fixed", "e4_gate_q"], post_hoc=[],
                           save_preds=["e0_concat", "e2_gate"])
    cfg_path = tmp_path / "pipeline.yaml"
    import yaml
    cfg_path.write_text(yaml.safe_dump(r))
    layout = Layout(tmp_path, "paper_v1")
    rng = np.random.default_rng(0)
    for config in ("e0_camera_ipm", "e0_concat", "e2_gate", "e4_fixed", "e4_gate_q"):
        for seed in (0, 1):
            for spec in ("clean", "rings4", "blur3"):
                if spec != "clean" and config == "e0_camera_ipm":
                    continue
                write_eval(layout, config, seed, "test", spec, rng, gate=config in ("e2_gate", "e4_gate_q"))
    from ocgf.evaluation.gt_builder import save_layers
    from ocgf.utils.atomic import save_npz
    from test_metrics import GRID, street_layers
    seq = "2013_05_28_drive_0009_sync"
    for k in range(3):                                   # saved test predictions and the ground truth they are scored on
        save_layers(layout.eval_gt / seq / f"{k:010d}.npz", street_layers())
        for config in ("e0_concat", "e2_gate"):
            save_npz(layout.evaluation(config, 0, "test", "clean") / "preds" / seq / f"{k:010d}.npz",
                     **{h: rng.uniform(size=GRID.shape).astype(np.float16) for h in ("road", "occ", "unk")})
    aggregate_runs.main(["--root", str(layout.evals), "--runs", *[run_name(c) for c in ("e0_camera_ipm", "e0_concat",
                         "e2_gate", "e4_fixed", "e4_gate_q")], "--seeds", "0", "1", "--part", "test",
                         "--perturbations", "rings=4", "blur=3", "--reference", "paper_e4_fixed",
                         "--floor", "paper_e0_camera_ipm", "--n-boot", "50", "--out", str(layout.aggregate("test"))])
    out = tmp_path / "figs"
    paper_figures.main(["--base", str(layout.base), "--pipeline-config", str(cfg_path), "--out", str(out)])
    m = json.loads((out / "manifest.json").read_text())
    for name in ("fig_risk_coverage.pdf", "fig_reliability.pdf", "fig_robustness.pdf", "fig_gate_bins.pdf",
                 "fig_distance.pdf"):
        assert name in m["made"] and (out / "figures" / name).stat().st_size > 1000
    for name in ("tab_main.tex", "tab_h3.tex", "tab_regions.tex"):
        assert name in m["made"]
    main = (out / "tables" / "tab_main.tex").read_text()
    assert "OCGF (full model)" in main and "\\pm" in main and "\\toprule" in main
    assert "fig_qualitative.pdf" in m["made"] and len(m["qualitative"]["frames"]) == 3      # 2 most different + 1
    assert "differ most" in m["qualitative"]["rule"] and "tab_dataset" in m["skipped"]       # no data-prep here
