"""The final paper run on one machine: every step from the downloads to the figures, resumable (ocgf/pipeline/).

    python scripts/paper_pipeline.py --root /data/ocgf machine              what this machine has
    python scripts/paper_pipeline.py --root /data/ocgf status               every job: done / ready / waiting / gate
    python scripts/paper_pipeline.py --root /data/ocgf run --dry-run        the commands of the jobs not done yet
    python scripts/paper_pipeline.py --root /data/ocgf run                  run until done, a gate or a failure
    python scripts/paper_pipeline.py --root /data/ocgf run --only 'train/*' only these jobs (dependencies must be done)
    python scripts/paper_pipeline.py --root /data/ocgf approve prep_review
    python scripts/paper_pipeline.py --root /data/ocgf approve epochs --value 40
    python scripts/paper_pipeline.py --root /data/ocgf reset 'eval/*/val/*' forget done markers (outputs stay; the jobs
                                                                           run again and resume from what is there)

Config: configs/paper/pipeline_v1.yaml (--config). Everything goes to <root>/<name>/. A run pins the git commit on
its first start and refuses another commit later unless --allow-commit-change; a working tree with uncommitted
changes is refused unless --allow-dirty. Stop it any time (Ctrl-C, SIGTERM, a reboot): run it again to continue.
"""
import argparse
import fnmatch
import json
import shlex
import sys
from collections import Counter
from pathlib import Path

from ocgf.pipeline.config import GATES, REPO, PipelineConfig
from ocgf.pipeline.jobs import build
from ocgf.pipeline.layout import Layout
from ocgf.pipeline.machine import gpu_slots, probe, workers
from ocgf.pipeline.runner import Runner, describe
from ocgf.pipeline.state import State
from ocgf.utils.atomic import write_json


def setup(args):
    cfg = PipelineConfig.load(args.config)
    layout = Layout(args.root, cfg.name)
    layout.base.mkdir(parents=True, exist_ok=True)
    state = State(layout)
    saved = layout.state_dir / "machine.json"
    machine = json.loads(saved.read_text()) if saved.exists() and args.cmd in ("status", "approve", "reset") else None
    if machine is None:
        machine = probe(layout.base, REPO)
        write_json(saved, machine)
    slots = gpu_slots(cfg.machine.get("gpus", "auto"), machine.get("gpus") or [])
    jobs = build(cfg, layout, state, workers(cfg.machine.get("workers"), machine.get("cpus"), len(slots)))
    return cfg, layout, state, machine, slots, jobs


def timing_note(cfg, layout, jobs) -> str:
    """For the epochs gate: how long the timing epoch took, and what N epochs cost for every enabled run."""
    m = layout.runs / f"_timing_{cfg.training.get('timing_config', 'e0_concat')}" / "metrics.jsonl"
    if not m.exists():
        return "the timing run has not finished yet"
    seconds = json.loads(m.read_text().splitlines()[-1])["seconds"]
    n_runs = sum(1 for j in jobs if j.name.startswith("train/"))
    lines = [f"one epoch on the training drives took {seconds / 3600:.2f} h ({seconds:.0f} s);"]
    for n in (10, 20, 30, 40, 50):
        lines.append(f"  EPOCHS {n}: {n * seconds / 3600:.1f} h per run, {n * seconds * n_runs / 3600:.0f} GPU-hours "
                     f"for the {n_runs} enabled runs (before evaluation)")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="folder for everything (the pipeline uses <root>/<name>)")
    p.add_argument("--config", type=Path, default=REPO / "configs" / "paper" / "pipeline_v1.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("machine")
    sub.add_parser("status")
    r = sub.add_parser("run")
    r.add_argument("--dry-run", action="store_true")
    r.add_argument("--only", nargs="+", help="job-name patterns (fnmatch), e.g. 'prep/*' 'eval_gt/*'")
    r.add_argument("--allow-commit-change", action="store_true")
    r.add_argument("--allow-dirty", action="store_true")
    a = sub.add_parser("approve")
    a.add_argument("gate", choices=GATES)
    a.add_argument("--value", type=int, help="for the epochs gate: EPOCHS for every run")
    x = sub.add_parser("reset")
    x.add_argument("patterns", nargs="+")
    args = p.parse_args(argv)

    cfg, layout, state, machine, slots, jobs = setup(args)
    if args.cmd == "machine":
        print(json.dumps(machine, indent=1))
        small = [g for g in machine["gpus"] if g["memory_gb"] < cfg.machine.get("min_gpu_gb", 0)]
        if small:
            print(f"warning: GPUs with less than {cfg.machine['min_gpu_gb']} GB: {small}")
        return

    status = describe(jobs, cfg, state)
    if args.cmd == "status":
        stages = {}
        for j in jobs:
            stages.setdefault(j.stage, Counter())[status[j.name]] += 1
        print(f"{layout.base}  (commit {state.data.get('commit') or 'not pinned yet'})")
        for stage, c in stages.items():
            print(f"  {stage:9} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
        for j in jobs:
            if status[j.name] in ("ready", "gate", "failed"):
                print(f"  {status[j.name]:7} {j.name}" + (f"  — {j.note}" if j.note else ""))
        if status.get("gate/epochs") == "gate":
            print(timing_note(cfg, layout, jobs))
        return

    if args.cmd == "approve":
        gate_job = f"gate/{args.gate}"
        if status.get(gate_job) not in ("gate", "done"):
            sys.exit(f"{args.gate}: its jobs are not finished yet (status: {status.get(gate_job)})")
        if args.gate == "epochs":
            if not args.value or args.value < 1:
                print(timing_note(cfg, layout, jobs))
                sys.exit("approve epochs --value N: N is the epoch count for every run")
        state.approve(args.gate, args.value)
        state.save()
        print(f"approved {args.gate}" + (f" = {args.value}" if args.value else ""))
        return

    if args.cmd == "reset":
        hits = [j.name for j in jobs if any(fnmatch.fnmatch(j.name, pat) for pat in args.patterns)]
        n = sum(state.reset(name) for name in hits)
        state.save()
        print(f"reset {n} done markers ({len(hits)} jobs matched); their outputs stay and they resume when run")
        return

    # run
    only = (lambda name: any(fnmatch.fnmatch(name, pat) for pat in args.only)) if args.only else None
    if args.dry_run:
        for j in jobs:
            if status[j.name] == "done" or (only and not only(j.name)):
                continue
            waits = [d for d in j.deps if status.get(d) != "done"]
            print(f"[{status[j.name]}] {j.name}" + (f"  (waits for {', '.join(waits[:4])}"
                                                     + (f" +{len(waits) - 4}" if len(waits) > 4 else "") + ")"
                                                     if waits else ""))
            if j.cmd:
                print("    " + " ".join(shlex.quote(str(c)) for c in j.cmd))
        return
    git = machine.get("git") or {}
    if git.get("dirty") and not args.allow_dirty:
        sys.exit("the working tree has uncommitted changes: commit them (the runs must be traceable to a commit) or "
                 "pass --allow-dirty")
    message = state.check_commit(git.get("commit"), cfg.raw.get("commit"), args.allow_commit_change)
    if message:
        print(message)
    state.data["machine"] = machine
    state.save()
    small = [g for g in machine["gpus"] if g["memory_gb"] < cfg.machine.get("min_gpu_gb", 0)]
    if small:
        print(f"warning: GPUs with less than {cfg.machine['min_gpu_gb']} GB (batch size stays 4): {small}")
    if not machine["gpus"]:
        print("warning: no CUDA GPU found: GPU jobs would run on the CPU (only for checks)")
    print(f"{layout.base}: GPU slots {slots}, {cfg.machine.get('cpu_jobs', 2)} CPU jobs, "
          f"{cfg.machine.get('net_jobs', 2)} downloads at once")
    result = Runner(jobs, cfg, state, layout, slots, int(cfg.machine.get("cpu_jobs", 2)),
                    int(cfg.machine.get("net_jobs", 2)), float(cfg.machine.get("min_free_gb", 0))).run(only)
    st = result["status"]
    gates = [n for n, s in st.items() if s == "gate"]
    if result["stopped"]:
        print(f"stopped by {result['stopped']}: run again to continue")
    if result["failed"]:
        print("failed: " + ", ".join(result["failed"]) + "  (see logs/; run again to retry, they resume)")
    for g in gates:
        job = next(j for j in jobs if j.name == g)
        print(f"waiting for gate {job.gate}: {job.note}\n  then: python scripts/paper_pipeline.py --root {args.root} "
              f"approve {job.gate}" + (" --value N" if job.gate == "epochs" else ""))
        if job.gate == "epochs":
            print(timing_note(cfg, layout, jobs))
    left = sum(1 for s in st.values() if s != "done")
    print(f"{len(st) - left} of {len(st)} jobs done" + ("; everything is done" if not left else ""))


if __name__ == "__main__":
    main()
