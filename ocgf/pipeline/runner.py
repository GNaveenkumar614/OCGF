"""Runs the job graph: ready jobs start as subprocesses (one per GPU slot, a few CPU and download jobs beside them), each
logging to logs/<job>.log; a job that exits cleanly and passes its output check gets its done marker.

A failed job is reported with the end of its log; jobs that depend on it wait, everything else carries on. The run
ends when nothing more can start: everything done, or the rest waits for a gate, a failed job or disk space. On
SIGINT/SIGTERM the runner forwards SIGTERM to its jobs (training checkpoints and stops after its current step), waits
for them, and leaves; running it again continues every job from its checkpoints.
"""
from __future__ import annotations

import os
import shlex
import signal
import subprocess
import threading
import time
from pathlib import Path

from .config import REPO, PipelineConfig
from .jobs import EPOCHS_PLACEHOLDER, Job
from .layout import Layout
from .machine import free_gb
from .state import State, now, safe_name


def gate_open(job: Job, cfg: PipelineConfig, state: State) -> bool:
    if not cfg.gate_on(job.gate):
        return True
    if job.gate == "epochs" and cfg.training.get("epochs") is not None:
        return True
    return state.approved(job.gate)


def is_done(job: Job, cfg: PipelineConfig, state: State) -> bool:
    return gate_open(job, cfg, state) if job.resource == "gate" else state.done(job.name, job.signature)


def describe(jobs: list[Job], cfg: PipelineConfig, state: State) -> dict[str, str]:
    """Status per job: done, ready, waiting (on unfinished jobs), gate (awaiting approval), failed (last attempt)."""
    done = {j.name for j in jobs if is_done(j, cfg, state)}
    out = {}
    for j in jobs:
        if j.name in done:
            out[j.name] = "done"
        elif all(d in done for d in j.deps):
            last = state.data.get("jobs", {}).get(j.name, {}).get("status")
            out[j.name] = "gate" if j.resource == "gate" else ("failed" if last == "failed" else "ready")
        else:
            out[j.name] = "waiting"
    return out


def tail(path: Path, n: int = 15) -> str:
    try:
        return "".join(Path(path).read_text(errors="replace").splitlines(keepends=True)[-n:])
    except OSError:
        return ""


class Runner:
    def __init__(self, jobs: list[Job], cfg: PipelineConfig, state: State, layout: Layout, gpu_slots: list[str],
                 cpu_slots: int = 2, net_slots: int = 2, min_free_gb: float = 0.0, log=print, poll: float = 2.0):
        self.jobs, self.cfg, self.state, self.layout = jobs, cfg, state, layout
        self.slots = {"gpu": list(gpu_slots), "cpu": cpu_slots, "net": net_slots}
        self.min_free_gb, self.log, self.poll = min_free_gb, log, poll
        self.stop = None

    def _ready(self, done: set, failed: set, running: dict) -> list[Job]:
        out = []
        for j in self.jobs:
            if j.resource == "gate" or j.name in done or j.name in failed or j.name in running:
                continue
            if all(d in done for d in j.deps):
                out.append(j)
        return out

    def _has_slot(self, resource: str, running: dict) -> bool:
        used = sum(1 for r in running.values() if r["resource"] == resource)
        cap = len(self.slots["gpu"]) if resource == "gpu" else self.slots[resource]
        return used < cap

    def _gpu_for(self, running: dict) -> str:
        busy = {r["gpu"] for r in running.values() if r["resource"] == "gpu"}
        return next(g for g in self.slots["gpu"] if g not in busy)

    def _launch(self, job: Job, running: dict) -> None:
        if EPOCHS_PLACEHOLDER in job.cmd:
            raise RuntimeError(f"{job.name}: EPOCHS is not set (approve the epochs gate or set training.epochs)")
        log_path = self.layout.logs / f"{safe_name(job.name)}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONUNBUFFERED="1")
        gpu = None
        if job.resource == "gpu":
            gpu = self._gpu_for(running)
            if gpu:
                env["CUDA_VISIBLE_DEVICES"] = gpu
        f = open(log_path, "a", encoding="utf-8")
        f.write(f"\n===== {now()} start {job.name}" + (f" on GPU {gpu}" if gpu else "") + "\n$ "
                + " ".join(shlex.quote(str(c)) for c in job.cmd) + "\n")
        f.flush()
        proc = subprocess.Popen([str(c) for c in job.cmd], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
        attempts = self.state.data.get("jobs", {}).get(job.name, {}).get("attempts", 0) + 1
        self.state.record(job.name, status="running", started=now(), attempts=attempts, gpu=gpu, log=str(log_path))
        self.state.save()
        running[job.name] = {"proc": proc, "file": f, "resource": job.resource, "gpu": gpu, "job": job,
                             "t0": time.time(), "log": log_path}
        self.log(f"start  {job.name}" + (f" (GPU {gpu})" if gpu else "") + f"  log {log_path}")

    def _finish(self, name: str, info: dict, done: set, failed: set) -> None:
        rc = info["proc"].returncode
        info["file"].write(f"===== {now()} exit {rc}\n")
        info["file"].close()
        job, seconds = info["job"], round(time.time() - info["t0"], 1)
        problem = None if rc != 0 or job.check is None else job.check()
        if rc == 0 and problem is None:
            self.state.mark_done(name, job.signature, {"seconds": seconds, "gpu": info["gpu"],
                                                       "cmd": [str(c) for c in job.cmd]})
            done.add(name)
            self.log(f"done   {name} ({seconds / 60:.1f} min)")
        else:
            status = "interrupted" if self.stop else "failed"
            self.state.record(name, status=status, ended=now(), returncode=rc, problem=problem)
            failed.add(name)
            self.log(f"{status.upper():6} {name} (exit {rc}{'; ' + problem if problem else ''}); end of "
                     f"{info['log']}:\n{tail(info['log'])}")
        self.state.save()

    def _signal(self, signum, frame):
        self.stop = signal.Signals(signum).name

    def run(self, only=None) -> dict:
        """only: a predicate on job names; others are not started (their done state still counts for dependencies)."""
        done = {j.name for j in self.jobs if is_done(j, self.cfg, self.state)}
        failed, running = set(), {}
        handlers = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    handlers[sig] = signal.signal(sig, self._signal)
                except (ValueError, OSError):
                    pass
        try:
            while True:
                if not self.stop:
                    low = self.min_free_gb and free_gb(self.layout.base) < self.min_free_gb
                    if low and not running:
                        self.log(f"stopping: {free_gb(self.layout.base):.0f} GB free under {self.layout.base}, "
                                 f"less than machine.min_free_gb = {self.min_free_gb}")
                        break
                    for job in self._ready(done, failed, running):
                        if low:
                            break
                        if only is not None and not only(job.name):
                            continue
                        if self._has_slot(job.resource, running):
                            self._launch(job, running)
                if not running:
                    break
                time.sleep(self.poll)
                if self.stop:
                    stopped_at = getattr(self, "_stopped_at", None) or time.time()
                    self._stopped_at = stopped_at
                    for info in running.values():
                        if info["proc"].poll() is None:
                            # SIGTERM first (training checkpoints and leaves); a job still alive after 10 min is killed
                            (info["proc"].kill if time.time() - stopped_at > 600 else info["proc"].terminate)()
                for name in [n for n, info in running.items() if info["proc"].poll() is not None]:
                    self._finish(name, running.pop(name), done, failed)
        finally:
            for sig, old in handlers.items():
                signal.signal(sig, old)
        status = describe(self.jobs, self.cfg, self.state)
        return {"done": sorted(done), "failed": sorted(failed), "status": status, "stopped": self.stop}
