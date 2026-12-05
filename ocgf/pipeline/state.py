"""The pipeline's memory: state.json (pinned commit, gate approvals, job history) and one done marker per job.

A job is done when its marker exists and holds the signature of the job's current command (a sha256 of the
command line). Markers are written only after the command exited cleanly and its outputs passed the job's check.
Gates are done when approved (`approve`), or switched off in the config.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path

from ..utils.atomic import write_json
from .layout import Layout


def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def signature(cmd) -> str:
    return hashlib.sha256(json.dumps(cmd, default=str).encode()).hexdigest()


def safe_name(job: str) -> str:
    return job.replace("/", "__").replace("\\", "__").replace(":", "_").replace("+", "_plus_")


class State:
    def __init__(self, layout: Layout):
        self.layout = layout
        self.path = layout.state_dir / "state.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {
            "created_utc": now(), "commit": None, "approved": {}, "jobs": {}, "history": []}

    def save(self) -> None:
        write_json(self.path, self.data)

    # ---- commit pin
    def check_commit(self, commit: str | None, configured: str | None, allow_change: bool = False) -> str | None:
        """Pin the commit on the first run; afterwards refuse another one unless allowed (then record the switch).
        Returns a message for the log, or raises."""
        pinned = configured or self.data.get("commit")
        if commit is None:
            return "warning: git commit unknown (no git?); the runs cannot be traced to code"
        if pinned is None:
            self.data["commit"] = commit
            self.event(f"commit pinned: {commit}")
            return f"commit pinned: {commit}"
        if commit.startswith(pinned) or pinned.startswith(commit):
            return None
        if not allow_change:
            raise SystemExit(f"this pipeline root is pinned to commit {pinned}, but the code is at {commit}. Check out "
                             f"{pinned}, or pass --allow-commit-change to continue with the new code (recorded).")
        self.data["commit"] = commit
        self.event(f"commit changed from {pinned} to {commit} (--allow-commit-change)")
        return f"commit changed from {pinned} to {commit}"

    def event(self, text: str) -> None:
        self.data.setdefault("history", []).append({"utc": now(), "event": text})

    # ---- gates
    def approve(self, gate: str, value=None) -> None:
        self.data.setdefault("approved", {})[gate] = {"utc": now(), "value": value}
        self.event(f"gate {gate} approved" + (f" with value {value}" if value is not None else ""))

    def approved(self, gate: str) -> bool:
        return gate in self.data.get("approved", {})

    def gate_value(self, gate: str):
        return (self.data.get("approved", {}).get(gate) or {}).get("value")

    # ---- jobs
    def marker(self, job: str) -> Path:
        return self.layout.done_dir / f"{safe_name(job)}.json"

    def done(self, job: str, sig: str) -> bool:
        m = self.marker(job)
        if not m.exists():
            return False
        try:
            return json.loads(m.read_text()).get("signature") == sig
        except (OSError, ValueError):
            return False

    def mark_done(self, job: str, sig: str, info: dict) -> None:
        write_json(self.marker(job), {"job": job, "signature": sig, "finished_utc": now(), "commit": self.data.get(
            "commit"), **info})
        self.record(job, status="done")

    def record(self, job: str, **fields) -> None:
        entry = self.data.setdefault("jobs", {}).setdefault(job, {})
        entry.update(fields)

    def reset(self, job: str) -> bool:
        m = self.marker(job)
        if m.exists():
            m.unlink()
            self.record(job, status="reset")
            return True
        return False
