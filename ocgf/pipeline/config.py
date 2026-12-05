"""The paper pipeline's config (configs/paper/pipeline_v1.yaml): loading, checking and the run matrix."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
SECTIONS = ("name", "commit", "machine", "data", "teachers", "training", "evaluation", "gates", "outputs", "runs",
            "lanes")
GATES = ("prep_review", "teacher_review", "epochs", "freeze")
ZIP_MODES = ("download", "remote", "auto")


@dataclass(frozen=True)
class RunSpec:
    config: str                 # configs/student/<config>.yaml
    seeds: tuple[int, ...]

    @property
    def path(self) -> Path:
        return REPO / "configs" / "student" / f"{self.config}.yaml"


class PipelineConfig:
    """The YAML as dicts, checked; helpers for the parts the job graph needs."""

    def __init__(self, raw: dict, path: Path | None = None):
        self.raw, self.path = raw, path
        unknown = set(raw) - set(SECTIONS)
        if unknown:
            raise ValueError(f"{path}: unknown sections {sorted(unknown)} (known: {', '.join(SECTIONS)})")
        for s in ("machine", "data", "teachers", "training", "evaluation", "gates", "outputs", "runs"):
            if not isinstance(raw.get(s), dict):
                raise ValueError(f"{path}: section '{s}' missing or not a mapping")
        if self.data["zips"] not in ZIP_MODES:
            raise ValueError(f"data.zips must be one of {ZIP_MODES}, got {self.data['zips']!r}")
        for g in self.raw["gates"]:
            if g not in GATES:
                raise ValueError(f"gates.{g}: unknown gate (known: {', '.join(GATES)})")
        for name, entry in self.raw["runs"].items():
            if not isinstance(entry, dict) or not isinstance(entry.get("enabled"), bool):
                raise ValueError(f"runs.{name}: needs 'enabled: true|false'")
            if not (REPO / "configs" / "student" / f"{name}.yaml").exists():
                raise ValueError(f"runs.{name}: no configs/student/{name}.yaml")
        ev = self.evaluation
        for key in ("e5_runs", "post_hoc", "save_preds"):
            for r in ev.get(key) or []:
                if r not in self.raw["runs"]:
                    raise ValueError(f"evaluation.{key}: {r} is not in the run matrix")
        for key in ("reference", "floor"):
            if ev.get(key) and ev[key] not in self.raw["runs"]:
                raise ValueError(f"evaluation.{key}: {ev[key]} is not in the run matrix")

    @classmethod
    def load(cls, path) -> PipelineConfig:
        path = Path(path)
        return cls(yaml.safe_load(path.read_text()) or {}, path)

    def __getattr__(self, section):
        if section in ("raw", "path"):
            raise AttributeError(section)
        if section in self.raw:
            return self.raw[section]
        raise AttributeError(section)

    @property
    def name(self) -> str:
        return self.raw["name"]

    def repo_path(self, rel) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else REPO / p

    def split(self) -> dict:
        return json.loads(self.repo_path(self.data["split"]).read_text())

    def enabled_runs(self) -> list[RunSpec]:
        """The enabled entries of the run matrix, in file order, with their seeds."""
        default = tuple(int(s) for s in self.training.get("seeds") or [0])
        return [RunSpec(name, tuple(int(s) for s in e.get("seeds", default)))
                for name, e in self.raw["runs"].items() if e["enabled"]]

    def gate_on(self, gate: str) -> bool:
        return bool(self.gates.get(gate, True))

    @property
    def lanes_on(self) -> bool:
        return bool((self.raw.get("lanes") or {}).get("enabled", False))

    def checkpoint_minutes(self) -> float:
        return 10.0 if self.machine.get("preemptible") else float(self.machine.get("checkpoint_minutes") or 0)
