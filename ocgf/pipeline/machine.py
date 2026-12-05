"""What the machine has, detected when the pipeline starts (recorded in state/machine.json and every done marker)."""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

GB = 1e9


def gpus() -> list[dict]:
    """[{index, name, memory_gb}] of the visible CUDA GPUs (none without torch or CUDA)."""
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    out = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        out.append({"index": i, "name": p.name, "memory_gb": round(p.total_memory / GB, 1)})
    return out


def git_state(repo: Path) -> dict:
    """{'commit', 'dirty'} of the repo (None when git is unavailable)."""
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=30,
                                  check=True).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def probe(root: Path, repo: Path) -> dict:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        torch_info = {"torch": torch.__version__, "cuda": torch.version.cuda}
    except ImportError:
        torch_info = {"torch": None, "cuda": None}
    return {"os": platform.platform(), "python": sys.version.split()[0], **torch_info, "gpus": gpus(),
            "cpus": os.cpu_count(), "free_disk_gb": round(shutil.disk_usage(root).free / GB, 1),
            "git": git_state(repo)}


def gpu_slots(setting, detected: list[dict]) -> list[str]:
    """CUDA device ids for the GPU job slots: 'auto' = every detected GPU, or an explicit list. With no GPU at all, one
    slot without a device (jobs then run on the CPU: tests and dry checks only)."""
    if setting in (None, "auto"):
        ids = [str(g["index"]) for g in detected]
    else:
        ids = [str(i) for i in (setting if isinstance(setting, (list, tuple)) else [setting])]
    return ids or [""]


def workers(setting, cpus: int | None, gpu_jobs: int) -> int:
    if setting not in (None, "auto"):
        return int(setting)
    return max(1, min(8, (cpus or 2) // max(gpu_jobs, 1)))


def free_gb(path: Path) -> float:
    return shutil.disk_usage(Path(path)).free / GB
