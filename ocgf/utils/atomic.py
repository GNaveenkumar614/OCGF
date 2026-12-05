"""Crash-safe file writes (numpy and the standard library only).

A file is written next to its final name as '<name>.tmp' and renamed into place only once it is complete
(os.replace is atomic on one file system). A run killed midway therefore leaves either the old file, no file, or a
stray '.tmp', never a truncated file under the final name that a resumed run would take for a finished one.
remove_stale_tmp() clears the strays at the start of a resumed step.
"""
from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np

TMP_SUFFIX = ".tmp"


def tmp_path(path) -> Path:
    path = Path(path)
    return path.with_name(path.name + TMP_SUFFIX)


@contextmanager
def atomic_open(path, mode: str = "wb", **kwargs):
    """open() for writing whose result appears under `path` only if the block finishes without an exception."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tmp_path(path)
    try:
        with open(tmp, mode, **kwargs) as f:
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def save_npz(path, compressed: bool = True, **arrays) -> None:
    """np.savez(_compressed) to `path`, atomically. Written through a file object, so numpy adds no '.npz'."""
    with atomic_open(path, "wb") as f:
        (np.savez_compressed if compressed else np.savez)(f, **arrays)


def write_text(path, text: str, encoding: str = "utf-8") -> None:
    with atomic_open(path, "w", encoding=encoding, newline="") as f:
        f.write(text)


def write_json(path, obj, indent: int | None = 1) -> None:
    write_text(path, json.dumps(obj, indent=indent) + "\n")


def remove_stale_tmp(folder) -> int:
    """Delete leftover '*.tmp' files under folder (from a run that was killed); returns how many."""
    folder = Path(folder)
    if not folder.is_dir():
        return 0
    n = 0
    for p in folder.rglob(f"*{TMP_SUFFIX}"):
        if p.is_file():
            p.unlink()
            n += 1
    return n


def npz_ok(path, keys=()) -> bool:
    """True if `path` is a readable .npz holding `keys` (a resumed step keeps such files and redoes the rest)."""
    try:
        with np.load(path) as f:
            return all(k in f.files for k in keys)
    except (OSError, ValueError, EOFError, KeyError):
        return False
    except Exception:                                    # zipfile.BadZipFile and the like
        return False
