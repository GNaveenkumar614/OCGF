"""Progress checkpoints for long per-frame loops (teachers, ground truth): numpy and the standard library only.

A loop over items saves, every so often, how far it got and the small state it needs to continue (rows written so
far, running counts, a feature prototype...) into one .npz, atomically. The file carries a key computed from the
items and the settings; a resumed run uses it only if the key matches, so a checkpoint from other frames or other
settings is never continued by mistake. The loop deletes the file once its outputs are complete.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .atomic import save_npz


def items_key(items, *settings) -> str:
    """sha256 over the items (in order) and any settings (JSON-serialisable)."""
    h = hashlib.sha256()
    for s in settings:
        h.update(json.dumps(s, sort_keys=True, default=str).encode())
        h.update(b"\x00")
    for it in items:
        h.update(str(it).encode())
        h.update(b"\n")
    return h.hexdigest()


def save_progress(path, key: str, state: dict, **arrays) -> None:
    """state: JSON-serialisable (counts, rows, ids done); arrays: numpy arrays (e.g. a prototype vector)."""
    save_npz(path, compressed=False, _meta=np.array(json.dumps({"key": key, "state": state})), **arrays)


def load_progress(path, key: str) -> tuple[dict, dict] | None:
    """(state, arrays) of a checkpoint made for `key`; None if there is none, it is unreadable or for other items."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["_meta"]))
            arrays = {k: f[k] for k in f.files if k != "_meta"}
    except Exception:
        return None
    if meta.get("key") != key:
        return None
    return meta["state"], arrays


def clear_progress(path) -> None:
    path = Path(path)
    if path.exists():
        path.unlink()
