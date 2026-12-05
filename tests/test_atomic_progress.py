"""Crash-safe writes and progress checkpoints: a killed write never leaves a file under the final name, and a
checkpoint is only continued by the loop it was made for."""
import numpy as np
import pytest

from ocgf.utils.atomic import atomic_open, npz_ok, remove_stale_tmp, save_npz, tmp_path, write_json
from ocgf.utils.progress import clear_progress, items_key, load_progress, save_progress


def test_a_write_that_fails_leaves_neither_a_file_nor_a_tmp(tmp_path):
    target = tmp_path / "a" / "x.npz"
    with pytest.raises(RuntimeError):
        with atomic_open(target) as f:
            f.write(b"half")
            raise RuntimeError("killed")
    assert not target.exists() and not tmp_path_exists(target)
    save_npz(target, road=np.ones(3, np.float16))
    assert npz_ok(target, ["road"]) and not npz_ok(target, ["occ"]) and target.suffix == ".npz"
    (tmp_path / "a" / "y.npz").write_bytes(b"truncated")
    assert not npz_ok(tmp_path / "a" / "y.npz")
    tmp_path_of = tmp_path / "a" / "z.npz.tmp"
    tmp_path_of.write_bytes(b"left by a killed run")
    assert remove_stale_tmp(tmp_path / "a") == 1 and not tmp_path_of.exists()


def tmp_path_exists(path):
    return tmp_path(path).exists()


def test_progress_is_continued_only_for_the_same_items_and_settings(tmp_path):
    p = tmp_path / "_progress.npz"
    key = items_key([1, 2, 3], "drive", {"camera": "vitg"})
    save_progress(p, key, {"done": 2, "rows": [{"fid": "a"}]}, prototype=np.arange(4, dtype=np.float32))
    state, arrays = load_progress(p, key)
    assert state == {"done": 2, "rows": [{"fid": "a"}]} and arrays["prototype"].tolist() == [0, 1, 2, 3]
    assert load_progress(p, items_key([1, 2, 4], "drive", {"camera": "vitg"})) is None      # other frames
    assert load_progress(p, items_key([1, 2, 3], "drive", {"camera": "none"})) is None      # other settings
    p.write_bytes(b"corrupt")
    assert load_progress(p, key) is None
    clear_progress(p)
    assert not p.exists() and load_progress(p, key) is None
    write_json(tmp_path / "m.json", {"a": 1})
    assert (tmp_path / "m.json").read_text().strip().startswith("{")
