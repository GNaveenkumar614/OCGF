"""Aggregate evaluations over seeds and compare them (numpy only, deterministic).

An evaluation is one output folder of scripts/evaluate_student.py (notebook 08): metrics.json and frames.jsonl of one
run (config x seed) on one split part under one perturbation ("clean" or an E5 spec).

- summarize(): each headline metric's mean, standard deviation (ddof 1) and range over the seeds of an arm.
- contrast(): a weighted sum of ratio metrics (ffr_pred, ffr_hazard, free-road IoU) of several arms, with a paired
  block-bootstrap interval over frames. Every term is computed on the same frames (those all its evaluations share),
  from the per-frame counts in frames.jsonl (n_false_free, n_pred_free, ...) summed over the arm's seeds. Frames are
  resampled in blocks of consecutive frames of one drive (default 10 frames, 50 m at the 5 m sampling), because
  neighbouring frames see much of the same road; every term gets the same resample, which makes the interval paired.
  Examples: arm - reference (+1 A, -1 B); a drop under a perturbation (+1 A@rings=4, -1 A@clean); whether the gate
  drops more than fixed fusion (+1 A@p, -1 A@clean, -1 B@p, +1 B@clean).
The interval covers frame sampling; the spread over seeds is reported separately by summarize(). FFR@R0.7, AURC and
ECE need per-frame confidence histograms and get the seed spread only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

# ratio metrics recomputable from per-frame counts: name -> (numerator keys, denominator keys)
RATIOS = {
    "ffr_pred": (("false_free",), ("pred_free",)),
    "ffr_hazard": (("false_free",), ("hazard",)),
    "free_iou": (("free_tp",), ("free_tp", "free_fp", "free_fn")),
    "free_recall": (("free_tp",), ("free_tp", "free_fn")),
    "free_precision": (("free_tp",), ("free_tp", "free_fp")),
}


def load_frames(path) -> dict[str, dict]:
    """frames.jsonl -> {fid: row}."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {r["fid"]: r for r in rows}


def headline(m: dict) -> dict:
    """The numbers compared across arms, from an evaluation's metrics.json (None where absent)."""
    met = m.get("metrics", m)
    reg = met.get("regions", {})
    sub = lambda region, *keys: _dig(reg.get(region) or {}, *keys)
    return {
        "ffr_pred": sub("all", "ffr_pred"), "ffr_hazard": sub("all", "ffr_hazard"),
        "free_iou": sub("all", "free_road", "iou"), "free_precision": sub("all", "free_road", "precision"),
        "free_recall": sub("all", "free_road", "recall"),
        "near_ffr_pred": sub("near_object_2m", "ffr_pred"), "near_free_iou": sub("near_object_2m", "free_road", "iou"),
        "ffr_at_r0.6": _dig(met, "ffr_at_recall", "0.6"), "ffr_at_r0.7": _dig(met, "ffr_at_recall", "0.7"),
        "aurc_free": met.get("aurc_free"), "ece": _dig(met, "calibration", "ece"),
        "boundary_f": sub("all", "boundary", "f"),
        "single_sensor_ffr_pred": sub("single_sensor", "ffr_pred"),
        "single_sensor_free_iou": sub("single_sensor", "free_road", "iou"),
        "far_free_recall": sub("d30-55m", "free_road", "recall"),
        "w_C": _dig(m.get("gate") or {}, "mean_w_C"),
    }


def _dig(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def summarize(values) -> dict:
    """mean, std (ddof 1; None for one seed), min, max and n of the values that exist."""
    v = np.array([x for x in values if x is not None], dtype=np.float64)
    if not len(v):
        return {"mean": None, "std": None, "min": None, "max": None, "n": 0}
    return {"mean": round(float(v.mean()), 5), "std": round(float(v.std(ddof=1)), 5) if len(v) > 1 else None,
            "min": round(float(v.min()), 5), "max": round(float(v.max()), 5), "n": int(len(v))}


def drive_of(fid: str) -> str:
    """'kitti360/<sequence>/<frame>' -> '<sequence>' (the whole id when it has no drive part)."""
    parts = fid.split("/")
    return parts[-2] if len(parts) >= 2 else fid


def frame_number(fid: str) -> int:
    return int(fid.split("/")[-1])


def block_ids(fids: list[str], block: int) -> np.ndarray:
    """A block number per frame: consecutive frames of one drive, `block` at a time, in frame order."""
    order = sorted(range(len(fids)), key=lambda i: (drive_of(fids[i]), frame_number(fids[i])))
    ids, current, n, last_drive = np.empty(len(fids), np.int64), -1, 0, None
    for i in order:
        d = drive_of(fids[i])
        if d != last_drive or n == block:
            current, n, last_drive = current + 1, 0, d
        ids[i] = current
        n += 1
    return ids


def _counts(evals: list[dict], fids: list[str], region: str, metric: str) -> np.ndarray:
    """[frames, 2]: numerator and denominator per frame, summed over the evaluations (seeds) of one arm."""
    num_keys, den_keys = RATIOS[metric]
    out = np.zeros((len(fids), 2))
    for frames in evals:
        for i, f in enumerate(fids):
            row = frames[f]
            out[i, 0] += sum(row[f"{region}/n_{k}"] for k in num_keys)
            out[i, 1] += sum(row[f"{region}/n_{k}"] for k in den_keys)
    return out


def _has_counts(row: dict, region: str, metric: str) -> bool:
    num_keys, den_keys = RATIOS[metric]
    return all(f"{region}/n_{k}" in row for k in num_keys + den_keys)


def contrast(terms: list[tuple[float, list[dict]]], region: str = "all", metric: str = "ffr_pred",
             n_boot: int = 2000, block: int = 10, seed: int = 0, level: float = 0.95) -> dict:
    """sum_t w_t * metric(arm_t) with a paired block-bootstrap interval. terms: (weight, [frames dict per seed]),
    each frames dict from load_frames. Uses the frames every evaluation has (with counts for the region)."""
    if metric not in RATIOS:
        raise ValueError(f"{metric}: not a ratio of per-frame counts ({', '.join(RATIOS)})")
    all_evals = [e for _, evals in terms for e in evals]
    if not all_evals:
        raise ValueError("no evaluations")
    common = set.intersection(*(set(e) for e in all_evals))
    fids = sorted(f for f in common if all(_has_counts(e[f], region, metric) for e in all_evals))
    if not fids:
        return {"value": None, "lo": None, "hi": None, "frames": 0, "blocks": 0}
    counts = [(w, _counts(evals, fids, region, metric)) for w, evals in terms]

    def stat(c_num, c_den):
        return np.where(c_den > 0, c_num / np.maximum(c_den, 1e-12), np.nan)

    value = sum(w * stat(c[:, 0].sum(), c[:, 1].sum()) for w, c in counts)
    ids = block_ids(fids, block)
    n_blocks = int(ids.max()) + 1
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    mult = np.stack([np.bincount(d, minlength=n_blocks) for d in draws])            # [n_boot, n_blocks]
    weights = mult[:, ids].astype(np.float64)                                         # [n_boot, frames]
    boot = sum(w * stat(weights @ c[:, 0], weights @ c[:, 1]) for w, c in counts)
    boot = boot[np.isfinite(boot)]
    alpha = (1 - level) / 2
    lo, hi = (np.quantile(boot, [alpha, 1 - alpha]) if len(boot) else (np.nan, np.nan))
    r = lambda x: None if x is None or not np.isfinite(x) else round(float(x), 5)
    return {"value": r(value), "lo": r(lo), "hi": r(hi), "frames": len(fids), "blocks": n_blocks,
            "excludes_zero": bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))}
