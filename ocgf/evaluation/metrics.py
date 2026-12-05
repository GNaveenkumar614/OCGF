"""Metrics against the evaluation ground truth (numpy only, deterministic). Never against pseudo-labels.

Prediction per frame: the student's probabilities p_road, p_occ, p_unk [nx, ny]. Predicted free road:
    D_free = (p_road >= t) & (p_occ < t) & (p_unk < t),        confidence p_free = p_road (1 - p_occ) (1 - p_unk).
Ground truth (ocgf.evaluation.gt_builder layers):
    free    = free_space(): drivable, unoccupied, no obstacle, labelled, observed by the LiDAR or the camera
    unknown = not labelled, or observed by neither sensor
    hazard  = occupied (any annotated box) | obstacle | unknown
False-free rate, both versions (the headline is chosen before the first E1 run):
    ffr_pred    |D_free & hazard| / |D_free|     when the model says free, how often is it wrong
    ffr_hazard  |D_free & hazard| / |hazard|     how much of the hazard the model calls free
Free road: IoU, precision, recall of D_free against free (and of the road head alone, p_road >= t). Occupancy: p_occ
against occupied | obstacle, on cells with ground truth. Unknown: p_unk against unknown. Per class (box classes of
the ground truth): cells, occupancy recall, share called free. Calibration of p_free against free: ECE and the
reliability bins. Risk-coverage: cells ranked by p_free; at each confidence level, the share of the grid claimed
(coverage), its ffr_pred (risk) and the share of the true free road it finds (free recall). Two summaries compare
models at equal footing, where a plain ffr_pred favours a model that claims little:
    ffr_at_recall  ffr_pred at the confidence level where free recall first reaches 0.5 / 0.6 / 0.7
    aurc_free      area under risk over coverage from 0 to the ground truth's free share, divided by that share (the
                   range a perfect model would claim; beyond it every model only adds walls and unseen cells, which
                   made a full-range AURC about 0.75-0.79 for every E0 model and said nothing)

Boundary (the abstract's "boundary consistency", added 2026-12-04): the edge of predicted free road against the edge of
the ground truth's free road, as a boundary F-score (Csurka et al., BMVC 2013) with a metric tolerance. An edge cell is a
free cell with a 4-neighbour that is not free; the grid border is not an edge. Precision = share of predicted edge cells
within boundary_tol_m of a true edge cell, recall = the reverse. The true edge includes kerbs, object outlines and the
borders of what the sensors observe, so a model that claims free road into a shadow loses boundary precision there too.

Regions: the whole grid, distance bands from the LiDAR, and the near-object band: cells within near_m of a box of
the four object classes (car, large vehicle, pedestrian, cyclist), the box cells included. Buildings, walls and
vegetation are left out of the band: with them, 2 m covers about 80 % of the grid (dev sample) and says nothing about
objects (H1). Added 2026-12-04, for the abstract's dynamic obstacles, partial occlusion and incomplete evidence:
    near_moving / near_static  the near-object band split by KITTI-360's dynamic vs static boxes (the `moving` layer)
    object_shadow              ground the objects hide from the LiDAR or the camera (the `object_shadow` layer)
    single_sensor              cells observed by exactly one sensor (LiDAR xor camera)
The first three need ground truth built from 2026-12-04 on; older ground truth leaves them out. Each region reports the
frames it was computed on. Counts are summed over frames (micro averages); per-frame values go to the caller for
dispersion and failure cases, with each region's counts behind ffr_pred, ffr_hazard and free-road IoU (n_pred_free,
n_false_free, n_hazard, n_free_tp, n_free_fp, n_free_fn), so ocgf.evaluation.aggregate can bootstrap them over frames.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure

from ..datasets.kitti360_labels import ROAD
from ..geometry.bev_grid import BEVGrid
from .gt_builder import OCCUPIED_CLASSES, free_space


@dataclass(frozen=True)
class MetricConfig:
    threshold: float = 0.5
    near_m: float = 2.0
    bands: tuple = ((0.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 55.0))
    drivable: tuple = (ROAD,)            # parking as drivable: still open
    ece_bins: int = 15
    rc_bins: int = 1000
    recall_levels: tuple = (0.5, 0.6, 0.7)
    boundary_tol_m: float = 0.5          # two cells

    def to_dict(self) -> dict:
        d = asdict(self)
        d["bands"], d["drivable"] = [list(b) for b in self.bands], list(self.drivable)
        d["recall_levels"] = list(self.recall_levels)
        return d


OBJECT_CLASSES = (1, 2, 3, 4)                # occupied codes of car, large vehicle, pedestrian, cyclist


def gt_masks(layers: dict, drivable=(ROAD,)) -> dict:
    lidar, cam = layers["observed_lidar"], layers["observed_cam"]
    unknown = ~layers["labelled"] | ~(lidar | cam)
    occupied = (layers["occupied"] > 0) | layers["obstacle"]
    objects = np.isin(layers["occupied"], OBJECT_CLASSES)
    g = {"free": free_space(layers, drivable), "unknown": unknown, "occupied": occupied, "objects": objects,
         "hazard": occupied | unknown, "has_gt": layers["labelled"] & (lidar | cam | occupied),
         "single_sensor": lidar ^ cam}
    if "moving" in layers:
        g["moving_objects"], g["static_objects"] = objects & layers["moving"], objects & ~layers["moving"]
    if "object_shadow" in layers:
        g["object_shadow"] = layers["object_shadow"]
    return g


def _near(grid: BEVGrid, mask: np.ndarray, m: float) -> np.ndarray:
    return distance_transform_edt(~mask, sampling=grid.res) <= m if mask.any() else np.zeros(grid.shape, bool)


def regions(grid: BEVGrid, g: dict, cfg: MetricConfig) -> dict:
    """Region masks of one frame from its ground-truth masks (gt_masks); the regions of later layers only if present."""
    xs, ys = grid.center_grid()
    dist = np.hypot(xs, ys)
    out = {"all": np.ones(grid.shape, bool)}
    for lo, hi in cfg.bands:
        out[f"d{lo:g}-{hi:g}m"] = (dist >= lo) & (dist < hi)
    out[f"near_object_{cfg.near_m:g}m"] = _near(grid, g["objects"], cfg.near_m)
    if "moving_objects" in g:
        out[f"near_moving_{cfg.near_m:g}m"] = _near(grid, g["moving_objects"], cfg.near_m)
        out[f"near_static_{cfg.near_m:g}m"] = _near(grid, g["static_objects"], cfg.near_m)
    if "object_shadow" in g:
        out["object_shadow"] = g["object_shadow"]
    out["single_sensor"] = g["single_sensor"]
    return out


_FOUR = generate_binary_structure(2, 1)
FRAME_COUNTS = ("pred_free", "false_free", "hazard", "free_tp", "free_fp", "free_fn")   # per frame, as n_<count>


def edge(mask: np.ndarray) -> np.ndarray:
    """Cells of mask with a 4-neighbour outside it. The grid border is not an edge: the road runs on past it."""
    return mask & ~binary_erosion(mask, structure=_FOUR, border_value=1)


def _within(edges: np.ndarray, res: float, tol: float) -> np.ndarray:
    """Cells within tol (m) of an edge cell."""
    if not edges.any():
        return np.zeros(edges.shape, bool)
    return distance_transform_edt(~edges, sampling=res) <= tol + 1e-9


def _ratio(a, b):
    return round(float(a) / float(b), 5) if b else None


def _iou(tp, fp, fn):
    return {"iou": _ratio(tp, tp + fp + fn), "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn)}


def _boundary(pred_hit, pred, gt_hit, gt):
    p, r = _ratio(pred_hit, pred), _ratio(gt_hit, gt)
    f = None if p is None or r is None else (round(2 * p * r / (p + r), 5) if p + r else 0.0)
    return {"precision": p, "recall": r, "f": f}


class Evaluator:
    """Add frames one by one (probabilities + ground-truth layers), then read result()."""

    COUNTS = ("cells", "pred_free", "hazard", "false_free", "free_tp", "free_fp", "free_fn", "road_tp", "road_fp",
              "road_fn", "occ_tp", "occ_fp", "occ_fn", "unk_tp", "unk_fp", "unk_fn",
              "edge_pred", "edge_pred_hit", "edge_gt", "edge_gt_hit")

    def __init__(self, grid: BEVGrid = BEVGrid(), cfg: MetricConfig = MetricConfig()):
        self.grid, self.cfg = grid, cfg
        self.counts: dict[str, dict[str, int]] = {}
        self.region_frames: dict[str, int] = {}
        self.classes = {name: {"cells": 0, "occ_hit": 0, "called_free": 0} for name in OCCUPIED_CLASSES[1:]}
        self.cal = np.zeros((3, cfg.ece_bins))                    # count, sum of confidence, sum of free
        self.rc = np.zeros((3, cfg.rc_bins))                      # cells per confidence bin: all, hazard, free
        self.frames = 0

    def add(self, probs: dict, layers: dict) -> dict:
        t = self.cfg.threshold
        g = gt_masks(layers, self.cfg.drivable)
        pred_free = (probs["road"] >= t) & (probs["occ"] < t) & (probs["unk"] < t)
        road, occ, unk = probs["road"] >= t, probs["occ"] >= t, probs["unk"] >= t
        e_pred, e_gt = edge(pred_free), edge(g["free"])
        tol = self.cfg.boundary_tol_m
        e_pred_hit, e_gt_hit = e_pred & _within(e_gt, self.grid.res, tol), e_gt & _within(e_pred, self.grid.res, tol)
        frame = {}
        for name, region in regions(self.grid, g, self.cfg).items():
            r, h = region, g["has_gt"] & region
            c = {"cells": r.sum(), "pred_free": (pred_free & r).sum(), "hazard": (g["hazard"] & r).sum(),
                 "false_free": (pred_free & g["hazard"] & r).sum(),
                 "free_tp": (pred_free & g["free"] & r).sum(), "free_fp": (pred_free & ~g["free"] & r).sum(),
                 "free_fn": (~pred_free & g["free"] & r).sum(),
                 "road_tp": (road & g["free"] & r).sum(), "road_fp": (road & ~g["free"] & r).sum(),
                 "road_fn": (~road & g["free"] & r).sum(),
                 "occ_tp": (occ & g["occupied"] & h).sum(), "occ_fp": (occ & ~g["occupied"] & h).sum(),
                 "occ_fn": (~occ & g["occupied"] & h).sum(),
                 "unk_tp": (unk & g["unknown"] & r).sum(), "unk_fp": (unk & ~g["unknown"] & r).sum(),
                 "unk_fn": (~unk & g["unknown"] & r).sum(),
                 "edge_pred": (e_pred & r).sum(), "edge_pred_hit": (e_pred_hit & r).sum(),
                 "edge_gt": (e_gt & r).sum(), "edge_gt_hit": (e_gt_hit & r).sum()}
            acc = self.counts.setdefault(name, dict.fromkeys(self.COUNTS, 0))
            for k, v in c.items():
                acc[k] += int(v)
            self.region_frames[name] = self.region_frames.get(name, 0) + 1
            frame[name] = {"ffr_pred": _ratio(c["false_free"], c["pred_free"]),
                           "ffr_hazard": _ratio(c["false_free"], c["hazard"]),
                           "free_iou": _ratio(c["free_tp"], c["free_tp"] + c["free_fp"] + c["free_fn"]),
                           "boundary_f": _boundary(c["edge_pred_hit"], c["edge_pred"], c["edge_gt_hit"],
                                                   c["edge_gt"])["f"],
                           **{f"n_{k}": int(c[k]) for k in FRAME_COUNTS}}
        for k, name in enumerate(OCCUPIED_CLASSES[1:], start=1):
            cells = layers["occupied"] == k
            self.classes[name]["cells"] += int(cells.sum())
            self.classes[name]["occ_hit"] += int((occ & cells).sum())
            self.classes[name]["called_free"] += int((pred_free & cells).sum())

        conf = probs["road"] * (1 - probs["occ"]) * (1 - probs["unk"])
        b = np.clip((conf * self.cfg.ece_bins).astype(int), 0, self.cfg.ece_bins - 1).ravel()
        self.cal[0] += np.bincount(b, minlength=self.cfg.ece_bins)
        self.cal[1] += np.bincount(b, weights=conf.ravel(), minlength=self.cfg.ece_bins)
        self.cal[2] += np.bincount(b, weights=g["free"].ravel().astype(float), minlength=self.cfg.ece_bins)
        rb = np.clip((conf * self.cfg.rc_bins).astype(int), 0, self.cfg.rc_bins - 1).ravel()
        self.rc[0] += np.bincount(rb, minlength=self.cfg.rc_bins)
        self.rc[1] += np.bincount(rb, weights=g["hazard"].ravel().astype(float), minlength=self.cfg.rc_bins)
        self.rc[2] += np.bincount(rb, weights=g["free"].ravel().astype(float), minlength=self.cfg.rc_bins)
        self.frames += 1
        return frame

    def result(self) -> dict:
        out = {"frames": self.frames, "config": self.cfg.to_dict(), "regions": {}}
        for name, c in self.counts.items():
            out["regions"][name] = {
                "frames": self.region_frames[name], "cells": c["cells"],
                "pred_free_share": _ratio(c["pred_free"], c["cells"]),
                "ffr_pred": _ratio(c["false_free"], c["pred_free"]), "ffr_hazard": _ratio(c["false_free"], c["hazard"]),
                "free_road": _iou(c["free_tp"], c["free_fp"], c["free_fn"]),
                "road_head": _iou(c["road_tp"], c["road_fp"], c["road_fn"]),
                "occupancy": _iou(c["occ_tp"], c["occ_fp"], c["occ_fn"]),
                "unknown": _iou(c["unk_tp"], c["unk_fp"], c["unk_fn"]),
                "boundary": _boundary(c["edge_pred_hit"], c["edge_pred"], c["edge_gt_hit"], c["edge_gt"])}
        out["classes"] = {name: {"cells": v["cells"], "occupancy_recall": _ratio(v["occ_hit"], v["cells"]),
                                 "called_free": _ratio(v["called_free"], v["cells"])}
                          for name, v in self.classes.items()}
        n, s_conf, s_free = self.cal
        out["calibration"] = {"ece": round(float(np.sum(np.abs(s_conf - s_free)) / max(n.sum(), 1)), 5),
                              "bins": [{"count": int(n[k]), "confidence": _ratio(s_conf[k], n[k]),
                                        "free_rate": _ratio(s_free[k], n[k])} for k in range(len(n))]}
        cells, hazard, free = (self.rc[i][::-1].cumsum() for i in range(3))   # from the most confident bin down
        total, total_free = max(self.rc[0].sum(), 1), max(self.rc[2].sum(), 1)
        coverage, recall = cells / total, free / total_free
        risk = np.where(cells > 0, hazard / np.maximum(cells, 1), 0.0)
        step = max(1, self.cfg.rc_bins // 100)                     # report 100 points of the finer curve
        out["risk_coverage"] = [{"min_confidence": round(1 - (k + 1) / self.cfg.rc_bins, 4),
                                 "coverage": round(float(coverage[k]), 5), "ffr_pred": _ratio(hazard[k], cells[k]),
                                 "free_recall": round(float(recall[k]), 5)}
                                for k in range(step - 1, self.cfg.rc_bins, step)]
        out["ffr_at_recall"] = {}
        for r in self.cfg.recall_levels:
            k = int(np.searchsorted(recall, r))                    # the first level reaching the recall
            out["ffr_at_recall"][f"{r:g}"] = _ratio(hazard[k], cells[k]) if k < len(recall) else None
        share = self.rc[2].sum() / total                           # the ground truth's free share of the grid
        if share > 0:
            cov = np.concatenate([[0.0], coverage])
            rsk = np.concatenate([[risk[0]], risk])
            upto = np.minimum(cov, share)
            out["aurc_free"] = round(float(np.sum(np.diff(upto) * rsk[1:]) / share), 5)
        else:
            out["aurc_free"] = None
        return out
