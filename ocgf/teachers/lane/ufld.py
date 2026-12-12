# Adapted from Ultra-Fast-Lane-Detection-v2 (https://github.com/cfzd/Ultra-Fast-Lane-Detection-v2, commit c903880):
# demo.py and evaluation/eval_wrapper.py. Copyright (c) 2022 zequn qin. MIT licence, see
# LICENSE-Ultra-Fast-Lane-Detection-v2 in this folder. Changes (OCGF): existence scores per line, numpy's least squares
# in the curve fit, padding to the training aspect ratio, a CPU path.
"""UFLD v2 lane lines from a camera image: the camera side of lane teacher v2 (scripts/run_lane_camera.py) and of the
lane-model check (scripts/lane_model_check.py). Offline only: torch is imported inside the functions that need it.

The network is the authors' own code, imported from a clone of their repository at run time (never vendored); only
the decoding is adapted here. CULane weights give up to 4 lines (the two ego-lane lines from the row anchors, the two
outer ones from the column anchors); CurveLanes weights up to 10, each from its row and column anchors joined by a
quadratic fit. Each line comes with an existence score: the mean probability, from the model's existence head, of the
anchors it was decoded from. The score is uncalibrated (there are no lane labels on our data) and at least 0.5 by
construction, because an anchor counts only where the head says the lane is there.
"""
from __future__ import annotations

import sys
import types
import warnings
from pathlib import Path

import numpy as np

UFLD_DATASETS = {"CULane": {"aspect": 590 / 1640, "rows": (0.42, 1.0), "module": "model.model_culane"},
                 "CurveLanes": {"aspect": 1440 / 2560, "rows": (0.4, 1.0), "module": "model.model_curvelanes"}}


def pad_to_aspect(height: int, width: int, aspect: float) -> int:
    """Rows of padding on top that give the image the aspect ratio height / width (0 if it is already tall enough)."""
    return max(int(round(width * aspect)) - height, 0)


def _lane_points(loc, valid, max_idx, anchors, width, height, rows: bool, local_width: int = 1) -> list:
    """One lane's points from one anchor family. loc [grid, anchors] logits, valid and max_idx [anchors]. Row anchors:
    the grid runs across the image width; column anchors: down its height."""
    import torch
    num_grid, pts = loc.shape[0], []
    for k in range(loc.shape[1]):
        if valid[k]:
            idx = torch.arange(max(0, int(max_idx[k]) - local_width), min(num_grid - 1, int(max_idx[k]) + local_width) + 1)
            pos = float((loc[idx, k].softmax(0) * idx.float()).sum() + 0.5) / (num_grid - 1)
            pts.append((pos * width, float(anchors[k]) * height) if rows else (float(anchors[k]) * width, pos * height))
    return pts


def _heads(pred):
    """argmax positions, validity, logits and existence probabilities of both anchor families (on the CPU)."""
    out = {}
    for fam in ("row", "col"):
        loc, exist = pred[f"loc_{fam}"].cpu(), pred[f"exist_{fam}"].cpu()
        out[fam] = (loc.argmax(1), exist.argmax(1), loc, exist.softmax(1)[0, 1])
    return out


def decode_culane(pred, row_anchor, col_anchor, local_width=1, width=1640, height=590) -> list:
    """CULane: [(points, score)] in image pixels (demo.py's pred2coords)."""
    h = _heads(pred)
    num_cls_row, num_cls_col = pred["loc_row"].shape[2], pred["loc_col"].shape[2]
    out = []
    for fam, lanes, anchors, need in (("row", (1, 2), row_anchor, num_cls_row / 2),
                                      ("col", (0, 3), col_anchor, num_cls_col / 4)):
        max_i, valid, loc, prob = h[fam]
        for i in lanes:
            v = valid[0, :, i]
            if v.sum() > need:
                pts = _lane_points(loc[0, :, :, i], v, max_i[0, :, i], anchors, width, height, fam == "row",
                                   local_width)
                out.append((pts, float(prob[:, i][v.bool()].mean())))
    return out


def pred2coords(pred, row_anchor, col_anchor, local_width=1, width=1640, height=590):
    """CULane lane points in image pixels (demo.py)."""
    return [p for p, _ in decode_culane(pred, row_anchor, col_anchor, local_width, width, height)]


def fit_lane(points, n_x: int = 36, n_y: int = 41) -> list:
    """UFLD v2's revise_lines_curve_combine: a quadratic y(x) or x(y), whichever fits the points better, resampled
    (numpy's least squares instead of the original's leastsq from a random start: the same fit)."""
    p = np.asarray(points, np.float64)
    x, y = p[:, 0], p[:, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = np.polyfit(x, y, 2)
        b = np.polyfit(y, x, 2)
    err_y, err_x = np.mean((np.polyval(a, x) - y) ** 2), np.mean((np.polyval(b, y) - x) ** 2)
    if err_x > err_y:
        xs = np.linspace(x.min(), x.max(), n_x)
        ys = np.polyval(a, xs)
    else:
        ys = np.linspace(y.min(), y.max(), n_y)
        xs = np.polyval(b, ys)
    return list(zip(xs.tolist(), ys.tolist()))


def decode_curvelanes(pred, row_anchor, col_anchor, width, height, local_width=1) -> list:
    """CurveLanes (eval_wrapper.py): [(points, score)], every lane from its row anchors and its column anchors, each
    family kept where more than a quarter of its anchors see the lane, the points joined by fit_lane."""
    h = _heads(pred)
    num_cls_row, num_lanes = pred["loc_row"].shape[2], pred["loc_row"].shape[3]
    num_cls_col = pred["loc_col"].shape[2]
    out = []
    for i in range(num_lanes):
        pts, probs = [], []
        for fam, anchors, need in (("row", row_anchor, num_cls_row / 4), ("col", col_anchor, num_cls_col / 4)):
            max_i, valid, loc, prob = h[fam]
            v = valid[0, :, i]
            if v.sum() > need:
                pts += _lane_points(loc[0, :, :, i], v, max_i[0, :, i], anchors, width, height, fam == "row",
                                    local_width)
                probs.append(prob[:, i][v.bool()])
        if len(pts) >= 3:
            import torch
            out.append((fit_lane(pts), float(torch.cat(probs).mean())))
    return out


def pred2coords_curvelanes(pred, row_anchor, col_anchor, width, height, local_width=1):
    """CurveLanes lane points in image pixels."""
    return [p for p, _ in decode_curvelanes(pred, row_anchor, col_anchor, width, height, local_width)]


class LaneDetector:
    """A UFLD v2 model from a clone of its repository (repo), a checkpoint (weights) and the repo's config name (e.g.
    "curvelanes_res34"). detect(image) gives (lines, scores); calling it gives the lines only."""

    def __init__(self, repo: Path, weights: Path, config: str, device: str):
        import importlib
        import torch
        import torchvision.transforms as T
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        # the repo's utils.common imports its DALI training loader; inference does not need it
        sys.modules.setdefault("data.dali_data", types.SimpleNamespace(TrainCollect=None))
        from utils.config import Config
        cfg = Config.fromfile(str(Path(repo) / "configs" / f"{config}.py"))
        spec = UFLD_DATASETS.get(cfg.dataset)
        if spec is None:
            raise SystemExit(f"{config}: only {sorted(UFLD_DATASETS)} configs are wired here (got {cfg.dataset})")
        cfg.row_anchor, cfg.col_anchor = np.linspace(*spec["rows"], cfg.num_row), np.linspace(0, 1, cfg.num_col)
        module = importlib.import_module(spec["module"])
        if device == "cuda":
            model = module.get_model(cfg)                         # the repo's get_model moves the model to CUDA
        else:
            cuda = torch.nn.Module.cuda
            torch.nn.Module.cuda = lambda self, *a, **k: self      # keep it on the CPU
            try:
                model = module.get_model(cfg)
            finally:
                torch.nn.Module.cuda = cuda
        state = torch.load(weights, map_location="cpu")
        state = state.get("model", state)
        model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
        self.model, self.cfg, self.torch, self.device = model.to(device).eval(), cfg, torch, device
        self.dataset, self.config = cfg.dataset, config
        self.aspect = spec["aspect"]
        self.decode = decode_culane if cfg.dataset == "CULane" else decode_curvelanes
        self.transform = T.Compose([T.Resize((int(cfg.train_height / cfg.crop_ratio), cfg.train_width)), T.ToTensor(),
                                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def detect(self, image: np.ndarray) -> tuple[list, list]:
        """(lines as lists of (x, y) in the original image's pixels, their existence scores)."""
        from PIL import Image
        h, w = image.shape[:2]
        pad = pad_to_aspect(h, w, self.aspect)
        padded = np.concatenate([np.zeros((pad, w, 3), image.dtype), image]) if pad else image
        x = self.transform(Image.fromarray(padded))[:, -self.cfg.train_height:, :][None].to(self.device)
        with self.torch.no_grad():
            pred = self.model(x)
        decoded = self.decode(pred, self.cfg.row_anchor, self.cfg.col_anchor, width=w, height=h + pad)
        lines, scores = [], []
        for pts, score in decoded:
            pts = [(px, py - pad) for px, py in pts if py - pad >= 0 and -0.5 <= px < w - 0.5]
            if len(pts) >= 2:
                lines.append(pts)
                scores.append(score)
        return lines, scores

    def __call__(self, image: np.ndarray) -> list:
        return self.detect(image)[0]
