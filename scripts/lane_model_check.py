"""Zero-shot check of two pretrained image lane models on KITTI raw frames, next to the LiDAR lane teacher (v1).

    python scripts/lane_model_check.py --kitti-raw /kaggle/input --sequence 2011_10_03_drive_0042_sync --frames 40 \
        --lane-labels /kaggle/input --ufld-repo /kaggle/temp/ufldv2 --ufld-weights /kaggle/temp/culane_res34.pth \
        --out /kaggle/working/lane_model_check

A check, not a teacher (branch lanes/v2-camera-teacher, approach B decided 2026-12-09): nothing here enters training.
  mask2former  facebook/mask2former-swin-large-mapillary-vistas-semantic (Hugging Face transformers), trained on
               Mapillary Vistas: a per-pixel lane-marking score, the share of the evidence for the classes
               "Lane Marking - General" and "Lane Marking - Crosswalk" (looked up by name in the model's labels)
  ufldv2       Ultra-Fast-Lane-Detection-v2 (cfzd, MIT), CULane weights: up to 4 lane lines as image points. The image
               is padded at the top to CULane's aspect ratio before the model's resize and bottom crop, so the road
               keeps its shape; pred2coords below is adapted from the repo's demo.py (MIT licence, (c) its authors)
  teacher      the LiDAR lane teacher's paint map (notebook 10 output), for comparison
Per frame <out>/frames/<frame>.png shows the three side by side. summary.json gives, per distance band (rows of a
flat road at the nominal LiDAR height), the share of image rows where each model finds paint, and the teacher's
labelled share (paint, no paint, ignored) of the lane grid: the label-coverage check behind approach B.
Either model can be switched off (--no-mask2former, no --ufld-repo).
"""
import argparse
import json
import sys
import types
from pathlib import Path

import numpy as np

from ocgf.datasets.lane_inputs import LANE_GRID, read_lane_targets
from ocgf.geometry.projection import project

M2F_NAME = "facebook/mask2former-swin-large-mapillary-vistas-semantic"
M2F_CLASSES = ("Lane Marking - General", "Lane Marking - Crosswalk")
BANDS = ((5.0, 10.0), (10.0, 20.0), (20.0, 30.0), (30.0, 50.0))
GROUND_Z = -1.73                         # nominal ground in the LiDAR frame (the student's calibrated plane)
CULANE_ASPECT = 590 / 1640               # height / width of CULane images
LANE_COLORS = ((1.0, 0.85, 0.0), (0.0, 0.8, 1.0), (1.0, 0.3, 0.8), (0.4, 1.0, 0.3))


# ---------------------------------------------------------------- geometry helpers (numpy; unit-tested)

def pick_frames(frames, n: int) -> list[int]:
    """n frames evenly spread over the given ones (all of them when n is larger)."""
    frames = np.asarray(sorted(int(f) for f in frames))
    if n >= len(frames):
        return frames.tolist()
    return frames[np.linspace(0, len(frames) - 1, n).round().astype(int)].tolist()


def band_rows(camera, height: int, bands=BANDS, z: float = GROUND_Z) -> list[tuple[int, int]]:
    """Image rows [top, bottom) where a flat road at height z lies within each distance band ahead (x, LiDAR frame)."""
    out = []
    for lo, hi in bands:
        uv, depth, _ = project(np.array([[lo, 0.0, z], [hi, 0.0, z]]), camera)
        if not (depth > 0).all():                                  # behind the camera: no rows
            out.append((0, 0))
            continue
        bottom, top = int(np.clip(np.ceil(uv[0, 1]), 0, height)), int(np.clip(np.floor(uv[1, 1]), 0, height))
        out.append((top, bottom))
    return out


def pad_for_culane(height: int, width: int) -> int:
    """Rows of padding on top that give the image CULane's aspect ratio (0 if it is already tall enough)."""
    return max(int(round(width * CULANE_ASPECT)) - height, 0)


def teacher_coverage(paint: np.ndarray, bands=BANDS) -> dict:
    """Per distance band of the lane grid: share of cells labelled paint (>= 0.5), no paint, ignored (NaN)."""
    xs, _ = LANE_GRID.center_grid()
    out = {}
    for lo, hi in bands:
        cells = paint[(xs >= lo) & (xs < hi)]
        n = max(cells.size, 1)
        finite = np.isfinite(cells)
        out[f"{lo:g}-{hi:g}m"] = {"paint": round(float((finite & (np.nan_to_num(cells) >= 0.5)).sum() / n), 4),
                                  "no_paint": round(float((finite & (np.nan_to_num(cells) < 0.5)).sum() / n), 4),
                                  "ignored": round(float((~finite).sum() / n), 4)}
    return out


def row_coverage(mask: np.ndarray, rows) -> dict:
    """Per band: share of image rows in which the mask has at least one marking pixel."""
    out = {}
    for (lo, hi), (top, bottom) in zip(BANDS, rows):
        band = mask[top:bottom]
        out[f"{lo:g}-{hi:g}m"] = round(float(band.any(axis=1).mean()), 4) if len(band) else None
    return out


def lanes_mask(lanes, shape) -> np.ndarray:
    """Rows hit by any lane point (for row coverage of a line detector)."""
    m = np.zeros(shape, dtype=bool)
    for lane in lanes:
        for x, y in lane:
            if 0 <= y < shape[0] and 0 <= x < shape[1]:
                m[int(y), int(x)] = True
    return m


# ---------------------------------------------------------------- Mask2Former (Mapillary Vistas)

class MarkingSegmenter:
    def __init__(self, device: str, scale: float = 2.0, name: str = M2F_NAME):
        import torch
        from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation
        self.torch, self.device, self.scale = torch, device, scale
        self.processor = AutoImageProcessor.from_pretrained(name)
        self.model = Mask2FormerForUniversalSegmentation.from_pretrained(name).to(device).eval()
        labels = self.model.config.id2label
        self.class_ids = [int(i) for i, v in labels.items() if v in M2F_CLASSES]
        if len(self.class_ids) != len(M2F_CLASSES):
            raise SystemExit(f"{name}: lane-marking classes {M2F_CLASSES} not all found in its labels")

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """float32 [H, W] in [0, 1]: the share of the per-pixel class evidence that is lane marking."""
        torch, F = self.torch, self.torch.nn.functional
        h, w = image.shape[:2]
        hs, ws = int(round(h * self.scale)), int(round(w * self.scale))
        x = torch.from_numpy(image).permute(2, 0, 1)[None].float()
        x = F.interpolate(x, size=(hs, ws), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        inputs = self.processor(images=x.clamp(0, 255).byte().numpy(), do_resize=False, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.device == "cuda"):
            out = self.model(pixel_values=pixel_values)
        cls = out.class_queries_logits.float().softmax(-1)[..., :-1]            # [1, Q, C], no "no object"
        masks = out.masks_queries_logits.float().sigmoid()                     # [1, Q, h/4, w/4]
        seg = torch.einsum("bqc,bqhw->bchw", cls, masks)                       # [1, C, h/4, w/4]
        score = seg[:, self.class_ids].sum(1, keepdim=True) / seg.sum(1, keepdim=True).clamp(min=1e-6)
        hp, wp = pixel_values.shape[-2:]                                       # padded input size
        score = F.interpolate(score, size=(hp, wp), mode="bilinear", align_corners=False)[..., :hs, :ws]
        score = F.interpolate(score, size=(h, w), mode="bilinear", align_corners=False)
        return score[0, 0].clamp(0, 1).cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------- UFLD v2 (CULane weights)

def pred2coords(pred, row_anchor, col_anchor, local_width=1, width=1640, height=590):
    """Lane points in image pixels from UFLD v2's row/column-anchor outputs (adapted from its demo.py, MIT)."""
    import torch
    _, num_grid_row, num_cls_row, _ = pred["loc_row"].shape
    _, num_grid_col, num_cls_col, _ = pred["loc_col"].shape
    max_row, valid_row = pred["loc_row"].argmax(1).cpu(), pred["exist_row"].argmax(1).cpu()
    max_col, valid_col = pred["loc_col"].argmax(1).cpu(), pred["exist_col"].argmax(1).cpu()
    loc_row, loc_col = pred["loc_row"].cpu(), pred["loc_col"].cpu()
    coords = []
    for i in (1, 2):                                                           # the two ego-lane lines: row anchors
        if valid_row[0, :, i].sum() > num_cls_row / 2:
            lane = []
            for k in range(valid_row.shape[1]):
                if valid_row[0, k, i]:
                    idx = torch.arange(max(0, int(max_row[0, k, i]) - local_width),
                                       min(num_grid_row - 1, int(max_row[0, k, i]) + local_width) + 1)
                    x = (loc_row[0, idx, k, i].softmax(0) * idx.float()).sum() + 0.5
                    lane.append((float(x) / (num_grid_row - 1) * width, float(row_anchor[k]) * height))
            coords.append(lane)
    for i in (0, 3):                                                           # the outer lines: column anchors
        if valid_col[0, :, i].sum() > num_cls_col / 4:
            lane = []
            for k in range(valid_col.shape[1]):
                if valid_col[0, k, i]:
                    idx = torch.arange(max(0, int(max_col[0, k, i]) - local_width),
                                       min(num_grid_col - 1, int(max_col[0, k, i]) + local_width) + 1)
                    y = (loc_col[0, idx, k, i].softmax(0) * idx.float()).sum() + 0.5
                    lane.append((float(col_anchor[k]) * width, float(y) / (num_grid_col - 1) * height))
            coords.append(lane)
    return coords


class LaneDetector:
    def __init__(self, repo: Path, weights: Path, config: str, device: str):
        import torch
        import torchvision.transforms as T
        sys.path.insert(0, str(repo))
        # the repo's utils.common imports its DALI training loader; inference does not need it
        sys.modules.setdefault("data.dali_data", types.SimpleNamespace(TrainCollect=None))
        from utils.config import Config
        cfg = Config.fromfile(str(repo / "configs" / f"{config}.py"))
        if cfg.dataset != "CULane":
            raise SystemExit(f"{config}: only CULane configs are wired here (got {cfg.dataset})")
        cfg.row_anchor, cfg.col_anchor = np.linspace(0.42, 1, cfg.num_row), np.linspace(0, 1, cfg.num_col)
        import importlib
        model = importlib.import_module("model.model_culane").get_model(cfg)           # moves itself to CUDA
        state = torch.load(weights, map_location="cpu")
        state = state.get("model", state)
        model.load_state_dict({k[7:] if k.startswith("module.") else k: v for k, v in state.items()}, strict=False)
        self.model, self.cfg, self.torch, self.device = model.eval(), cfg, torch, device
        self.transform = T.Compose([T.Resize((int(cfg.train_height / cfg.crop_ratio), cfg.train_width)), T.ToTensor(),
                                    T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def __call__(self, image: np.ndarray) -> list:
        """Lane lines as lists of (x, y) in the original image's pixels."""
        from PIL import Image
        h, w = image.shape[:2]
        pad = pad_for_culane(h, w)
        padded = np.concatenate([np.zeros((pad, w, 3), image.dtype), image]) if pad else image
        x = self.transform(Image.fromarray(padded))[:, -self.cfg.train_height:, :][None].to(self.device)
        with self.torch.no_grad():
            pred = self.model(x)
        lanes = pred2coords(pred, self.cfg.row_anchor, self.cfg.col_anchor, width=w, height=h + pad)
        return [[(px, py - pad) for px, py in lane if py - pad >= 0] for lane in lanes]


# ---------------------------------------------------------------- figure

def draw(path, title, image, score, lanes, paint, threshold):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(16, 4.6))
    a1 = fig.add_axes([0.005, 0.05, 0.395, 0.85])
    a2 = fig.add_axes([0.405, 0.05, 0.395, 0.85])
    a3 = fig.add_axes([0.82, 0.05, 0.17, 0.85])
    for ax in (a1, a2):
        ax.imshow(image)
        ax.axis("off")
    if score is not None:
        overlay = np.zeros(score.shape + (4,))
        overlay[..., 0], overlay[..., 1] = 1.0, 0.85
        overlay[..., 3] = np.where(score >= threshold, 0.85, 0.0)
        a1.imshow(overlay)
        a1.set_title(f"Mask2Former-Vistas lane marking (score >= {threshold})", fontsize=9)
    else:
        a1.set_title("Mask2Former: off", fontsize=9)
    for k, lane in enumerate(lanes or []):
        if lane:
            xy = np.array(lane)
            a2.plot(xy[:, 0], xy[:, 1], "o-", ms=2.5, lw=1.5, color=LANE_COLORS[k % len(LANE_COLORS)])
    a2.set_xlim(0, image.shape[1])
    a2.set_ylim(image.shape[0], 0)
    a2.set_title("UFLD v2 (CULane) lane lines" if lanes is not None else "UFLD v2: off", fontsize=9)
    if paint is not None:
        img = np.full(paint.shape + (3,), 0.55)                                # ignored: grey
        finite = np.isfinite(paint)
        img[finite] = 0.15                                                     # no paint: dark
        img[finite & (np.nan_to_num(paint) >= 0.5)] = (1.0, 0.85, 0.0)         # paint: yellow
        ext = [LANE_GRID.y_max, LANE_GRID.y_min, LANE_GRID.x_min, LANE_GRID.x_max]
        a3.imshow(LANE_GRID.to_display(np.moveaxis(img, -1, 0)).transpose(1, 2, 0), extent=ext, aspect="auto",
                  interpolation="nearest")
        a3.set_title("LiDAR teacher v1 paint (BEV)\nyellow paint, dark none, grey ignored", fontsize=8)
        a3.set_xlabel("y (m)", fontsize=7)
        a3.set_ylabel("x (m)", fontsize=7)
        a3.tick_params(labelsize=6)
    else:
        a3.axis("off")
        a3.set_title("no teacher labels attached", fontsize=8)
    fig.suptitle(title, fontsize=10)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kitti-raw", type=Path, required=True, help="the raw drive folder, or a folder to search")
    p.add_argument("--sequence", default="2011_10_03_drive_0042_sync")
    p.add_argument("--frames", type=int, default=40, help="frames evenly spread over the drive")
    p.add_argument("--lane-labels", type=Path, help="where the lane teacher's output for the drive is (notebook 10)")
    p.add_argument("--no-mask2former", action="store_true")
    p.add_argument("--m2f-scale", type=float, default=2.0, help="upscale before Mask2Former (thin, far lines)")
    p.add_argument("--threshold", type=float, default=0.5, help="marking score drawn and counted as paint")
    p.add_argument("--ufld-repo", type=Path, help="a clone of Ultra-Fast-Lane-Detection-v2 (no repo: skipped)")
    p.add_argument("--ufld-weights", type=Path)
    p.add_argument("--ufld-config", default="culane_res34")
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    import torch
    from ocgf.datasets.kitti_raw import KittiRawSequence
    from ocgf.datasets.locate import find_kitti_raw, find_outputs
    from ocgf.utils.atomic import save_npz, write_json

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    drive = find_kitti_raw(args.kitti_raw, args.sequence)
    if drive is None:
        raise SystemExit(f"no KITTI raw drive {args.sequence} under {args.kitti_raw}")
    seq = KittiRawSequence(drive)
    frames = pick_frames(seq.usable_frames(), args.frames)
    lane_dir = None
    if args.lane_labels:
        found = find_outputs(args.lane_labels, seq.sequence, "teacher", "lane")
        lane_dir = found[0] if found else None
        print(f"lane teacher labels: {lane_dir or 'not found (the BEV panel stays empty)'}")
    m2f = None if args.no_mask2former else MarkingSegmenter(device, args.m2f_scale)
    ufld = (LaneDetector(args.ufld_repo, args.ufld_weights, args.ufld_config, device)
            if args.ufld_repo and args.ufld_weights else None)
    rows = band_rows(seq.camera, seq.camera.height)
    print(f"{seq.sequence}: {len(frames)} frames; device {device}; image rows per band {dict(zip(BANDS, rows))}")

    per_frame = []
    for k, f in enumerate(frames, start=1):
        image = seq.image(f)
        score = m2f(image) if m2f else None
        lanes = ufld(image) if ufld else None
        paint = read_lane_targets(lane_dir / f"{f:010d}.npz")["lane_t"] if lane_dir else None
        row = {"frame": f}
        if score is not None:
            save_npz(args.out / "masks" / f"{f:010d}.npz", score=(score * 255).round().astype(np.uint8))
            row["mask2former_rows"] = row_coverage(score >= args.threshold, rows)
        if lanes is not None:
            write_json(args.out / "lanes" / f"{f:010d}.json", [[list(map(float, pt)) for pt in ln] for ln in lanes])
            row["ufld_lanes"] = len(lanes)
            row["ufld_rows"] = row_coverage(lanes_mask(lanes, image.shape[:2]), rows)
        if paint is not None:
            row["teacher"] = teacher_coverage(paint)
        per_frame.append(row)
        draw(args.out / "frames" / f"{f:010d}.png", f"{seq.fid(f)}", image, score, lanes, paint, args.threshold)
        if k % 10 == 0 or k == len(frames):
            print(f"  {k}/{len(frames)} frames", flush=True)

    def mean_of(key, sub=None):
        vals = {}
        for r in per_frame:
            for band, v in (r.get(key) or {}).items():
                v = v if sub is None else v[sub]
                if v is not None:
                    vals.setdefault(band, []).append(v)
        return {band: round(float(np.mean(v)), 4) for band, v in vals.items()}

    summary = {"sequence": seq.sequence, "frames": frames, "device": device, "threshold": args.threshold,
               "mask2former": None if m2f is None else {"model": M2F_NAME, "classes": M2F_CLASSES,
                                                         "scale": args.m2f_scale, "rows_with_paint": mean_of("mask2former_rows")},
               "ufld": None if ufld is None else {"config": args.ufld_config, "weights": str(args.ufld_weights),
                                                  "rows_with_lane": mean_of("ufld_rows"),
                                                  "lanes_per_frame": round(float(np.mean([r["ufld_lanes"] for r in per_frame])), 2)},
               "teacher": None if lane_dir is None else {k: mean_of("teacher", k) for k in ("paint", "no_paint", "ignored")},
               "note": "a zero-shot check; bands are flat-road rows at the nominal LiDAR height; nothing is ground truth",
               "per_frame": per_frame}
    write_json(args.out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("mask2former", "ufld", "teacher")}, indent=1))


if __name__ == "__main__":
    main()
