"""Figures (PDF, IEEE column widths) and tables (LaTeX, booktabs) for the paper, from the paper pipeline's outputs.

    python scripts/paper_figures.py --base /data/ocgf/paper_v1 --pipeline-config configs/paper/pipeline_v1.yaml \
        --out /data/ocgf/paper_v1/10_figures

Reads 09_aggregate/<part>/results.json (mean +- std over seeds, bootstrap contrasts), 08_eval/.../metrics.json (curves,
bins, regions), the saved test predictions and the evaluation ground truth (qualitative panel), the data-prep frame
indexes (dataset table). Every number comes from those files; nothing is typed in. A figure whose inputs are missing
is skipped and listed in manifest.json. Test numbers by default (--part); val only for checks.

Figures:  fig_risk_coverage   false-free rate against free-road recall, main arms (mean over seeds, band = min..max)
          fig_reliability     reliability diagram of p_free, main arms (bins pooled over seeds)
          fig_robustness      free-road IoU and FFR@R0.7 under each E5 perturbation, E5 arms, error bars = std
          fig_gate_bins       the gate's mean camera weight w_C over Q channels, clean and perturbed (H3)
          fig_distance        free-road recall per distance band, main arms
          fig_qualitative     image | ground truth | arms in BEV, frames chosen by the rule written in the manifest
Tables:   tab_dataset, tab_main, tab_h3, tab_regions, tab_ablations (enabled optional runs; ORACLE marked)
Colours: one per arm, fixed across figures (checked with the dataviz palette validator for every figure's series
order: adjacent CVD dE >= 8 and the normal-vision floor), plus a marker per arm, so print and colour-blind readers
can tell the arms apart.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ocgf.evaluation.perturb import perturbation_set, spec_name
from ocgf.pipeline.config import PipelineConfig
from ocgf.pipeline.layout import Layout, run_name
from ocgf.utils.provenance import write_manifest

ARM_COLOR = {"e0_camera_ipm": "#f47230", "e0_lidar": "#00b894", "e0_concat": "#f2a600", "e1_objects": "#ee7fac",
             "e2_gate": "#257de0", "e4_fixed": "#008a17", "e4_gate_noq": "#6a4ce2", "e4_gate_q": "#ec4647"}
ARM_MARKER = {"e0_camera_ipm": "s", "e0_lidar": "^", "e0_concat": "o", "e1_objects": "D", "e2_gate": "*",
              "e4_fixed": "v", "e4_gate_noq": "P", "e4_gate_q": "X"}
ARM_LABEL = {"e0_camera_ipm": "Camera only (IPM)", "e0_lidar": "LiDAR only", "e0_concat": "Concat fusion",
             "e1_posthoc": "Box targets", "e1_posthoc+posthoc": "Post-hoc subtraction", "e1_objects": "Objects (concat)",
             "e2_gate": "OCGF (full model)", "e4_fixed": "Fixed fusion", "e4_gate_noq": "Gate, no Q",
             "e4_gate_q": "Gate with Q", "e3_oracle2d_mtrans": "ORACLE 2D boxes + MTrans",
             "e3_gt3d": "ORACLE 3D boxes", "t1_quality0": "No confidence filter", "t1_quality05": "Filter 0.5",
             "a1_lidar_anchored": "A1 LiDAR-anchored lifting", "a2_flat_plane": "A2 flat-plane lifting",
             "a3_vis_lidar_only": "A3 no box occluders", "s3_no_consistency": "S3 no consistency terms"}
FIG_MAIN = ["e0_camera_ipm", "e0_lidar", "e0_concat", "e1_objects", "e2_gate"]
FIG_H3 = ["e0_concat", "e4_fixed", "e4_gate_noq", "e4_gate_q"]
OPTIONAL = ["e3_oracle2d_mtrans", "e3_gt3d", "t1_quality0", "t1_quality05", "a1_lidar_anchored", "a2_flat_plane",
            "a3_vis_lidar_only", "s3_no_consistency"]
SINGLE, DOUBLE = 3.5, 7.16                                # IEEE column widths, inches
GRID, INK, MUTED = "#e3e3e3", "#191919", "#666666"
BEV_COLORS = {"free": (0.18, 0.66, 0.29), "occupied": (0.84, 0.25, 0.25), "unknown": (0.42, 0.42, 0.42),
              "other": (0.88, 0.88, 0.88)}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
                         "axes.spines.right": False, "lines.linewidth": 1.5, "pdf.fonttype": 42, "legend.frameon": False,
                         "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
    return plt


class Results:
    """Access to the pipeline's evaluation outputs for one split part."""

    def __init__(self, layout: Layout, cfg: PipelineConfig, part: str):
        self.layout, self.cfg, self.part = layout, cfg, part
        self.runs = {r.config: r.seeds for r in cfg.enabled_runs()}
        agg = layout.aggregate(part) / "results.json"
        self.agg = json.loads(agg.read_text()) if agg.exists() else None
        ev = cfg.evaluation
        self.specs = perturbation_set(cfg.repo_path(ev["perturbation_set"])) if ev.get("perturbation_set") else []

    def metrics(self, config, seed, spec="", post_hoc=False):
        p = self.layout.evaluation(config, seed, self.part, spec_name(spec), post_hoc) / "metrics.json"
        return json.loads(p.read_text()) if p.exists() else None

    def all_seeds(self, config, spec="", post_hoc=False) -> list[dict]:
        return [m for s in self.runs.get(config, ()) if (m := self.metrics(config, s, spec, post_hoc)) is not None]

    def summary(self, arm: str, spec: str = "") -> dict:
        return ((self.agg or {}).get("summary", {}).get(spec or "clean", {}) or {}).get(arm) or {}

    def contrast(self, kind, arm, spec, region="all", metric="ffr_pred"):
        for c in (self.agg or {}).get("contrasts", []):
            if (c["kind"], c["arm"], c["perturbation"], c["region"], c["metric"]) == (kind, arm, spec or "clean",
                                                                                       region, metric):
                return c
        return None


def present(arms, res: Results) -> list[str]:
    return [a for a in arms if a in res.runs]


def legend_handles(arms, bars: bool = False):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    if bars:
        return [Patch(color=ARM_COLOR[a], label=ARM_LABEL[a]) for a in arms]
    return [Line2D([], [], color=ARM_COLOR[a], marker=ARM_MARKER[a], ms=5, lw=1.5, label=ARM_LABEL[a]) for a in arms]


# ---------------------------------------------------------------- figures

def fig_risk_coverage(plt, res: Results, out: Path):
    arms = present(FIG_MAIN, res)
    grid = np.linspace(0.05, 0.95, 91)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.4))
    drawn = []
    for a in arms:
        curves = []
        for m in res.all_seeds(a):
            rc = m["metrics"]["risk_coverage"]
            r = np.array([p["free_recall"] for p in rc])
            f = np.array([p["ffr_pred"] if p["ffr_pred"] is not None else np.nan for p in rc])
            r, idx = np.unique(r, return_index=True)
            curves.append(np.interp(grid, r, f[idx]))
        if not curves:
            continue
        c = np.array(curves)
        ax.plot(grid, c.mean(0), color=ARM_COLOR[a], marker=ARM_MARKER[a], markevery=15, ms=4)
        if len(c) > 1:
            ax.fill_between(grid, c.min(0), c.max(0), color=ARM_COLOR[a], alpha=0.15, lw=0)
        drawn.append(a)
    if not drawn:
        plt.close(fig)
        return None
    ax.axvline(0.7, color=MUTED, lw=0.8, ls=":")
    ax.text(0.705, ax.get_ylim()[1] * 0.97, "R = 0.7", color=MUTED, fontsize=6, va="top")
    ax.set_xlabel("Free-road recall")
    ax.set_ylabel("False-free rate (ffr_pred)")
    ax.legend(handles=legend_handles(drawn), loc="upper left")
    fig.savefig(out / "fig_risk_coverage.pdf")
    plt.close(fig)
    return "fig_risk_coverage.pdf"


def fig_reliability(plt, res: Results, out: Path):
    arms = present(FIG_MAIN, res)
    fig, ax = plt.subplots(figsize=(SINGLE, 2.4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
    drawn = []
    for a in arms:
        ms = res.all_seeds(a)
        if not ms:
            continue
        n = len(ms[0]["metrics"]["calibration"]["bins"])
        cnt, conf, free = np.zeros(n), np.zeros(n), np.zeros(n)
        for m in ms:
            for k, b in enumerate(m["metrics"]["calibration"]["bins"]):
                if b["count"]:
                    cnt[k] += b["count"]
                    conf[k] += b["count"] * b["confidence"]
                    free[k] += b["count"] * b["free_rate"]
        ok = cnt > 0
        ax.plot(conf[ok] / cnt[ok], free[ok] / cnt[ok], color=ARM_COLOR[a], marker=ARM_MARKER[a], ms=4)
        drawn.append(a)
    if not drawn:
        plt.close(fig)
        return None
    ax.set_xlabel("Confidence p_free")
    ax.set_ylabel("Share truly free")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(handles=legend_handles(drawn), loc="upper left")
    fig.savefig(out / "fig_reliability.pdf")
    plt.close(fig)
    return "fig_reliability.pdf"


def fig_robustness(plt, res: Results, out: Path):
    if res.agg is None:
        return None
    arms = [a for a in res.cfg.evaluation.get("e5_runs") or [] if a in res.runs and a in ARM_COLOR]
    conds = [""] + res.specs
    metrics = [("free_iou", "Free-road IoU"), ("ffr_at_r0.7", "FFR@R0.7")]
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.3))
    width = 0.8 / max(len(arms), 1)
    for ax, (key, label) in zip(axes, metrics):
        for i, a in enumerate(arms):
            vals = [res.summary(f"paper_{a}", c).get(key, {}) for c in conds]
            mean = [v.get("mean") if v.get("mean") is not None else np.nan for v in vals]
            std = [v.get("std") or 0.0 for v in vals]
            x = np.arange(len(conds)) + (i - (len(arms) - 1) / 2) * width
            ax.bar(x, mean, width * 0.9, yerr=std, color=ARM_COLOR[a], edgecolor="white", linewidth=0.6,
                   error_kw={"lw": 0.7, "ecolor": INK, "capsize": 1.5})
        floor = res.cfg.evaluation.get("floor")
        if key == "free_iou" and floor in res.runs:
            v = res.summary(f"paper_{floor}").get(key, {}).get("mean")
            if v is not None:
                ax.axhline(v, color=MUTED, lw=0.8, ls="--")
                ax.annotate(f"{ARM_LABEL[floor]}, clean", (-0.5, v), xytext=(2, 2), textcoords="offset points",
                            color=MUTED, fontsize=6, ha="left", va="bottom")
        ax.set_xticks(np.arange(len(conds)))
        ax.set_xticklabels([c or "clean" for c in conds])
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    axes[0].legend(handles=legend_handles(arms, bars=True), ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02))
    fig.savefig(out / "fig_robustness.pdf")
    plt.close(fig)
    return "fig_robustness.pdf"


def fig_gate_bins(plt, res: Results, out: Path):
    arms = [a for a in ("e4_gate_noq", "e4_gate_q") if a in res.runs]
    channels = [("range", "Range / 50 m"), ("log_points", "log(1 + points)"), ("H_cam", "Camera entropy H_cam")]
    styles = dict(zip([""] + res.specs, ["-", "--", ":", "-."]))
    fig, axes = plt.subplots(1, len(channels), figsize=(DOUBLE, 2.0), sharey=True)
    drawn = False
    for ax, (ch, label) in zip(axes, channels):
        for a in arms:
            for spec, ls in styles.items():
                ms = [m for m in res.all_seeds(a, spec) if m.get("gate")]
                if not ms:
                    continue
                bins = ms[0]["gate"]["by_channel"][ch]
                centre = np.array([(b["lo"] + b["hi"]) / 2 for b in bins])
                vals = np.array([[b["mean_w_C"] if b["mean_w_C"] is not None else np.nan for b in m["gate"]["by_channel"][ch]]
                                 for m in ms])
                ax.plot(centre, np.nanmean(vals, 0), color=ARM_COLOR[a], ls=ls, marker=ARM_MARKER[a], ms=3)
                drawn = True
        ax.axhline(0.5, color=MUTED, lw=0.6, ls=":")
        ax.set_xlabel(label)
    if not drawn:
        plt.close(fig)
        return None
    axes[0].set_ylabel("Mean camera weight w_C")
    from matplotlib.lines import Line2D
    handles = legend_handles(arms) + [Line2D([], [], color=MUTED, ls=ls, label=spec or "clean")
                                      for spec, ls in styles.items()]
    axes[0].legend(handles=handles, ncol=len(handles), loc="lower left", bbox_to_anchor=(0, 1.02))
    fig.savefig(out / "fig_gate_bins.pdf")
    plt.close(fig)
    return "fig_gate_bins.pdf"


def fig_distance(plt, res: Results, out: Path):
    arms = present(FIG_MAIN, res)
    bands = ["d0-10m", "d10-20m", "d20-30m", "d30-55m"]
    fig, ax = plt.subplots(figsize=(SINGLE, 2.2))
    width = 0.8 / max(len(arms), 1)
    drawn = []
    for i, a in enumerate(arms):
        ms = res.all_seeds(a)
        if not ms:
            continue
        vals = np.array([[(m["metrics"]["regions"].get(b) or {}).get("free_road", {}).get("recall") or np.nan
                          for b in bands] for m in ms])
        x = np.arange(len(bands)) + (i - (len(arms) - 1) / 2) * width
        ax.bar(x, np.nanmean(vals, 0), width * 0.9, yerr=np.nanstd(vals, 0, ddof=1) if len(ms) > 1 else None,
               color=ARM_COLOR[a], edgecolor="white", linewidth=0.6, error_kw={"lw": 0.7, "capsize": 1.5})
        drawn.append(a)
    if not drawn:
        plt.close(fig)
        return None
    ax.set_xticks(np.arange(len(bands)))
    ax.set_xticklabels([b[1:].replace("m", " m") for b in bands])
    ax.set_ylabel("Free-road recall")
    ax.grid(axis="x", visible=False)
    ax.legend(handles=legend_handles(drawn, bars=True), ncol=2, loc="lower left", bbox_to_anchor=(0, 1.02))
    fig.savefig(out / "fig_distance.pdf")
    plt.close(fig)
    return "fig_distance.pdf"


def bev_rgb(probs=None, layers=None):
    """[nx, ny, 3]: free green, occupied red, unknown grey, the rest light grey; from probabilities or ground truth."""
    from ocgf.evaluation.metrics import gt_masks
    if probs is not None:
        t = 0.5
        free = (probs["road"] >= t) & (probs["occ"] < t) & (probs["unk"] < t)
        occ, unk = (probs["occ"] >= t) & (probs["unk"] < t), probs["unk"] >= t
    else:
        g = gt_masks(layers)
        free, occ, unk = g["free"], g["occupied"], g["unknown"]
    img = np.empty(free.shape + (3,))
    img[:] = BEV_COLORS["other"]
    img[unk] = BEV_COLORS["unknown"]
    img[occ] = BEV_COLORS["occupied"]
    img[free] = BEV_COLORS["free"]
    return img


def pred_path(res: Results, arm: str, fid: str) -> Path:
    _, seq, frame = fid.split("/")
    return res.layout.evaluation(arm, res.runs[arm][0], "test", "clean") / "preds" / seq / f"{int(frame):010d}.npz"


def choose_frames(res: Results, arms, n_typical: int = 2, n_diff: int = 2) -> tuple[list[str], str]:
    """The rule (written to the manifest and the caption): n_diff frames where the two arms differ most in false-free
    cells of the near-object band, and n_typical frames evenly spaced among the frames with saved predictions."""
    rows = {}
    for a in arms:
        p = res.layout.evaluation(a, res.runs[a][0], "test", "clean") / "frames.jsonl"
        if p.exists():
            rows[a] = {json.loads(l)["fid"]: json.loads(l) for l in p.read_text().splitlines() if l.strip()}
    if len(rows) < len(arms):
        return [], "no saved test predictions"
    fids = sorted(set.intersection(*(set(r) for r in rows.values())))
    preds_ok = [f for f in fids if all(pred_path(res, a, f).exists() for a in arms)]
    if not preds_ok:
        return [], "no saved test predictions"
    key = "near_object_2m/n_false_free"
    diff = sorted(preds_ok, key=lambda f: -abs(rows[arms[0]][f].get(key, 0) - rows[arms[-1]][f].get(key, 0)))[:n_diff]
    rest = [f for f in preds_ok if f not in diff]
    typical = [rest[i] for i in np.linspace(0, len(rest) - 1, min(n_typical, len(rest))).astype(int)] if rest else []
    rule = (f"{len(diff)} test frames where {arms[0]} and {arms[-1]} differ most in false-free cells within 2 m of "
            f"objects, and {len(typical)} frames evenly spaced over the test frames with saved predictions (seed "
            f"{res.runs[arms[0]][0]})")
    return diff + typical, rule


def fig_qualitative(plt, res: Results, out: Path):
    arms = [a for a in res.cfg.evaluation.get("save_preds") or [] if a in res.runs]
    if not arms:
        return None, None
    frames, rule = choose_frames(res, arms)
    if not frames:
        return None, rule
    from ocgf.datasets.kitti360 import Kitti360Sequence
    from ocgf.datasets.locate import prepared_drive
    from ocgf.evaluation.gt_builder import load_layers
    from ocgf.geometry.bev_grid import BEVGrid
    grid, seqs = BEVGrid(), {}
    cols = 2 + len(arms)
    fig, axes = plt.subplots(len(frames), cols, figsize=(DOUBLE, 1.45 * len(frames)),
                             gridspec_kw={"width_ratios": [3.2] + [1] * (cols - 1)})
    axes = np.atleast_2d(axes)
    for r, fid in enumerate(frames):
        _, seq_name, frame = fid.split("/")
        frame = int(frame)
        try:
            seq = seqs.get(seq_name) or Kitti360Sequence(sequence=seq_name,
                                                         components=prepared_drive(res.layout.base, seq_name))
            seqs[seq_name] = seq
            axes[r, 0].imshow(seq.image(frame))
        except Exception as err:                         # the image is context; the BEV panels still show
            axes[r, 0].text(0.5, 0.5, f"image unavailable ({type(err).__name__})", ha="center", fontsize=6)
        layers = load_layers(res.layout.eval_gt / seq_name / f"{frame:010d}.npz")
        panels = [("Ground truth", bev_rgb(layers=layers))]
        for a in arms:
            p = np.load(pred_path(res, a, fid))
            panels.append((ARM_LABEL[a], bev_rgb({k: p[k].astype(np.float32) for k in ("road", "occ", "unk")})))
        for c, (title, img) in enumerate(panels, start=1):
            axes[r, c].imshow(grid.to_display(np.moveaxis(img, -1, 0)).transpose(1, 2, 0), interpolation="nearest")
            if r == 0:
                axes[r, c].set_title(title)
        axes[r, 0].set_ylabel(f"{seq_name.split('_')[4]} / {frame}", fontsize=6)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=v, label=k) for k, v in BEV_COLORS.items()], ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, -0.02))
    fig.savefig(out / "fig_qualitative.pdf")
    plt.close(fig)
    return "fig_qualitative.pdf", {"frames": frames, "rule": rule}


# ---------------------------------------------------------------- tables

def pm(s: dict | None, digits: int = 3) -> str:
    if not s or s.get("mean") is None:
        return "--"
    return f"${s['mean']:.{digits}f}" + (f" \\pm {s['std']:.{digits}f}$" if s.get("std") is not None else "$")


def latex(path: Path, columns: list[str], rows: list[list[str]], caption: str, label: str) -> str:
    head = " & ".join(columns) + r" \\"
    body = "\n".join(" & ".join(r) + r" \\" for r in rows)
    path.write_text(f"% generated by scripts/paper_figures.py; do not edit by hand\n\\begin{{table}}[t]\n\\centering\n"
                    f"\\caption{{{caption}}}\n\\label{{{label}}}\n\\footnotesize\n"
                    f"\\begin{{tabular}}{{l{'c' * (len(columns) - 1)}}}\n\\toprule\n{head}\n\\midrule\n{body}\n"
                    f"\\bottomrule\n\\end{{tabular}}\n\\end{{table}}\n")
    return path.name


def tab_main(res: Results, out: Path):
    if res.agg is None:
        return None
    arms = [a for a in ["e0_camera_ipm", "e0_lidar", "e0_concat", "e1_posthoc+posthoc", "e1_objects", "e2_gate"]
            if a.split("+")[0] in res.runs]
    cols = ["free_iou", "free_precision", "free_recall", "ffr_pred", "near_ffr_pred", "ffr_at_r0.7", "aurc_free", "ece"]
    rows = [[ARM_LABEL[a]] + [pm(res.summary(f"paper_{a}").get(c)) for c in cols] for a in arms]
    return latex(out / "tab_main.tex", ["Model", "IoU", "P", "R", "FFR", "FFR near", "FFR@R0.7", "AURC", "ECE"], rows,
                 f"Free-road estimation on the {res.part} drives (mean $\\pm$ std over seeds).", "tab:main")


def tab_h3(res: Results, out: Path):
    if res.agg is None:
        return None
    arms = present(FIG_H3, res)
    rows = []
    for spec in [""] + res.specs:
        for a in arms:
            s = res.summary(f"paper_{a}", spec)
            dw = ((res.agg.get("w_C_change") or {}).get(spec) or {}).get(f"paper_{a}") if spec else None
            c = res.contrast("arm - reference", f"paper_{a}", spec)
            cvs = "--" if c is None or c["value"] is None else f"${c['value']:+.3f}$ [{c['lo']:+.3f}, {c['hi']:+.3f}]"
            rows.append([spec or "clean", ARM_LABEL[a], pm(s.get("free_iou")), pm(s.get("ffr_at_r0.7")),
                         pm(s.get("w_C")), pm(dw) if dw else "--", cvs])
    return latex(out / "tab_h3.tex", ["Input", "Fusion", "IoU", "FFR@R0.7", "$w_C$", "$\\Delta w_C$",
                                      "FFR vs fixed [95\\%]"], rows,
                 "Confidence-aware fusion (E4) on clean and damaged inputs; differences to fixed fusion with paired "
                 "block-bootstrap intervals.", "tab:h3")


def tab_regions(res: Results, out: Path):
    arms = present(FIG_MAIN, res)
    rows = []
    for a in arms:
        ms = res.all_seeds(a)
        if not ms:
            continue
        def stat(region, *keys):
            vals = []
            for m in ms:
                d = m["metrics"]["regions"].get(region) or {}
                for k in keys:
                    d = (d or {}).get(k) if isinstance(d, dict) else None
                vals.append(d)
            v = np.array([x for x in vals if x is not None], float)
            return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else None} if len(v) else None
        rows.append([ARM_LABEL[a], pm(stat("all", "boundary", "f")), pm(stat("near_moving_2m", "ffr_pred")),
                     pm(stat("near_static_2m", "ffr_pred")), pm(stat("object_shadow", "ffr_pred")),
                     pm(stat("single_sensor", "ffr_pred"))])
    if not rows:
        return None
    return latex(out / "tab_regions.tex", ["Model", "Boundary F", "FFR near moving", "FFR near static",
                                           "FFR shadow", "FFR one sensor"], rows,
                 f"Boundaries, dynamic and static objects, occlusion and single-sensor cells ({res.part}).",
                 "tab:regions")


def tab_ablations(res: Results, out: Path):
    arms = [a for a in OPTIONAL if a in res.runs] + (["e2_gate"] if "e2_gate" in res.runs else [])
    if res.agg is None or len(arms) <= 1:
        return None
    rows = [[ARM_LABEL[a]] + [pm(res.summary(f"paper_{a}").get(c)) for c in ("free_iou", "ffr_pred", "near_ffr_pred",
                                                                              "ffr_at_r0.7")] for a in arms]
    return latex(out / "tab_ablations.tex", ["Variant", "IoU", "FFR", "FFR near", "FFR@R0.7"], rows,
                 "Ablations of the full model. ORACLE rows use KITTI-360 ground truth as input: upper bounds only.",
                 "tab:ablations")


def tab_dataset(layout: Layout, cfg: PipelineConfig, out: Path):
    from ocgf.datasets import frame_index as fi
    from ocgf.datasets.splits import part_frames
    split = cfg.split()
    rows = []
    for seq, d in split["drives"].items():
        csv = layout.prep(seq) / "frame_index" / f"{seq}.csv"
        if not csv.exists():
            continue
        idx = fi.read_csv(csv)
        kept = idx["usable"] & idx.get("kept", True)
        sampled = idx["frame"][kept & idx["sample_5m"]]
        odo = idx["odometer_m"][idx["usable"]]
        km = (np.nanmax(odo) - np.nanmin(odo)) / 1000 if len(odo) else 0.0
        role = d["role"]
        if role == "train":
            n_lab = len(list((layout.road_labels / seq).glob("*.npz")))
            used = f"{len(part_frames(split, seq, role, sampled))} ({n_lab} labelled)"
        else:
            gt = np.array(sorted(int(p.stem) for p in (layout.eval_gt / seq).glob("*.npz")), np.int64)
            used = f"{len(part_frames(split, seq, role, gt))} evaluated"
        rows.append([seq.split("_")[4], role, f"{km:.1f}", str(int(kept.sum())), str(len(sampled)), used])
    if not rows:
        return None
    return latex(out / "tab_dataset.tex", ["Drive", "Role", "km", "Stored", "5 m frames", "Used"], rows,
                 "KITTI-360 drives, split by drive; val/test frames within 50 m of a training route are excluded.",
                 "tab:dataset")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base", type=Path, required=True, help="the pipeline's <root>/<name> folder")
    p.add_argument("--pipeline-config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--part", default="test")
    args = p.parse_args(argv)

    cfg = PipelineConfig.load(args.pipeline_config)
    layout = Layout(args.base.parent, args.base.name)
    res = Results(layout, cfg, args.part)
    figs, tabs = args.out / "figures", args.out / "tables"
    figs.mkdir(parents=True, exist_ok=True)
    tabs.mkdir(parents=True, exist_ok=True)
    plt = style()
    made, skipped, qual = [], [], None
    for fn in (fig_risk_coverage, fig_reliability, fig_robustness, fig_gate_bins, fig_distance):
        name = fn(plt, res, figs)
        (made if name else skipped).append(name or fn.__name__)
    name, qual = fig_qualitative(plt, res, figs)
    (made if name else skipped).append(name or "fig_qualitative")
    for fn in (tab_main, tab_h3, tab_regions, tab_ablations):
        name = fn(res, tabs)
        (made if name else skipped).append(name or fn.__name__)
    name = tab_dataset(layout, cfg, tabs)
    (made if name else skipped).append(name or "tab_dataset")
    write_manifest(args.out / "manifest.json", kind="paper_figures", part=args.part, made=made, skipped=skipped,
                   qualitative=qual, aggregate=str(layout.aggregate(args.part) / "results.json"),
                   note="every number comes from the pipeline's evaluation outputs; starter-split results never")
    print(f"made {len(made)}: {', '.join(made)}" + (f"; skipped (inputs missing): {', '.join(skipped)}" if skipped else ""))


if __name__ == "__main__":
    main()
