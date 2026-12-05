"""Tables for the paper from notebook-08 evaluations: mean +- spread over seeds, and paired bootstrap comparisons.

    python scripts/aggregate_runs.py --root /kaggle/input --part test --seeds 0 1 2 \
        --runs paper_e0_camera_ipm paper_e0_concat paper_e4_fixed paper_e4_gate_noq paper_e4_gate_q \
        --perturbation-set configs/eval/e5_h3_v1.yaml --reference paper_e4_fixed --floor paper_e0_camera_ipm \
        --out /kaggle/working/h3_tables

Finds each evaluation at <root>/**/<run>_s<seed>/<part>/<perturbation folder>/metrics.json (notebook 08's layout; the
clean evaluation is 'clean'). For every perturbation (clean first):
  - per arm: each headline metric's mean +- std over the seeds found (ocgf/evaluation/aggregate.py);
  - per arm and perturbation: the change of the gate's mean camera weight w_C from clean (per seed, then averaged);
  - paired block-bootstrap differences, on ffr_pred and free-road IoU, whole grid and near-object band:
      arm - reference                     (same perturbation)
      arm's drop                          arm@p - arm@clean
      arm's drop - the reference's drop   does an arm lose more than the reference?
      arm@p - floor@clean                 under damage, is the fusion still above the clean camera-only baseline?
Writes results.json and results.md to --out. Missing evaluations are listed and left out; with one seed the spread is
n/a. Starter-split evaluations are debugging numbers, never paper results.
"""
import argparse
import json
from pathlib import Path

from ocgf.datasets.locate import find_evaluations
from ocgf.evaluation.aggregate import contrast, headline, load_frames, summarize
from ocgf.evaluation.perturb import perturbation_set, spec_name

COLUMNS = ("ffr_pred", "near_ffr_pred", "free_iou", "free_precision", "free_recall", "near_free_iou", "ffr_at_r0.7", "aurc_free", "ece",
           "boundary_f", "single_sensor_ffr_pred", "far_free_recall", "w_C")
CONTRASTS = (("all", "ffr_pred"), ("all", "free_iou"), ("near_object_2m", "ffr_pred"), ("near_object_2m", "free_iou"))


def fmt(s: dict) -> str:
    if s["mean"] is None:
        return "n/a"
    return f"{s['mean']:.3f}" + (f" ± {s['std']:.3f}" if s["std"] is not None else "") + (f" ({s['n']})" if s["n"] else "")


def fmt_c(c: dict) -> str:
    if c["value"] is None:
        return "n/a"
    return f"{c['value']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]" + (" *" if c["excludes_zero"] else "")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, nargs="+", required=True, help="folders holding notebook-08 outputs")
    p.add_argument("--runs", nargs="+", required=True, help="run names without the _s<seed> suffix (the arms)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--part", default="test")
    p.add_argument("--perturbations", nargs="*", default=None, help="E5 specs (default: --perturbation-set)")
    p.add_argument("--perturbation-set", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "eval"
                   / "e5_h3_v1.yaml")
    p.add_argument("--reference", help="the arm every other arm is compared with (e.g. paper_e4_fixed)")
    p.add_argument("--floor", help="the arm whose clean result is the floor (e.g. paper_e0_camera_ipm)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--block", type=int, default=10, help="frames per bootstrap block (10 = 50 m at 5 m sampling)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    specs = [""] + (args.perturbations if args.perturbations is not None else perturbation_set(args.perturbation_set))
    found = {}
    for root in args.root:
        for key, folder in find_evaluations(root, args.part).items():
            found.setdefault(key, folder)
    evals, missing = {}, []                                   # (arm, spec) -> [(seed, metrics, frames)]
    for arm in args.runs:
        for spec in specs:
            for seed in args.seeds:
                folder = found.get((f"{arm}_s{seed}", spec_name(spec)))
                if folder is None:
                    missing.append(f"{arm}_s{seed} @ {spec or 'clean'}")
                    continue
                m = json.loads((folder / "metrics.json").read_text())
                if m.get("part") not in (None, args.part):
                    raise SystemExit(f"{folder}: evaluated on part {m.get('part')}, not {args.part}")
                evals.setdefault((arm, spec), []).append((seed, m, load_frames(folder / "frames.jsonl")))
    if not evals:
        raise SystemExit(f"no evaluations of {args.runs} (part {args.part}) under {args.root}")
    splits = {m.get("split") for v in evals.values() for _, m, _ in v}
    if any(s and "d0000_dev" in s for s in splits):
        print("WARNING: starter-split evaluations (kitti360_d0000_dev_v1): debugging numbers, never paper results")

    out = {"part": args.part, "splits": sorted(s for s in splits if s), "seeds": args.seeds, "missing": missing,
           "summary": {}, "w_C_change": {}, "contrasts": [], "n_boot": args.n_boot, "block": args.block}
    for (arm, spec), v in evals.items():
        heads = [headline(m) for _, m, _ in v]
        out["summary"].setdefault(spec or "clean", {})[arm] = {k: summarize([h[k] for h in heads]) for k in COLUMNS}
        if spec and (arm, "") in evals:
            clean = {seed: headline(m)["w_C"] for seed, m, _ in evals[(arm, "")]}
            changes = [headline(m)["w_C"] - clean[seed] for seed, m, _ in v
                       if clean.get(seed) is not None and headline(m)["w_C"] is not None]
            if changes:
                out["w_C_change"].setdefault(spec, {})[arm] = summarize(changes)

    frames = lambda arm, spec: [f for _, _, f in evals.get((arm, spec), [])]
    def add(kind, arm, spec, terms):
        if any(not ev for _, ev in terms):
            return
        for region, metric in CONTRASTS:
            c = contrast(terms, region, metric, n_boot=args.n_boot, block=args.block)
            out["contrasts"].append({"kind": kind, "arm": arm, "perturbation": spec or "clean", "region": region,
                                     "metric": metric, **c})
    for arm in args.runs:
        for spec in specs:
            if args.reference and arm != args.reference:
                add("arm - reference", arm, spec, [(1, frames(arm, spec)), (-1, frames(args.reference, spec))])
            if spec:
                add("drop (p - clean)", arm, spec, [(1, frames(arm, spec)), (-1, frames(arm, ""))])
                if args.reference and arm != args.reference:
                    add("drop - reference drop", arm, spec,
                        [(1, frames(arm, spec)), (-1, frames(arm, "")), (-1, frames(args.reference, spec)),
                         (1, frames(args.reference, ""))])
                if args.floor and arm != args.floor:
                    add("arm@p - floor@clean", arm, spec, [(1, frames(arm, spec)), (-1, frames(args.floor, ""))])

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(out, indent=1))
    lines = [f"# Aggregated evaluations: part {args.part}, split {', '.join(out['splits']) or '?'}", "",
             "Mean ± std over seeds (number of seeds). Contrasts: value [95 % paired block-bootstrap interval]; "
             "* = the interval excludes 0.", ""]
    for spec, arms in out["summary"].items():
        lines += [f"## {spec}", "", "| arm | " + " | ".join(COLUMNS) + " |", "|---" * (len(COLUMNS) + 1) + "|"]
        lines += [f"| {arm} | " + " | ".join(fmt(s[k]) for k in COLUMNS) + " |" for arm, s in arms.items()]
        if spec in out["w_C_change"]:
            lines += ["", "Change of mean w_C from clean: " + ", ".join(f"{a} {fmt(s)}" for a, s in
                                                                      out["w_C_change"][spec].items())]
        lines.append("")
    lines += ["## Contrasts", "", "| kind | arm | perturbation | region | metric | value [95 %] | frames |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {c['kind']} | {c['arm']} | {c['perturbation']} | {c['region']} | {c['metric']} | {fmt_c(c)} | "
              f"{c['frames']} |" for c in out["contrasts"]]
    if missing:
        lines += ["", "Missing evaluations (left out): " + "; ".join(missing)]
    (args.out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
