"""Aggregation over seeds and paired bootstrap comparisons, on synthetic per-frame counts and a synthetic evaluation
folder laid out as notebook 08 writes it."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ocgf.evaluation.aggregate import block_ids, contrast, headline, summarize
from ocgf.evaluation.metrics import Evaluator, gt_masks

from test_metrics import CAR, street_layers

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import aggregate_runs  # noqa: E402


def frames(n=60, false_free=5, pred_free=100, drive="d9", start=0):
    """{fid: row} with the counts of the whole grid and the near-object band."""
    out = {}
    for i in range(n):
        row = {"fid": f"kitti360/{drive}/{start + i:010d}"}
        for region in ("all", "near_object_2m"):
            ff = false_free(i) if callable(false_free) else false_free
            row.update({f"{region}/n_false_free": ff, f"{region}/n_pred_free": pred_free, f"{region}/n_hazard": 200,
                        f"{region}/n_free_tp": pred_free - ff, f"{region}/n_free_fp": ff, f"{region}/n_free_fn": 10})
        out[row["fid"]] = row
    return out


def test_summary_over_seeds():
    s = summarize([0.1, 0.2, None, 0.3])
    assert s["mean"] == pytest.approx(0.2) and s["std"] == pytest.approx(0.1) and s["n"] == 3
    assert summarize([0.5])["std"] is None and summarize([None])["mean"] is None


def test_blocks_hold_consecutive_frames_of_one_drive():
    fids = [f"kitti360/d9/{f:010d}" for f in (7, 1, 3, 5)] + [f"kitti360/d10/{f:010d}" for f in (2, 4)]
    ids = block_ids(fids, block=2)
    by = {f: i for f, i in zip(fids, ids)}
    assert by["kitti360/d9/0000000001"] == by["kitti360/d9/0000000003"] != by["kitti360/d9/0000000005"]
    assert by["kitti360/d10/0000000002"] == by["kitti360/d10/0000000004"]
    assert len(set(ids)) == 3                                          # blocks never span two drives


def test_identical_arms_differ_by_exactly_zero():
    a = frames()
    c = contrast([(1, [a]), (-1, [a])], n_boot=200)
    assert c["value"] == 0 and c["lo"] == 0 and c["hi"] == 0 and not c["excludes_zero"] and c["frames"] == 60


def test_a_worse_arm_shows_with_an_interval_that_excludes_zero_and_the_result_is_deterministic():
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 4, 60)
    good, bad = frames(false_free=lambda i: int(noise[i])), frames(false_free=lambda i: int(noise[i]) + 3)
    c = contrast([(1, [bad]), (-1, [good])], metric="ffr_pred", n_boot=500)
    assert c["value"] == pytest.approx(0.03, abs=1e-6) and c["lo"] > 0 and c["excludes_zero"]
    assert c == contrast([(1, [bad]), (-1, [good])], metric="ffr_pred", n_boot=500)
    iou = contrast([(1, [bad]), (-1, [good])], metric="free_iou", n_boot=200)
    assert iou["value"] < 0 and iou["hi"] < 0


def test_seeds_pool_their_counts_and_only_shared_frames_count():
    a0, a1 = frames(false_free=2), frames(false_free=6)
    b = frames(n=40, false_free=4)                                     # evaluated on fewer frames
    c = contrast([(1, [a0, a1]), (-1, [b])], n_boot=100)
    assert c["frames"] == 40 and c["value"] == pytest.approx(0.0, abs=1e-9)   # (2 + 6) / 200 = 4 / 100


def test_a_drop_compared_with_the_reference_drop():
    clean = frames(false_free=2)
    gate_p, fixed_p = frames(false_free=8), frames(false_free=5)
    c = contrast([(1, [gate_p]), (-1, [clean]), (-1, [fixed_p]), (1, [clean])], n_boot=200)
    assert c["value"] == pytest.approx(0.03, abs=1e-6)                   # the gate loses 3 points more


def test_frame_rows_carry_the_counts_the_bootstrap_needs():
    layers = street_layers()
    g = gt_masks(layers)
    probs = {"road": g["free"].astype(float), "occ": g["occupied"].astype(float), "unk": g["unknown"].astype(float)}
    probs["road"][CAR], probs["occ"][CAR] = 1.0, 0.0
    ev = Evaluator()
    frame = ev.add(probs, layers)
    r = ev.result()["regions"]["all"]
    assert frame["all"]["n_false_free"] == 128
    assert frame["all"]["n_false_free"] / frame["all"]["n_pred_free"] == pytest.approx(r["ffr_pred"], abs=1e-5)
    h = headline({"metrics": ev.result(), "gate": {"mean_w_C": 0.49}})
    assert h["ffr_pred"] == r["ffr_pred"] and h["w_C"] == 0.49 and h["far_free_recall"] is not None


def test_the_script_reads_notebook_08_folders_and_writes_tables(tmp_path):
    root = tmp_path / "eval"
    for arm, ff in (("paper_e4_fixed", 3), ("paper_e4_gate_q", 4)):
        for seed in (0, 1):
            for spec, extra in (("clean", 0), ("rings4", 5)):
                d = root / f"{arm}_s{seed}" / "test" / spec
                d.mkdir(parents=True)
                rows = frames(false_free=ff + extra + seed)
                (d / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
                m = {"part": "test", "split": "kitti360_paper_v1_frames", "gate": {"mean_w_C": 0.5 - 0.01 * extra},
                     "metrics": {"regions": {"all": {"ffr_pred": (ff + extra + seed) / 100}}}}
                (d / "metrics.json").write_text(json.dumps(m))
    out = tmp_path / "tables"
    aggregate_runs.main(["--root", str(root), "--runs", "paper_e4_fixed", "paper_e4_gate_q", "--seeds", "0", "1",
                         "--perturbations", "rings=4", "--reference", "paper_e4_fixed", "--n-boot", "100",
                         "--out", str(out)])
    res = json.loads((out / "results.json").read_text())
    assert res["summary"]["clean"]["paper_e4_gate_q"]["ffr_pred"]["mean"] == pytest.approx(0.045)
    assert res["w_C_change"]["rings=4"]["paper_e4_fixed"]["mean"] == pytest.approx(-0.05)
    kinds = {(c["kind"], c["arm"], c["perturbation"]) for c in res["contrasts"]}
    assert ("arm - reference", "paper_e4_gate_q", "clean") in kinds
    assert ("drop - reference drop", "paper_e4_gate_q", "rings=4") in kinds
    drop = next(c for c in res["contrasts"] if c["kind"] == "drop (p - clean)" and c["arm"] == "paper_e4_fixed"
                and c["region"] == "all" and c["metric"] == "ffr_pred")
    assert drop["value"] == pytest.approx(0.05, abs=1e-6)
    assert res["missing"] == [] and "## rings=4" in (out / "results.md").read_text(encoding="utf-8")
