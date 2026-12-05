"""The paper-drive status check on a synthetic /kaggle/input: data-prep, road labels, evaluation GT (with the revisit
exclusions of kitti360_paper_v1_frames applied) and the next notebook per drive."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import paper_status  # noqa: E402

D0002, D0006, D0009 = (f"2013_05_28_drive_{d}_sync" for d in ("0002", "0006", "0009"))


def prepared(root: Path, seq: str, frames, max_frames=None):
    out = root / f"prep_{seq}"
    (out / "scans" / seq).mkdir(parents=True)
    (out / "frame_index").mkdir()
    rows = ["frame,usable,kept,sample_5m"] + [f"{f},1,1,{int(f % 2 == 0)}" for f in frames]
    (out / "frame_index" / f"{seq}.csv").write_text("\n".join(rows) + "\n")
    (out / "manifest.json").write_text(json.dumps({"settings": {"max_frames": max_frames, "keep_every_m": 2.5}}))


def output(root: Path, seq: str, manifest: dict, frames):
    out = root / f"out_{seq}_{manifest.get('kind', manifest.get('teacher'))}" / seq
    out.mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps(manifest))
    for f in frames:
        (out / f"{f:010d}.npz").write_bytes(b"")


def test_status_per_drive_and_the_next_notebook(tmp_path, capsys):
    prepared(tmp_path, D0002, range(20))
    output(tmp_path, D0002, {"teacher": "road"}, range(0, 20, 2))
    prepared(tmp_path, D0006, range(0, 400, 10))
    output(tmp_path, D0006, {"kind": "eval_gt", "layers": ["ground_z", "occupied"]}, range(0, 400, 20))
    rows = {r["drive"]: r for r in paper_status.main(["--input-root", str(tmp_path)])}
    assert rows[D0002]["road_labels"] == {"frames": 10, "of": 10} and rows[D0002]["h3_ready"]
    assert rows[D0002]["next"] == "notebook 02 (detector; object models only)"
    gt = rows[D0006]["eval_gt"]
    assert gt["frames"] == 20 and gt["in_part"] == 20 - 11          # frames 0-202 lie near a train drive's route
    assert not gt["new_layers"] and not rows[D0006]["h3_ready"] and "notebook 06 again" in rows[D0006]["next"]
    assert rows[D0009]["prep"] is None and rows[D0009]["next"] == "notebook 01 (data-prep)"
    assert "TRIAL" not in capsys.readouterr().out


def test_a_trial_data_prep_is_flagged(tmp_path, capsys):
    prepared(tmp_path, D0009, range(10), max_frames=200)
    rows = {r["drive"]: r for r in paper_status.main(["--input-root", str(tmp_path)])}
    assert rows[D0009]["next"].startswith("notebook 01 again") and not rows[D0009]["h3_ready"]
    assert "TRIAL" in capsys.readouterr().out
