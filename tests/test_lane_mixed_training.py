"""Mixed lane-only training (branch lanes/ego-lane-1): a KITTI-360 drive and a KITTI raw drive train the lane path
together (train_student.py --input-root/--dataset-map + --kitti-raw --raw-sequence), each drive with its own split and
its own lane-label folder, balanced per epoch. The run records the splits per drive; predict.py --split-part finds a
drive's part through them. Refused: a mixed run that would train the free-space model, a missing --raw-sequence, and
a drive that two splits name."""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def test_balance_repeats_the_smaller_drives_frames():
    import train_student
    a, b = torch.utils.data.TensorDataset(torch.arange(3)), torch.utils.data.TensorDataset(torch.arange(5))
    out, n = train_student.balance([a, b])
    assert n == 5 and [len(s) for s in out] == [5, 5] and out[1] is b
    assert [int(out[0][i][0]) for i in range(5)] == [0, 1, 2, 0, 1]


def test_names_drive():
    import train_student
    assert train_student.names_drive({"name": "r", "sequence": "d1", "rule": {}}, "d1")
    assert not train_student.names_drive({"name": "r", "sequence": "d1", "splits": {}}, "d2")
    assert train_student.names_drive({"name": "p", "train": ["d1"], "test": ["d2"]}, "d2")
    assert not train_student.names_drive({"name": "p", "train": ["d1"]}, "d3")


@pytest.fixture(scope="module")
def mixed(tmp_path_factory):
    """A KITTI-360 dev sample and a KITTI raw drive, each labelled by the lane teacher into its own folder; an E0c-like
    checkpoint (stub backbone) to start from; a drive-level split for the KITTI-360 drive and a rule split for the raw
    one."""
    from kitti360_fixtures import SEQ, make_fake_kitti360
    from test_kitti_raw import DRIVE, lane_drive
    import run_lane_teacher
    from ocgf.datasets.prepare_kitti360 import PrepConfig, run_all
    from ocgf.models.student import Student
    from ocgf.training.experiment import load_config, resolve
    from ocgf.training.train import trainable_state

    tmp = tmp_path_factory.mktemp("mixed")
    paths = make_fake_kitti360(tmp / "k360", n_frames=40)
    cfg = PrepConfig(sequence=SEQ, input_root=paths["input_root"], out_dir=tmp / "k360" / "out",
                     scratch_dir=tmp / "k360" / "scratch", sources=paths["sources"], min_future_m=20.0, n_overlays=0,
                     dev_frames=12)
    run_all(cfg, log=lambda msg: None)
    with zipfile.ZipFile(cfg.out_dir / "dev_sample.zip") as z:
        z.extractall(tmp / "k360")
    dmap = tmp / "k360" / "dev_sample" / "dataset_map.yaml"
    run_lane_teacher.main(["--dataset-map", str(dmap), "--out", str(tmp / "lanes_k360"), "--all-frames", "--qa", "0",
                           "--max-frames", "3"])
    lane_drive(tmp / "raw")
    for frames in ("30-31", "95-95"):
        run_lane_teacher.main(["--kitti-raw", str(tmp / "raw"), "--sequence", DRIVE, "--out", str(tmp / "lanes_raw"),
                               "--frames", frames, "--all-frames", "--qa", "0", "--track-yaw-deg", "0"])
    e0 = load_config(REPO / "configs" / "student" / "e0_concat.yaml")
    e0["model"]["backbone"] = "stub"
    (tmp / "e0" / "ckpt").mkdir(parents=True)
    torch.manual_seed(0)
    torch.save({"model": trainable_state(Student(resolve(e0).model)), "epoch": 0, "epochs": 1},
               tmp / "e0" / "ckpt" / "last.pt")
    splits = tmp / "splits"
    splits.mkdir()
    (splits / "k360_lanes.json").write_text(json.dumps({"name": "k360_lanes", "train": [SEQ]}))
    (splits / "raw_lanes.json").write_text(json.dumps({"name": "raw_lanes", "sequence": DRIVE, "rule": {
        "kind": "distance", "fractions": [0.8, 0.2], "names": ["train", "val"], "buffer_m": 10.0, "revisit_m": 0.0}}))
    return {"tmp": tmp, "dmap": dmap, "seq": SEQ, "raw": DRIVE, "splits": splits}


def _args(m, out, *extra, config="l1_lanes_frozen.yaml"):
    return ["--config", str(REPO / "configs" / "student" / config), "--out", str(out),
            "--dataset-map", str(m["dmap"]), "--kitti-raw", str(m["tmp"] / "raw"),
            "--lane-labels", str(m["tmp"] / "lanes_k360"), str(m["tmp"] / "lanes_raw"),
            "--split", str(m["splits"] / "k360_lanes.json"), str(m["splits"] / "raw_lanes.json"),
            "--records", str(m["tmp"] / "records"), "--init-from", str(m["tmp"] / "e0"), "--backbone", "stub",
            "--workers", "0", "--batch-size", "1", "--device", "cpu", *extra]


def test_a_mixed_run_trains_the_lane_path_on_both_drives(mixed, monkeypatch):
    import train_student
    m = mixed
    out = m["tmp"] / "run"
    train_student.main(_args(m, out, "--raw-sequence", m["raw"], "--balance-drives", "--smoke", "2"))
    man = json.loads((out / "manifest.json").read_text())
    assert man["dataset"] == "kitti_raw+kitti360" and man["road_labels"] is None and man["balance_drives"] is True
    assert man["split"] == ["k360_lanes", "raw_lanes"]
    assert man["splits_by_drive"] == {m["seq"]: "k360_lanes", m["raw"]: "raw_lanes"}
    assert set(man["split_resolved"]) == {"raw_lanes"} and man["split_resolved"]["raw_lanes"]["splits"]["val"]
    k360, raw = man["frames"][m["seq"]], man["frames"][m["raw"]]
    assert k360["train"] == 3 and k360["val"] == 0 and raw == {"train": 2, "val": 1, "train_balanced": 3}
    assert k360["train_balanced"] == 3
    assert set(man["lane_labels"]) == {m["seq"], m["raw"]}
    assert man["lane_labels"][m["raw"]]["source"] == str(m["tmp"] / "lanes_raw" / m["raw"])
    log = (out / "train.log").read_text()
    assert "balanced drives: each gives 3 training samples" in log and "lane path only" in log
    assert (out / "ckpt" / "last.pt").exists()

    import predict                                                  # a demo of the run on the raw drive's val part
    monkeypatch.setattr(predict, "SPLITS_DIR", m["splits"])
    from ocgf.datasets.splits import from_ranges
    val = predict.run_split_frames(out, m["raw"], "val")
    assert len(val) and np.array_equal(val, from_ranges(man["split_resolved"]["raw_lanes"]["splits"]["val"]))
    with pytest.raises(SystemExit, match="not in the 'val' part"):  # drive 0000-like: training only, no demo frames
        predict.run_split_frames(out, m["seq"], "val")
    with pytest.raises(SystemExit, match="not trained in this run"):
        predict.run_split_frames(out, "2013_05_28_drive_0009_sync", "val")


def test_mixed_runs_refuse_what_they_cannot_do(mixed):
    import train_student
    m = mixed
    with pytest.raises(SystemExit, match="--raw-sequence"):
        train_student.main(_args(m, m["tmp"] / "r1"))
    with pytest.raises(SystemExit, match="lane path only"):         # the free-space model never trains on KITTI raw
        train_student.main(_args(m, m["tmp"] / "r2", "--raw-sequence", m["raw"], config="l1_lanes.yaml"))
    both = m["splits"] / "both.json"
    both.write_text(json.dumps({"name": "both", "train": [m["seq"]]}))
    args = _args(m, m["tmp"] / "r3", "--raw-sequence", m["raw"])
    i = args.index("--split")
    args[i + 1:i + 3] = [str(m["splits"] / "k360_lanes.json"), str(both)]
    with pytest.raises(SystemExit, match="more than one split"):
        train_student.main(args)
