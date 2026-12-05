# Running the paper pipeline on an external GPU machine

This guide covers the final paper run on one machine: data download, data-prep, teachers, training, evaluation, figures, tables and the demo video. Everything is driven by `scripts/paper_pipeline.py` and configured in `configs/paper/pipeline_v1.yaml`.

The run can stop at any point: a crash, a reboot, a pre-empted spot instance or Ctrl-C. Running the same command again continues where it stopped. Training resumes from checkpoints taken inside epochs. The teachers and the ground-truth builder continue from the last finished frame.

## 1. What the machine needs

| | |
|---|---|
| OS | Linux (the run was designed and tested for it; tests also pass on Windows) |
| GPU | NVIDIA with CUDA, 16 GB or more per GPU (batch size 4 was set on 16 GB T4s; it never changes). Several GPUs train several seeds at once |
| Disk | about 300 GB free on one fast local disk: about 180 GB of downloaded zips (removable after data-prep), plus prepared data, labels, records and runs |
| Software | Python 3.10 or newer (developed on 3.12), git, internet access. `ffmpeg` is optional (demo `.mp4`; the `.gif` is always written) |
| Accounts | a KITTI-360 registration (accept its terms before downloading), and a Kaggle account with access to the private datasets below |

The KITTI-360 data is licensed CC BY-NC-SA 3.0, for non-commercial use only:
- keep it on private storage, and never put it in the repository or in a public bucket;
- figures in the paper may show it, with attribution.

## 2. Install

```bash
git clone https://github.com/GNaveenkumar614/OCGF.git && cd OCGF
git checkout paper/h3-robustness        # or the tag/commit chosen for the final run
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision           # the CUDA build matching the machine's driver: see pytorch.org
pip install -e ".[torch,viz,tools,dev]"
python -m pytest -q                     # about 2 minutes; everything must pass
```

Choose the pipeline root. Everything goes to `$ROOT/paper_v1/`:

```bash
export ROOT=/data/ocgf                  # a fast local disk with about 300 GB free
python scripts/paper_pipeline.py --root $ROOT machine
```

`machine` prints the operating system, the GPUs and their memory, the CPUs and the free disk. It warns about any GPU under 16 GB.

## 3. Put the inputs in place

The pipeline downloads the large KITTI-360 scan and `image_00` zips itself, from the official links in `configs/data_sources/kitti360.yaml`. The inputs in this section have no links in the repository, so place them by hand before the first run.

### Kaggle setup

Set up the Kaggle command line (installed with the `tools` extra) with your API token, the way the Kaggle documentation describes. The token stays on the machine and never goes into the repository.

### 3.1 KITTI-360 packages

Download each dataset as a zip into the packages folder. The pipeline's `packages` job unpacks every zip there once, and checks that each paper drive finds its calibration, poses, 3D boxes and (val/test drives) 3D semantics.

```bash
PKG=$ROOT/paper_v1/inputs/kitti360/packages
mkdir -p $PKG
kaggle datasets download nanimack/data-poses           -p $PKG    # vehicle poses (poses.txt per drive)
kaggle datasets download nanimack/data-3d-bboxes       -p $PKG    # 3D boxes (data_3d_bboxes/train/*.xml)
kaggle datasets download nanimack/data-2d-semantics-zip -p $PKG   # 2D semantics (only the road teacher's audit uses them)
kaggle datasets download greatgamedota/kitti360-3d-semantics -p $PKG   # accumulated 3D semantics (evaluation GT)
```

| Package | Kaggle page | Used for |
|---|---|---|
| poses | https://www.kaggle.com/datasets/nanimack/data-poses | every step: frame positions, future path of the road teacher |
| 3D boxes | https://www.kaggle.com/datasets/nanimack/data-3d-bboxes | evaluation GT, teacher-quality report, E3 oracle inputs |
| 2D semantics | https://www.kaggle.com/datasets/nanimack/data-2d-semantics-zip | the road teacher's audit only (reported, never used to train or tune) |
| 3D semantics | https://www.kaggle.com/datasets/greatgamedota/kitti360-3d-semantics | the semantic-window rule of val/test drives and the evaluation GT (ground truth only, never a model input) |
| OXTS | https://www.kaggle.com/datasets/nanimack/data-poses-oxts | **not needed here**: the revisit exclusions in `configs/splits/kitti360_paper_v1_frames.json` were computed from it and are already frozen |

### 3.2 Calibration

None of the datasets above contains the calibration. Use one of these:

- **Official (preferred):** download `calibration.zip` (3 KB) from the KITTI-360 download page and put it in `$PKG`.
- **From the Kaggle starter** (`pzelner6900/kitti-360-prepared-dataset`): fetch only its three calibration files. Check their exact paths first with `kaggle datasets files pzelner6900/kitti-360-prepared-dataset | grep calibration`:

```bash
CAL=$ROOT/paper_v1/inputs/kitti360/calibration
mkdir -p $CAL
for f in perspective.txt calib_cam_to_velo.txt calib_cam_to_pose.txt; do
  kaggle datasets download pzelner6900/kitti-360-prepared-dataset -f KITTI360/calibration/$f -p $CAL
done
ls $CAL                                  # unzip any file that arrived as <name>.zip
```

### 3.3 The MTrans teacher of record

The 50-epoch checkpoint from https://www.kaggle.com/code/nanimack/03-mtrans-teacher/output is the object teacher of record. It is reused as is and never retrained.

```bash
kaggle kernels output nanimack/03-mtrans-teacher -p /tmp/mtrans_out
cat /tmp/mtrans_out/mtrans_v1/ckpt/progress.json     # must say 50 of 50 epochs (the learning rate annealed to zero)
mkdir -p $ROOT/paper_v1/inputs/weights/mtrans_v1
cp /tmp/mtrans_out/mtrans_v1/ckpt/last.pt $ROOT/paper_v1/inputs/weights/mtrans_v1/last.pt
sha256sum $ROOT/paper_v1/inputs/weights/mtrans_v1/last.pt
```

Pin the checkpoint: put the hash into `data.mtrans_checkpoint_sha256` in `configs/paper/pipeline_v1.yaml`. The `weights` job then refuses any other file.

The `weights` job also fetches the DINOv2 (ViT-S and ViT-g) and Faster R-CNN weights into the torch cache at the start, so a missing weight fails in minutes rather than hours into the run.

### 3.4 KITTI raw drive 0042 (only with `lanes.enabled: true`)

Download `2011_10_03_drive_0042_sync` and the `2011_10_03` calibration files from the official KITTI raw page. Unpack them into `$ROOT/paper_v1/inputs/kitti_raw/`.

## 4. Configure the run

Everything is set in `configs/paper/pipeline_v1.yaml`; each entry carries a comment.

- **`runs`, the run matrix:**
  - core runs are `enabled: true` (E0a/b/c, E1, E2, the three E4 arms); optional runs are `false` (E3 oracle arms, the pseudo-label threshold ablation, A1–A3, S3);
  - an entry may list its own `seeds`;
  - a flag can change between runs: the next run adds the new jobs and keeps the finished ones. Switching a run off never deletes its outputs.
- **`machine`:**
  - `gpus: auto` uses every visible GPU, or give a list such as `[0, 1]`;
  - set `preemptible: true` on a spot instance: training then checkpoints every 10 minutes instead of every 30;
  - `cpu_jobs` and `net_jobs` set how many CPU jobs and downloads run beside the GPU jobs.
- **`data.zips`:**
  - `download`: whole zips first, resumable, about 165 GB for the seven drives;
  - `remote`: data-prep reads only the kept frames over HTTP;
  - `auto`: decided per zip;
  - `delete_zips_after_prep: true` frees the space once a drive is prepared.
- **`evaluation`:**
  - `perturbation_set` points to `configs/eval/e5_h3_v1.yaml` (initial phase: `rings=4` and `blur=3`; switch `rings=2` and `patches=4` on there);
  - `e5_runs` lists the runs evaluated under those perturbations.
- **`gates`:** the four human checks (section 6). Setting one to `false` skips it.

The pipeline pins the git commit it first runs with, and refuses a working tree with uncommitted changes. So commit every config change, and push it, so the commit exists on GitHub. A later run on a newer commit needs `--allow-commit-change`; each switch is recorded in `$ROOT/paper_v1/state/state.json`.

## 5. Run

Look first, then start it inside `tmux` or `screen` so it survives a closed SSH session:

```bash
python scripts/paper_pipeline.py --root $ROOT run --dry-run | less      # every command, nothing is started
tmux new -s ocgf
python scripts/paper_pipeline.py --root $ROOT run
```

The jobs, in order:

| Stage | Jobs | Folder |
|---|---|---|
| inputs | downloads, `packages` (unpack and check), `weights` | `inputs/` |
| prep | data-prep for drives 0000, 0002, 0004, 0005, 0006, 0009 and 0010 (a frame every 2.5 m) | `01_prep/<drive>/` |
| teachers | 2D detector, MTrans per drive (oracle inputs if E3 is on), teacher-quality report (val/test), road labels (train drives), evaluation GT (val/test) | `02_…` to `06_…` |
| records | one BEV-records folder per input/target setting | `07_records/` |
| timing | one epoch of `e0_concat`, to choose EPOCHS | `07_runs/_timing_e0_concat/` |
| train | every enabled run × seed | `07_runs/paper_<config>_s<seed>/` |
| eval | val: clean, E5 for `e5_runs`, post-hoc for `e1_posthoc`; after `freeze`, the same on test | `08_eval/<run>_s<seed>/<part>/<clean\|rings4\|blur3>/` |
| report | aggregation over seeds, figures and LaTeX tables, demo video | `09_aggregate/`, `10_figures/`, `11_demo/` |

Each job writes `logs/<job>.log`. While it runs, `status` in a second shell shows every stage's progress and the jobs that are ready, waiting at a gate or failed:

```bash
python scripts/paper_pipeline.py --root $ROOT status
```

## 6. The four gates

The run stops at each gate and prints what to check and the command that lets it continue.

| Gate | When | What to check | Continue with |
|---|---|---|---|
| `prep_review` | every drive prepared | `01_prep/<drive>/report/report.md`: image/scan gap under 20 ms, 64 rings, LiDAR overlays aligned on the images | `approve prep_review` |
| `teacher_review` | road labels, evaluation GT and objects done | the audit numbers in `05_road_labels/<drive>/manifest.json`, the QA images in `05_road_labels/*/qa` and `06_eval_gt/*/qa`, `04_teacher_quality/*.json`, the MTrans summaries in `04_objects/*/*.manifest.json` | `approve teacher_review` |
| `epochs` | the timing epoch done | `status` prints the epoch time and the GPU hours of 10–50 epochs for all enabled runs | `approve epochs --value N` (one value for every run) |
| `freeze` | every val evaluation done | `09_aggregate/val/results.md`. From here no configuration changes: the test drives are evaluated once | `approve freeze` |

All four take `python scripts/paper_pipeline.py --root $ROOT` first, for example `python scripts/paper_pipeline.py --root $ROOT approve epochs --value 40`. Run `run` again after each approval.

## 7. Stops, failures, changes

- **Stop:** press Ctrl-C, or send SIGTERM to the pipeline. It passes the stop on to its jobs: training checkpoints after its current step, and a job still running after 10 minutes is killed. Run `run` again to continue. After a reboot or a lost machine, just run `run` again.
- **A failed job:** the run prints the end of its log and carries on with everything that does not depend on it. Fix the cause and run `run` again; the job resumes from its outputs.
- **Redo jobs:** `reset '<pattern>'` (for example `reset 'eval/*/val/*'`) forgets their done markers but leaves their outputs. They run again and resume.
- **Change a setting:** a job whose command changes (another epoch count, more QA figures) runs again by itself, resuming from what is there.
- **Disk:** no new job starts while the root has less than `machine.min_free_gb` free.

## 8. What comes out

| Path | Contents |
|---|---|
| `09_aggregate/<part>/results.md` | the tables below as text:<br>• mean ± std over seeds of each headline metric;<br>• how far the gate's camera weight w_C moves from clean;<br>• paired block-bootstrap intervals for each arm against fixed fusion, each arm's drop under a perturbation, that drop against fixed fusion's drop, and each arm under a perturbation against clean camera-only |
| `10_figures/figures/*.pdf` | risk–coverage, reliability, robustness, gate weight by Q bin, distance bands, qualitative BEV panels (frames chosen by the rule written in `10_figures/manifest.json`) |
| `10_figures/tables/*.tex` | dataset, main results, H3, regions, ablations (ORACLE rows marked) |
| `11_demo/<run>/demo.gif` (and `.mp4`) | the demo on the first test drive |
| `logs/`, `state/` | every job's log, the pinned commit, the machine, the gate approvals and each job's finish time and command |

To bring the results back, copy `09_aggregate/`, `10_figures/`, `11_demo/`, `logs/` and `state/`. These hold no KITTI-360 data. Leave `inputs/`, `01_prep/`, `05_…`, `06_…` and `07_records/` on the machine: they are data.

Every number in the paper comes from these files and from the test drives. Starter-split results are debugging numbers and never go into the paper.

## 9. If something goes wrong

| Message | Cause and fix |
|---|---|
| `inputs missing under …/inputs/kitti360` | a package is missing, or unpacked into an unexpected layout. The message lists what each drive lacks; place the zip in `packages/` and run again |
| `MTrans teacher not found` / `sha256 … differs` | section 3.3: copy the 50-epoch `last.pt`, and check the hash you pinned |
| `the working tree has uncommitted changes` | commit (and push) the change, or pass `--allow-dirty` for a test run |
| `pinned to commit …` | the code moved on: check out the pinned commit, or pass `--allow-commit-change` (recorded) |
| `EPOCHS is not set` | approve the `epochs` gate, or set `training.epochs` in the config |
| a GPU memory warning | under 16 GB per GPU the batch of 4 may not fit; use a larger GPU, since the batch size is part of the fair comparison |
