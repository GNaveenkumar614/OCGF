"""The paper pipeline (decided 2026-12-05): every step of the final run on one machine, resumable, from one config.

  config.py   configs/paper/pipeline_v1.yaml: machine, data, teachers, training, evaluation, gates, run matrix
  layout.py   where everything lives under <root>/<name>/ (numbered step folders, explicit paths)
  machine.py  what the machine has (OS, GPUs and memory, CPUs, disk), detected at start and recorded
  state.py    state.json (pinned commit, gate approvals, job history) and done markers (one per finished job)
  jobs.py     the job graph: one job per step x drive / run x seed / evaluation, with its command and dependencies
  runner.py   runs ready jobs as subprocesses (one per GPU, a few on CPU), logs each, marks finished ones done
  tasks.py    small jobs of the pipeline itself (downloads, unpacking packages, input and weight checks)

Each job calls one of the repo's scripts with explicit paths; the scripts resume themselves (atomic writes, progress
checkpoints, training checkpoints), and a job counts as done only once its command finished and its outputs passed
a check, recorded in a done marker that also holds the command's signature: a changed command (another epoch count,
more QA figures) makes the job run again, resuming where its outputs stand. Nothing here imports ocgf.teachers.
"""
