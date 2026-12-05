"""Student training loop: seeded, mixed precision on GPU, checkpoints, automatic resume, a time budget.

Checkpoints (<out>/ckpt/last.pt, with ckpt/progress.json naming the last finished epoch) hold everything but the
frozen backbone (reloaded from torch.hub), so a run that stops (a Kaggle session's 12 h limit, a crash, a pre-empted
machine) resumes where it left off:
  - at every epoch end;
  - inside an epoch every cfg.checkpoint_minutes (0: off), with the step reached, the running loss sums and the RNG
    states ("partial"), so a resumed run continues at that step;
  - when the process gets SIGTERM or SIGINT (a spot machine being reclaimed, Ctrl-C): after the current step.
Each epoch's frame order is a permutation drawn from (seed, epoch) alone (EpochSampler), so a run resumed mid-epoch
trains on exactly the frames it would have seen. Every save first moves the previous checkpoint to ckpt/prev.pt; if
last.pt cannot be read, the run resumes from prev.pt. A checkpoint trained with another configuration is refused
(run-control settings such as epochs, time budget, workers and checkpoint interval may change).

The validation loss, if a validation set is given, is measured against the teachers' pseudo-labels: it shows whether
training converges and is never a reported metric or used for model selection (CLAUDE.md: never evaluate against
pseudo-labels).
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import signal
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .data import collate, previous_inputs, to_device
from .losses import LossWeights, student_loss

FROZEN_PREFIX = "camera.backbone."
RUN_CONTROL = ("epochs", "time_budget_hours", "checkpoint_minutes", "num_workers", "log_every")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 30
    batch_size: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 200
    num_workers: int = 4
    amp: bool = True
    log_every: int = 50
    time_budget_hours: float = 11.0
    checkpoint_minutes: float = 0.0          # checkpoints inside an epoch this often (0: at epoch ends only)

    @classmethod
    def from_dict(cls, d: dict | None) -> TrainConfig:
        return cls(**dict(d or {}))

    def to_dict(self) -> dict:
        return asdict(self)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _worker_init(worker_id: int) -> None:
    np.random.seed(torch.initial_seed() % 2 ** 32)          # each worker its own numpy stream


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, seed: int):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                                       collate_fn=collate, worker_init_fn=_worker_init, generator=g,
                                       drop_last=shuffle and len(dataset) >= batch_size,
                                       pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)


class EpochSampler(torch.utils.data.Sampler):
    """A fresh permutation of the dataset per epoch, drawn from (seed, epoch) only, so it does not depend on what ran
    before; set_epoch(epoch, start) skips the first `start` indices (a run resumed in the middle of an epoch)."""

    def __init__(self, n: int, seed: int):
        self.n, self.seed, self.epoch, self.start = n, seed, 0, 0

    def set_epoch(self, epoch: int, start: int = 0) -> None:
        self.epoch, self.start = epoch, start

    def order(self, epoch: int) -> list[int]:
        g = torch.Generator()
        g.manual_seed(self.seed * 1_000_003 + epoch)
        return torch.randperm(self.n, generator=g).tolist()

    def __iter__(self):
        return iter(self.order(self.epoch)[self.start:])

    def __len__(self) -> int:
        return max(self.n - self.start, 0)


def make_train_loader(dataset, batch_size: int, num_workers: int, seed: int):
    sampler = EpochSampler(len(dataset), seed)
    g = torch.Generator()
    g.manual_seed(seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=sampler, num_workers=num_workers,
                                         collate_fn=collate, worker_init_fn=_worker_init, generator=g,
                                         drop_last=len(dataset) >= batch_size, pin_memory=torch.cuda.is_available(),
                                         persistent_workers=num_workers > 0)
    return loader, sampler


def warmup_cosine(total_steps: int, warmup_steps: int):
    def factor(step: int) -> float:
        warm = min(1.0, (step + 1) / max(warmup_steps, 1))
        return warm * 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / max(total_steps, 1)))
    return factor


def trainable_state(model) -> dict:
    return {k: v for k, v in model.state_dict().items() if not k.startswith(FROZEN_PREFIX)}


def load_trainable_state(model, state: dict, allow_missing: tuple = ()) -> None:
    """Load a checkpoint's state; the frozen backbone (and parameters under allow_missing prefixes, e.g. a lane path
    the checkpoint's model did not have) may be missing."""
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith((FROZEN_PREFIX,) + tuple(allow_missing))]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not match the model: missing {missing[:5]}, unexpected {unexpected[:5]}")


def save_checkpoint(path: Path, **state) -> None:
    """Write `path` atomically, keeping the previous checkpoint as prev.pt beside it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    if path.exists():
        os.replace(path, path.with_name("prev.pt"))
    os.replace(tmp, path)                                    # a killed run never leaves a half-written file


def load_checkpoint(path: Path, log=print) -> dict | None:
    """last.pt, or prev.pt when last.pt is missing (killed between the two renames) or unreadable; None if neither."""
    for p in (path, path.with_name("prev.pt")):
        if not p.exists():
            continue
        try:
            return torch.load(p, map_location="cpu", weights_only=False)
        except Exception as err:                             # a truncated or corrupt file
            log(f"checkpoint {p} cannot be read ({type(err).__name__}: {err}); trying the previous one")
    return None


def _run_config(config):
    """The configuration without its run-control settings, which may change between sessions."""
    if not isinstance(config, dict):
        return config
    c = copy.deepcopy(config)
    for key in RUN_CONTROL:
        (c.get("train") or {}).pop(key, None)
    return json.loads(json.dumps(c, sort_keys=True, default=str))


def check_same_config(saved, current) -> None:
    if saved is None or current is None:
        return
    if _run_config(saved) != _run_config(current):
        raise RuntimeError("the checkpoint in this output folder was trained with another configuration; use another "
                           "--out (or delete the folder) instead of resuming it")


def _rng_state() -> dict:
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class StopSignal:
    """Records SIGTERM/SIGINT instead of dying, so the loop can checkpoint and leave after the current step."""

    def __init__(self):
        self.received, self._old = None, {}

    def __enter__(self):
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT):
                try:
                    self._old[sig] = signal.signal(sig, self._handle)
                except (ValueError, OSError):
                    pass
        return self

    def _handle(self, signum, frame):
        self.received = signal.Signals(signum).name

    def __exit__(self, *exc):
        for sig, old in self._old.items():
            signal.signal(sig, old)
        return False


def previous_outputs(model, batch: dict, amp: bool, device):
    """The model's outputs on the batch's paired earlier frames (temporal consistency), without gradients; None when
    the batch has no pairs."""
    if "has_prev" not in batch or not bool(batch["has_prev"].any()):
        return None
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
        return model(previous_inputs(batch))


def _mean(sums: dict, n: int) -> dict:
    return {k: round(v / max(n, 1), 5) for k, v in sums.items()}


@torch.no_grad()
def evaluate_loss(model, loader, device, weights: LossWeights, amp: bool) -> dict:
    model.eval()
    sums, n = {}, 0
    for batch in loader:
        batch = to_device(batch, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            out = model(batch)
        total, parts = student_loss(out, batch, weights, previous_outputs(model, batch, amp, device))
        for k, v in {"loss": total, **parts}.items():
            sums[k] = sums.get(k, 0.0) + float(v)
        n += 1
    return _mean(sums, n)


def train(model, train_set, val_set, cfg: TrainConfig, weights: LossWeights, out_dir, device=None, seed: int = 0,
          smoke: int = 0, run_info: dict | None = None, log=print, stop: StopSignal | None = None) -> dict:
    """Train with resume from <out_dir>/ckpt/last.pt. smoke=N: N steps of one epoch, then a reload check.
    stop: an external StopSignal (tests); by default the loop installs its own for SIGTERM/SIGINT."""
    out_dir, t_start = Path(out_dir), time.time()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(seed)
    model.to(device)
    amp = cfg.amp and device.type == "cuda"
    loader, sampler = make_train_loader(train_set, cfg.batch_size, cfg.num_workers, seed)
    val_loader = make_loader(val_set, cfg.batch_size, False, cfg.num_workers, seed) if val_set is not None else None
    epochs = 1 if smoke else cfg.epochs
    steps_per_epoch = min(len(loader), smoke) if smoke else len(loader)
    total = epochs * steps_per_epoch
    optim = torch.optim.AdamW(model.trainable_parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, warmup_cosine(total, cfg.warmup_steps))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    n_params = sum(p.numel() for p in model.trainable_parameters())
    log(f"student {model.cfg.mode}: {n_params:,} trainable parameters on {device}; {len(train_set)} train frames, "
        f"{len(val_set) if val_set is not None else 0} val frames; {steps_per_epoch} steps per epoch, {epochs} epochs; "
        f"{'mixed precision' if amp else 'float32'}"
        + (f"; a checkpoint every {cfg.checkpoint_minutes:g} min inside epochs" if cfg.checkpoint_minutes else ""))

    last = out_dir / "ckpt" / "last.pt"
    start_epoch, start_step, partial = 0, 0, None
    ckpt = None if smoke else load_checkpoint(last, log)
    if ckpt is not None:
        check_same_config(ckpt.get("config"), (run_info or {}).get("config"))
        load_trainable_state(model, ckpt["model"])
        optim.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        if amp and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        partial = ckpt.get("partial")
        if partial:
            start_epoch, start_step = int(partial["epoch"]), int(partial["step"])
            if partial.get("rng"):
                _set_rng_state(partial["rng"])
        if int(ckpt.get("epochs", epochs)) != epochs:
            log(f"epochs changed from {ckpt.get('epochs')} to {epochs}: the cosine now ends at epoch {epochs}")
        log(f"resumed from {last}: {start_epoch} of {epochs} epochs done"
            + (f", epoch {start_epoch} at step {start_step} of {steps_per_epoch}" if partial else ""))

    def write_metrics(entry):
        with open(out_dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    def checkpoint(epoch_done: int, part: dict | None = None):
        save_checkpoint(last, model=trainable_state(model), optimizer=optim.state_dict(), scheduler=sched.state_dict(),
                        scaler=scaler.state_dict() if amp else None, epoch=epoch_done, epochs=epochs,
                        config=(run_info or {}).get("config"), partial=part)

    epoch_seconds, result = [], {"epochs_done": start_epoch, "epochs": epochs}
    stop = stop or StopSignal()
    with stop:
        for epoch in range(start_epoch, epochs):
            t_epoch, last_save = time.time(), time.time()
            model.train()
            first = start_step if epoch == start_epoch else 0
            sampler.set_epoch(epoch, first * cfg.batch_size)
            sums = dict(partial["sums"]) if partial and epoch == start_epoch else {}
            n = int(partial["n"]) if partial and epoch == start_epoch else 0
            since, wait, compute, tick = 0, 0.0, 0.0, time.time()
            for step, batch in enumerate(loader, start=first):
                if step >= steps_per_epoch:
                    break
                batch = to_device(batch, device)
                got = time.time()
                wait += got - tick
                optim.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    out = model(batch)
                loss, parts = student_loss(out, batch, weights, previous_outputs(model, batch, amp, device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at epoch {epoch} step {step}: "
                                             f"{ {k: float(v) for k, v in parts.items()} }")
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
                sched.step()
                for k, v in {"loss": loss, **parts}.items():
                    sums[k] = sums.get(k, 0.0) + float(v.detach())
                n += 1
                since += 1
                tick = time.time()
                compute += tick - got
                if step % cfg.log_every == 0 or step == steps_per_epoch - 1:
                    log(f"  epoch {epoch} step {step}/{steps_per_epoch}: " +
                        ", ".join(f"{name} {v:.4f}" for name, v in _mean(sums, n).items()) +
                        f" | lr {optim.param_groups[0]['lr']:.2e} | per step: data wait {wait / since:.2f} s, "
                        f"compute {compute / since:.2f} s")
                    since, wait, compute = 0, 0.0, 0.0
                due = cfg.checkpoint_minutes and time.time() - last_save >= 60 * cfg.checkpoint_minutes
                if not smoke and step + 1 < steps_per_epoch and (due or stop.received):
                    checkpoint(epoch - 1, {"epoch": epoch, "step": step + 1, "sums": sums, "n": n,
                                           "rng": _rng_state()})
                    last_save = time.time()
                    log(f"  checkpoint inside epoch {epoch} at step {step + 1}/{steps_per_epoch}")
                if stop.received:
                    break
            if stop.received and n < steps_per_epoch and not smoke:
                log(f"{stop.received} received: checkpointed, stopping; run again to resume")
                result["stopped_for_signal"] = stop.received
                break
            entry = {"epoch": epoch, "train": _mean(sums, n), "lr": optim.param_groups[0]["lr"],
                     "seconds": round(time.time() - t_epoch, 1)}
            if val_loader is not None:
                entry["val_loss_vs_teacher"] = evaluate_loss(model, val_loader, device, weights, amp)
            checkpoint(epoch)
            (last.parent / "progress.json").write_text(json.dumps({"epoch": epoch, "epochs": epochs}))
            write_metrics(entry)
            epoch_seconds.append(time.time() - t_epoch)
            result["epochs_done"] = epoch + 1
            log(f"epoch {epoch} done in {entry['seconds']:.0f} s: train {entry['train']}" +
                (f"; val loss vs teacher (debug only) {entry['val_loss_vs_teacher']}" if val_loader is not None else ""))
            partial = None
            if stop.received and not smoke:
                log(f"{stop.received} received: stopping after epoch {epoch}; run again to resume")
                result["stopped_for_signal"] = stop.received
                break
            elapsed = (time.time() - t_start) / 3600
            if elapsed + np.mean(epoch_seconds) / 3600 > cfg.time_budget_hours and epoch + 1 < epochs:
                log(f"time budget: {elapsed:.1f} h used of {cfg.time_budget_hours} h; stopping after epoch {epoch}, "
                    f"run again to resume")
                result["stopped_for_time"] = True
                break

    if smoke:                                                # the checkpoint must load into a fresh model
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        fresh = type(model)(model.cfg, backbone=getattr(getattr(model, "camera", None), "backbone", None))
        load_trainable_state(fresh, ckpt["model"])
        result["reload_check"] = "ok"
        log("smoke run: checkpoint reloads into a fresh model")
    result["finished"] = result["epochs_done"] >= epochs
    return result
