"""Train any model on any of the supported data shapes under one contract.

>>> res = mlpilot.dl.train(df, target="churn", architecture="ft_transformer", epochs=30,
...                        checkpoint_dir="ckpt", resume=True, callbacks=[print])
>>> res.metrics          # best validation metrics
>>> res.model.save("churn-dl")

* mixed precision and gradient clipping on CUDA; AdamW / Adam / SGD; cosine, plateau or one-cycle;
* early stopping on any validation metric, with the best weights restored at the end;
* a checkpoint every epoch (``last.pt``, ``best.pt``: model, optimiser, scheduler, scaler, RNG and
  history), written atomically; ``resume=True`` continues exactly where a run stopped;
* ``torchrun --nproc_per_node=N`` gives DistributedDataParallel (NCCL on GPUs, Gloo on CPUs);
* per-epoch memory (peak GPU memory, process RSS), throughput and learning rate in the history;
* a manifest with everything needed to reproduce the run (spec, data fingerprint, versions, seed).
"""

from __future__ import annotations

import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .architectures import COMPATIBLE, DEFAULT_FOR, build
from .data import Prepared, prepare
from .devices import MemoryMonitor, select_device
from .model import DLModel
from .spec import TrainSpec


class StopTraining(Exception):
    """Raise from a callback to stop training (e.g. an HPO pruner)."""


@dataclass
class TrainResult:
    model: DLModel
    history: list
    metrics: dict
    best_epoch: int
    device: str
    seconds: float
    checkpoint_dir: str | None
    manifest: dict = field(default_factory=dict)
    stopped_early: bool = False
    events: list = field(default_factory=list)       # out-of-memory retries, skipped steps, divergence, LR changes

    def __repr__(self) -> str:
        m = ", ".join(f"{k}={v:.4g}" for k, v in self.metrics.items() if isinstance(v, (int, float)))
        return f"TrainResult({self.model.architecture} on {self.device}: {m}; best epoch {self.best_epoch}, {self.seconds:.1f}s)"


def _seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def metrics_for(task: str, out: np.ndarray, y: np.ndarray, encoder) -> dict:
    """Validation metrics in the target's own units."""
    m: dict = {}
    if task == "classification":
        z = out - out.max(axis=1, keepdims=True)
        p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        pred = p.argmax(axis=1)
        m["accuracy"] = float((pred == y).mean())
        try:
            from sklearn.metrics import f1_score, log_loss, roc_auc_score
            m["f1"] = float(f1_score(y, pred, average="macro"))
            k = p.shape[1]
            if len(np.unique(y)) == k:
                m["auc"] = float(roc_auc_score(y, p[:, 1]) if k == 2 else roc_auc_score(y, p, multi_class="ovr"))
            m["log_loss"] = float(log_loss(y, np.clip(p, 1e-7, 1), labels=list(range(k))))
        except Exception:  # noqa: BLE001 - sklearn missing or a degenerate split
            pass
    else:
        pred, true = encoder.decode_y(out.reshape(-1)), encoder.decode_y(y.reshape(-1))
        err = pred - true
        m["rmse"] = float(np.sqrt(np.mean(err ** 2)))
        m["mae"] = float(np.mean(np.abs(err)))
        var = float(np.var(true))
        m["r2"] = float(1 - np.mean(err ** 2) / var) if var > 0 else 0.0
    return m


def _monitor(spec: TrainSpec) -> tuple[str, str]:
    mon = spec.config.monitor
    if mon in ("auto", "", None):
        mon = "val_loss"
    lower = any(x in mon for x in ("loss", "rmse", "mae"))
    return mon, "min" if lower else "max"


def _np_state() -> list:
    """NumPy's RNG state as plain values (a checkpoint must load with ``weights_only=True``)."""
    name, keys, pos, has_gauss, cached = np.random.get_state()  # type: ignore[misc]
    return [str(name), [int(k) for k in keys], int(pos), int(has_gauss), float(cached)]


def _py_state() -> list:
    ver, internal, gauss = random.getstate()
    return [int(ver), [int(i) for i in internal], gauss]


def _atomic_save(obj, path: Path):
    import torch
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(data, spec: TrainSpec | dict | None = None, *, target: str | None = None, validation=None, model=None,
          checkpoint_dir=None, resume: bool = False, callbacks=(), prepared: Prepared | None = None, verbose: bool = False,
          **overrides) -> TrainResult:
    """Train a deep-learning model (see the module docstring). ``data`` is a table with ``target``,
    or arrays ``(X, y)``. ``model`` may be an ``nn.Module`` or ``f(input_shape, n_outputs)`` instead
    of a named architecture (such models train and predict, but only registered ones save)."""
    spec = TrainSpec.build(spec, target=target, **overrides)
    if spec.backend == "keras":
        from .keras_backend import train_keras
        return train_keras(data, spec, validation=validation, checkpoint_dir=checkpoint_dir, callbacks=callbacks, prepared=prepared)
    import torch
    from torch import nn
    cfg = spec.config
    t0 = time.time()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    distributed = world > 1
    device = select_device(spec.resources.device, min_free_gb=spec.resources.min_free_gb)
    if distributed and not torch.distributed.is_initialized():
        torch.distributed.init_process_group("nccl" if device.startswith("cuda") else "gloo")
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    _seed(cfg.seed)
    prep = prepared or prepare(data, spec.target, task=spec.task, val_fraction=cfg.val_fraction, seed=cfg.seed, validation=validation)
    enc = prep.encoder
    if model is not None:
        arch = getattr(model, "__name__", type(model).__name__) if not isinstance(model, str) else model
        net = model(prep.input_shape, prep.n_outputs) if callable(model) and not isinstance(model, nn.Module) else model
    else:
        arch = spec.architecture if spec.architecture != "auto" else DEFAULT_FOR[enc.kind]
        if arch in {a for s in COMPATIBLE.values() for a in s} and arch not in COMPATIBLE[enc.kind]:
            raise ValueError(f"{arch!r} doesn't take {enc.kind} data {prep.input_shape}; use one of {sorted(COMPATIBLE[enc.kind])}")
        net = build(arch, prep.input_shape, prep.n_outputs, **spec.params)
    net = net.to(device)
    core = net
    if distributed:
        net = nn.parallel.DistributedDataParallel(net, device_ids=[torch.device(device).index] if device.startswith("cuda") else None)

    xtr, ytr = torch.from_numpy(prep.x_train), torch.from_numpy(prep.y_train)
    xva, yva = torch.from_numpy(prep.x_val), torch.from_numpy(prep.y_val)
    ds = torch.utils.data.TensorDataset(xtr, ytr)
    sampler: torch.utils.data.distributed.DistributedSampler | None = torch.utils.data.distributed.DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=cfg.seed) if distributed else None
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    loader = torch.utils.data.DataLoader(ds, batch_size=cfg.batch_size, shuffle=sampler is None, sampler=sampler, generator=g,
                                         num_workers=cfg.num_workers, drop_last=len(ds) > cfg.batch_size and enc.kind == "tabular")
    if enc.task == "classification":
        loss_fn: nn.Module = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    else:
        loss_fn = nn.HuberLoss() if cfg.loss == "huber" else nn.MSELoss()
    params = [p for p in net.parameters() if p.requires_grad]
    opt = {"adamw": lambda: torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay),
           "adam": lambda: torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay),
           "sgd": lambda: torch.optim.SGD(params, lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay, nesterov=True)}[cfg.optimizer]()
    steps = max(1, len(loader))
    sched = {"cosine": lambda: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs)),
             "plateau": lambda: torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, cfg.patience // 2)),
             "onecycle": lambda: torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, epochs=cfg.epochs, steps_per_epoch=steps),
             "none": lambda: None}[cfg.scheduler]()
    use_amp = cfg.amp and device.startswith("cuda")
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    mon, mode = _monitor(spec)
    better = (lambda a, b: a < b) if mode == "min" else (lambda a, b: a > b)

    history: list[dict] = []
    best_val, best_state, best_epoch, bad, start = None, None, -1, 0, 0
    ck = Path(checkpoint_dir) if checkpoint_dir else None
    if ck:
        ck.mkdir(parents=True, exist_ok=True)
    if ck and resume and (ck / "last.pt").exists():
        st = torch.load(ck / "last.pt", map_location=device, weights_only=True)   # tensors and plain values only: loading runs no code
        core.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        if sched is not None and st.get("scheduler"):
            sched.load_state_dict(st["scheduler"])
        if st.get("scaler"):
            scaler.load_state_dict(st["scaler"])
        history, best_val, best_epoch, bad, start = st["history"], st["best_val"], st["best_epoch"], st["bad"], st["epoch"] + 1
        best_state = torch.load(ck / "best.pt", map_location="cpu", weights_only=True) if (ck / "best.pt").exists() else None
        torch.set_rng_state(st["rng"]["torch"])
        name, keys, pos, has_gauss, cached = st["rng"]["numpy"]
        np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
        ver, internal, gauss = st["rng"]["python"]
        random.setstate((ver, tuple(internal), gauss))
        g.set_state(st["rng"]["loader"])
        if verbose and rank == 0:
            print(f"resumed after epoch {st['epoch']}")
    mem = MemoryMonitor(device)
    stopped = False
    events: list[dict] = []
    batch_size = cfg.batch_size
    diverged = 0

    def make_loader(bs: int):
        return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=sampler is None, sampler=sampler, generator=g,
                                           num_workers=cfg.num_workers, drop_last=len(ds) > bs and enc.kind == "tabular")
    for epoch in range(start, cfg.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        mem.reset()
        net.train()
        start_state = {k: v.detach().clone() for k, v in core.state_dict().items()} if cfg.auto_batch else None
        while True:                                   # retried with a smaller batch on out-of-memory
            te, total, n, nonfinite, wait = time.time(), 0.0, 0, 0, 0.0
            try:
                tw = time.perf_counter()
                for xb, yb in loader:
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    wait += time.perf_counter() - tw         # time the step waited for its batch
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        out = net(xb)
                        loss = loss_fn(out, yb) if enc.task == "classification" else loss_fn(out.reshape(-1), yb)
                    if not torch.isfinite(loss):             # skip the update instead of poisoning the weights
                        nonfinite += 1
                        tw = time.perf_counter()
                        continue
                    scaler.scale(loss).backward()
                    if cfg.grad_clip:
                        scaler.unscale_(opt)
                        nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                    scaler.step(opt)
                    scaler.update()
                    if cfg.scheduler == "onecycle":
                        sched.step()
                    total += float(loss.detach()) * len(xb)
                    n += len(xb)
                    mem.sample()
                    tw = time.perf_counter()
                break
            except (torch.cuda.OutOfMemoryError, MemoryError) as exc:
                if not cfg.auto_batch or batch_size <= 1:
                    raise
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
                batch_size = max(1, batch_size // 2)
                core.load_state_dict(start_state)
                events.append({"epoch": epoch, "event": "out of memory: batch size halved", "batch_size": batch_size,
                               "error": type(exc).__name__})
                loader = make_loader(batch_size)
        steps = max(1, len(loader))
        if nonfinite:
            events.append({"epoch": epoch, "event": f"{nonfinite} step(s) with a non-finite loss skipped"})
            if nonfinite > max(2, 0.05 * steps):              # persistent: the learning rate is too high
                for gr in opt.param_groups:
                    gr["lr"] *= 0.5
                events.append({"epoch": epoch, "event": "learning rate halved after repeated non-finite losses", "lr": opt.param_groups[0]["lr"]})
        net.eval()
        with torch.no_grad():
            outs = []
            for i in range(0, len(xva), 2048):
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    outs.append(core(xva[i:i + 2048].to(device)).float().cpu())
            vout = torch.cat(outs) if outs else torch.zeros((0, prep.n_outputs))
            vloss = float(loss_fn(vout, yva) if enc.task == "classification" else loss_fn(vout.reshape(-1), yva)) if len(yva) else float("nan")
        row = {"epoch": epoch, "train_loss": total / max(1, n), "val_loss": vloss,
               **{f"val_{k}": v for k, v in (metrics_for(enc.task, vout.numpy(), prep.y_val, enc).items() if len(yva) else [])},
               "lr": opt.param_groups[0]["lr"], "epoch_seconds": round(time.time() - te, 3),
               "samples_per_s": round(n * world / max(1e-6, time.time() - te), 1), "batch_size": batch_size,
               "data_wait_pct": round(100 * wait / max(1e-9, time.time() - te), 1), "nonfinite_steps": nonfinite, **mem.read()}
        # divergence: the validation loss blew up well past its best -> back to the best weights, half the learning rate
        if best_state is not None and best_val is not None and mon == "val_loss" and vloss == vloss and vloss > 3 * max(best_val, 1e-6) \
                and epoch - best_epoch >= 1:
            diverged += 1
            core.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            for gr in opt.param_groups:
                gr["lr"] *= 0.5
            events.append({"epoch": epoch, "event": "diverged: restored the best weights and halved the learning rate",
                           "val_loss": vloss, "best_val_loss": best_val, "lr": opt.param_groups[0]["lr"]})
            row["diverged"] = True
        elif vloss != vloss and len(yva):
            diverged += 1
            if best_state is not None:
                core.load_state_dict({k: v.to(device) for k, v in best_state.items()})
            events.append({"epoch": epoch, "event": "validation loss is not finite: restored the best weights"})
        if sched is not None and cfg.scheduler == "plateau":
            sched.step(vloss)  # type: ignore[arg-type]  # ReduceLROnPlateau takes the metric
        elif sched is not None and cfg.scheduler != "onecycle":
            sched.step()
        history.append(row)
        cur = row.get(mon)
        improved = cur is not None and cur == cur and (best_val is None or better(cur, best_val))
        if improved:
            best_val, best_epoch, bad = cur, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in core.state_dict().items()}
        else:
            bad += 1
        if rank == 0 and ck:
            if improved:
                _atomic_save(best_state, ck / "best.pt")
            _atomic_save({"model": core.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict() if sched else None,
                          "scaler": scaler.state_dict(), "epoch": epoch, "history": history, "best_val": best_val, "best_epoch": best_epoch,
                          "bad": bad, "spec": spec.to_dict(), "rng": {"torch": torch.get_rng_state(), "numpy": _np_state(),
                                                                       "python": _py_state(), "loader": g.get_state()}}, ck / "last.pt")
        if verbose and rank == 0:
            print(f"epoch {epoch}: " + ", ".join(f"{k}={v:.4g}" for k, v in row.items() if k.startswith(("train_", "val_"))))
        try:
            if rank == 0:
                for cb in callbacks:
                    cb(row)
        except StopTraining:
            stopped = True
            break
        if cfg.patience and bad >= cfg.patience:
            stopped = True
            break
        if diverged >= 3:
            events.append({"epoch": epoch, "event": "stopped: training kept diverging (check the learning rate and the data)"})
            stopped = True
            break
    if best_state is not None:
        core.load_state_dict(best_state)
    core.eval()
    best_row = next((r for r in history if r["epoch"] == best_epoch), history[-1] if history else {})
    metrics = {k[4:]: v for k, v in best_row.items() if k.startswith("val_")}
    import platform
    manifest = {"spec": spec.to_dict(), "architecture": arch, "data_fingerprint": prep.fingerprint, "kind": enc.kind, "task": enc.task,
                "input_shape": list(prep.input_shape), "n_train": int(len(prep.x_train)), "n_val": int(len(prep.x_val)),
                "device": device, "world_size": world, "seed": cfg.seed, "best_epoch": best_epoch, "monitor": mon,
                "python": platform.python_version(), "torch": torch.__version__, "events": events}
    waits = [r.get("data_wait_pct", 0) for r in history]
    if waits and sum(waits) / len(waits) > 30:
        manifest["advice"] = (f"steps waited for data {sum(waits) / len(waits):.0f}% of the time: raise num_workers, pin memory, "
                              "or preprocess once and cache it (mlpilot.mci.ComputeCache)")
    dl = DLModel(core.to("cpu") if rank == 0 else core, spec, enc, architecture=arch if isinstance(arch, str) else str(arch),
                 params=dict(spec.params), history=history, metrics=metrics,
                 manifest_extra={"data_fingerprint": prep.fingerprint, "device": device, "seconds": round(time.time() - t0, 2), "best_epoch": best_epoch})
    return TrainResult(dl, history, metrics, best_epoch, device, round(time.time() - t0, 2), str(ck) if ck else None, manifest, stopped, events)
