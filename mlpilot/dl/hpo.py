"""Hyperparameter search for deep-learning models with Optuna (TPE sampling, median pruning on the
validation metric after every epoch).

>>> best = mlpilot.dl.tune(df, target="churn", n_trials=20, space={
...     "lr": ("float", 1e-4, 1e-2, "log"), "batch_size": [32, 64, 128],
...     "architecture": ["mlp", "ft_transformer"], "params.dropout": ("float", 0.0, 0.4)})
>>> best.result.model          # refit with the best settings on the full epoch budget
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from .data import prepare
from .spec import TrainSpec
from .trainer import StopTraining, TrainResult, _monitor, train


@dataclass
class TuneResult:
    best_params: dict
    best_value: float
    monitor: str
    trials: object                 # a Polars frame: one row per trial
    result: TrainResult | None     # the refit (or None with refit=False)
    seconds: float


def _suggest(trial, name: str, dom):
    if isinstance(dom, (list, tuple)) and dom and dom[0] in ("int", "float"):
        kind, lo, hi, *rest = dom
        log = "log" in rest
        return trial.suggest_int(name, int(lo), int(hi), log=log) if kind == "int" else trial.suggest_float(name, float(lo), float(hi), log=log)
    if isinstance(dom, (list, tuple)):
        return trial.suggest_categorical(name, list(dom))
    return dom


def _apply(spec: TrainSpec, params: dict) -> TrainSpec:
    s = TrainSpec.from_dict(spec.to_dict())
    for k, v in params.items():
        if k.startswith("params."):
            s.params[k[7:]] = v
        else:
            s = TrainSpec.build(s, **{k: v})
    return s


def tune(data, spec: TrainSpec | dict | None = None, *, space: dict, n_trials: int = 20, timeout: float | None = None,
         target: str | None = None, trial_epochs: int | None = None, refit: bool = True, seed: int = 0, callbacks=(),
         **overrides) -> TuneResult:
    """Search ``space`` (``{"lr": ("float", 1e-4, 1e-2, "log"), "params.hidden": [[128], [256, 128]], ...}``)."""
    try:
        import optuna
    except ImportError as exc:
        raise ImportError("Hyperparameter search needs: pip install optuna") from exc
    base = TrainSpec.build(spec, target=target, **overrides)
    mon, mode = _monitor(base)
    prep = prepare(data, base.target, task=base.task, val_fraction=base.config.val_fraction, seed=base.config.seed)
    t0 = time.time()
    rows = []

    def objective(trial):
        s = _apply(base, {k: _suggest(trial, k, v) for k, v in space.items()})
        if trial_epochs:
            s.config.epochs = trial_epochs

        def report(row):
            v = row.get(mon)
            if v is not None and v == v:
                trial.report(v, row["epoch"])
                if trial.should_prune():
                    raise StopTraining()
        try:
            res = train(None, s, prepared=prep, callbacks=[report])
        except ValueError as exc:                          # an incompatible combination
            raise optuna.TrialPruned(str(exc)) from exc
        best = res.metrics.get(mon[4:] if mon.startswith("val_") else mon)
        if best is None:
            best = min(r[mon] for r in res.history) if mode == "min" else max(r[mon] for r in res.history)
        rows.append({"trial": trial.number, **{k: str(v) for k, v in trial.params.items()}, mon: best, "epochs": len(res.history),
                     "pruned": res.stopped_early and len(res.history) < s.config.epochs, "seconds": res.seconds})
        for cb in callbacks:
            cb(rows[-1])
        if trial.should_prune():
            raise optuna.TrialPruned()
        return best

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize" if mode == "min" else "maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed), pruner=optuna.pruners.MedianPruner(n_warmup_steps=2))
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    import polars as pl
    best_params = dict(study.best_params)
    result = train(None, _apply(base, best_params), prepared=prep) if refit else None
    return TuneResult(best_params, float(study.best_value), mon, pl.DataFrame(rows) if rows else pl.DataFrame(), result, round(time.time() - t0, 2))
