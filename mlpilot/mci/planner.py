"""Goal-driven execution: say what you want, compare how it could run, approve one, compare the result.

>>> goal = Goal(target="churn", metric="auc", threshold=0.88, budget_usd=10, time_limit_s=7200)
>>> plans = plan_goal(df, goal)                  # pilots on samples; nothing big runs yet
>>> print(plans.summary())
    Plan                quality (expected)   time        cost    memory   meets goal
    gbm-cpu   [best]    auc 0.912-0.918      ~4 min      $0.03   1.2 GB   yes
    deep-learning       auc 0.894-0.905      ~19 min     $0.12   0.9 GB   yes
    linear-baseline     auc 0.861            ~20 s       $0.00   0.6 GB   no: below 0.88
>>> res = execute(plans.recommended, df)         # the real run, with predicted vs actual

Each candidate is measured, not assumed:

* **quality**: pilot fits on growing samples, a learning curve extrapolated to the full data, as a range;
* **time**: the pilots' runtime scaled by the fitted exponent (and the AutoML time budget it will get);
* **memory**: the data's in-memory size and working set (``estimate_frame``), plus the model's
  measured footprint for deep learning;
* **cost**: time x the hourly price of the hardware the plan uses.

A plan is recommended when it is expected to meet the goal within the budget, the time limit and the
memory; among those, the cheapest wins (ties: the better expected quality). The explanation lists every
check and assumption, so a person can disagree before anything expensive runs.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

_HIGHER = {"auc": True, "roc_auc": True, "accuracy": True, "f1": True, "r2": True, "rmse": False, "mae": False}


@dataclass
class Goal:
    target: str
    metric: str = "auto"                 # auc | accuracy | f1 | r2 | rmse | mae ("auto": auc or r2)
    threshold: float | None = None
    budget_usd: float | None = None
    time_limit_s: float | None = None
    max_memory_gb: float | None = None   # default: this machine's available RAM
    hourly_price: float | None = None    # default: list price for this machine (CPU) / + one GPU
    pilot_seconds: float = 60.0          # budget for all pilots together


@dataclass
class ExecutionPlan:
    name: str
    title: str
    engine: str                          # automl | dl
    config: dict
    hardware: str
    expected_metric: tuple               # (low, high)
    expected_seconds: float
    expected_cost_usd: float
    memory_gb: float
    checks: dict                         # quality / budget / time / memory -> bool | None
    feasible: bool
    reasons: list = field(default_factory=list)
    curve: dict | None = None

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class PlanSet:
    goal: Goal
    task: str
    metric: str
    rows: int
    plans: list
    recommended: ExecutionPlan | None
    data: dict
    seconds: float

    def summary(self) -> str:
        lines = [f"Goal: {self.metric} {'>=' if _HIGHER.get(self.metric, True) else '<='} {self.goal.threshold} on '{self.goal.target}' "
                 f"({self.rows:,} rows, {self.task})" + (f", budget ${self.goal.budget_usd}" if self.goal.budget_usd else "")
                 + (f", within {self.goal.time_limit_s / 60:.0f} min" if self.goal.time_limit_s else ""),
                 f"{'Plan':<22}{'expected ' + self.metric:<22}{'time':>10}{'cost':>9}{'memory':>9}  meets goal"]
        for p in self.plans:
            lo, hi = p.expected_metric
            q = f"{lo:.3f}" if abs(hi - lo) < 5e-4 else f"{lo:.3f}-{hi:.3f}"
            tag = " [best]" if p is self.recommended else ""
            why = "yes" if p.feasible else "no: " + "; ".join(r for r in p.reasons if r.startswith(("below", "over", "needs", "not")))[:60]
            lines.append(f"{(p.name + tag):<22}{q:<22}{_dur(p.expected_seconds):>10}{'$' + format(p.expected_cost_usd, '.2f'):>9}"
                         f"{p.memory_gb:>8.1f}G  {why}")
        if self.recommended:
            lines.append(f"Recommended: {self.recommended.title}. " + " ".join(self.recommended.reasons[:3]))
        else:
            lines.append("No plan is expected to meet every constraint: relax the threshold, the budget or the time limit, or add data.")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"goal": dict(self.goal.__dict__), "task": self.task, "metric": self.metric, "rows": self.rows, "data": self.data,
                "plans": [p.to_dict() for p in self.plans], "recommended": self.recommended.name if self.recommended else None,
                "seconds": self.seconds}


def _dur(s: float) -> str:
    return f"~{s:.0f} s" if s < 90 else f"~{s / 60:.0f} min" if s < 5400 else f"~{s / 3600:.1f} h"


def _task(df, target) -> str:
    from ..dl.data import _task as detect
    return detect(df[target].drop_nulls().to_numpy(), "auto")


def _score(model, hold, target, metric: str, task: str) -> float:
    m = model.evaluate(hold) if hasattr(model, "evaluate") else {}
    for k in ({"auc": ("roc_auc", "auc"), "accuracy": ("accuracy",), "f1": ("f1", "f1_macro"), "r2": ("r2",),
               "rmse": ("rmse",), "mae": ("mae",)}).get(metric, (metric,)):
        if isinstance(m.get(k), (int, float)):
            return float(m[k])
    raise ValueError(f"The model didn't report {metric}")


def _candidates(task: str, has_torch: bool, has_gpu: bool, has_lgbm: bool) -> list[dict]:
    gbm = "lightgbm" if has_lgbm else "hist_gradient_boosting"
    out = [{"name": "linear-baseline", "title": "Linear baseline (AutoML, CPU)", "engine": "automl",
            "config": {"include": ["logistic_regression" if task == "classification" else "ridge"]}, "hardware": "cpu"},
           {"name": "gbm-cpu", "title": f"Gradient boosting ({'LightGBM' if has_lgbm else 'HistGradientBoosting'}, CPU)", "engine": "automl",
            "config": {"include": [gbm]}, "hardware": "cpu"}]
    if has_torch:
        out.append({"name": "deep-learning", "title": f"Deep learning (FT-Transformer, {'GPU' if has_gpu else 'CPU'})", "engine": "dl",
                    "config": {"architecture": "ft_transformer", "epochs": 30, "patience": 5, "lr": 2e-3, "batch_size": 256,
                               "device": "cuda" if has_gpu else "cpu"}, "hardware": "gpu" if has_gpu else "cpu"})
    return out


def _fit_fn(c: dict, target: str, pilot_budget: float):
    """``fit(train_df) -> model`` for a candidate, at pilot or full scale."""
    def automl_fit(train, budget):
        from ..automl import AutoML
        return AutoML(target, time_budget=budget, include=c["config"]["include"], cv=3, ensemble=False, verbose=False).fit(train)

    def dl_fit(train, epochs):
        from ..dl import train as dl_train
        cfg = dict(c["config"])
        cfg["epochs"] = epochs
        arch = cfg.pop("architecture")
        device = cfg.pop("device")
        res = dl_train(train, target=target, architecture=arch, device=device, **cfg)
        return _DLAdapter(res.model)
    if c["engine"] == "automl":
        return lambda train: automl_fit(train, pilot_budget)
    return lambda train: dl_fit(train, max(3, min(8, c["config"]["epochs"] // 4)))


class _DLAdapter:
    """Gives a DLModel the ``evaluate(df)`` the planner scores with."""

    def __init__(self, m):
        self.m = m

    def evaluate(self, df) -> dict:
        from ..dl.trainer import metrics_for
        enc = self.m.encoder
        y = enc.encode_y(df[enc.target].to_numpy())
        raw = self.m._raw(df.drop(enc.target)) if self.m.backend == "torch" else None
        if raw is None:
            import numpy as np
            raw = np.log(np.clip(self.m.predict_proba(df.drop(enc.target)), 1e-9, 1))
        out = metrics_for(enc.task, raw, y, enc)
        if "auc" in out:
            out["roc_auc"] = out["auc"]
        return out


def plan_goal(data, goal: Goal, *, candidates: list[str] | None = None, seed: int = 0, log=None) -> PlanSet:
    """Pilot every candidate on samples and predict how each would do on the full data."""
    import importlib.util

    import polars as pl

    from .estimate import _machine, estimate_frame, learning_curve, price_per_hour
    t_start = time.time()
    df = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    if goal.target not in df.columns:
        raise ValueError(f"No column {goal.target!r}")
    task = _task(df, goal.target)
    metric = goal.metric if goal.metric != "auto" else ("auc" if task == "classification" else "r2")
    higher = _HIGHER.get(metric, True)
    mach = _machine()
    fe = estimate_frame(df)
    avail_gb = (goal.max_memory_gb or (mach.get("available_ram") or 0) / 1024 ** 3) or 1e9
    has_torch = importlib.util.find_spec("torch") is not None
    has_gpu = False
    if has_torch:
        import torch
        has_gpu = torch.cuda.is_available()           # a GPU PyTorch can use (not just one the machine has)
    cands = _candidates(task, has_torch, has_gpu, importlib.util.find_spec("lightgbm") is not None)
    if candidates:
        cands = [c for c in cands if c["name"] in candidates]
    n = df.height
    pilot_rows = min(int(n * 0.8), 40_000)
    per = max(5.0, goal.pilot_seconds / max(1, len(cands)))
    plans = []
    for c in cands:
        if log:
            log(f"piloting {c['name']} ...")
        pilot_budget = max(2.0, per / 6)
        fit = _fit_fn(c, goal.target, pilot_budget)
        try:
            lc = learning_curve(lambda tr, ho: _score(fit(tr), ho, goal.target, metric, task), df, goal.target,
                                sizes=(0.15, 0.35, 0.7), max_rows=pilot_rows, metric=metric, higher_is_better=higher, seed=seed)
        except Exception as exc:  # noqa: BLE001 - a candidate that can't run here is reported, not fatal
            plans.append(ExecutionPlan(c["name"], c["title"], c["engine"], c["config"], c["hardware"], (float("nan"),) * 2, 0.0, 0.0, 0.0,
                                       {}, False, [f"not runnable here: {type(exc).__name__}: {str(exc)[:160]}"]))
            continue
        n_train = int(n * 0.8)
        lo, hi = lc.interval(n_train)
        if metric in ("auc", "roc_auc", "accuracy", "f1"):     # the holdout's own sampling noise, ~95%
            mid = (lo + hi) / 2
            noise = 1.96 * (max(mid * (1 - mid), 1e-4) / max(50, int(n * 0.2))) ** 0.5
            lo, hi = round(max(0.0, lo - noise), 4), round(min(1.0, hi + noise), 4)
        pilot_secs = lc.seconds(n_train)
        if c["engine"] == "automl":
            secs = max(pilot_secs, 0.0) + _automl_budget(n_train, pilot_secs)
            mem_gb = fe.working_set_bytes / 1024 ** 3
        else:
            epoch_ratio = c["config"]["epochs"] / max(3, min(8, c["config"]["epochs"] // 4))
            secs = pilot_secs * epoch_ratio * 0.6                # early stopping usually ends before the last epoch
            mem_gb = fe.memory_bytes * 2 / 1024 ** 3
        price = goal.hourly_price if goal.hourly_price is not None else price_per_hour(cpus=mach.get("cpus", 1), ram_gb=16, gpus=1 if c["hardware"] == "gpu" else 0)
        cost = secs / 3600 * price
        checks: dict = {}
        reasons = []
        if goal.threshold is not None:
            ok_q = (lo >= goal.threshold) if higher else (hi <= goal.threshold)
            maybe = (hi >= goal.threshold) if higher else (lo <= goal.threshold)
            checks["quality"] = ok_q or (None if maybe else False)
            if not ok_q:
                need = lc.rows_for(goal.threshold)
                reasons.append(f"below {goal.threshold}: expected {lo:.3f}-{hi:.3f}" if not maybe else
                               f"may reach {goal.threshold} (expected {lo:.3f}-{hi:.3f})")
                if need and need > n_train and not maybe:
                    reasons.append(f"needs ~{need:,} training rows on the fitted curve (have {n_train:,})")
        if goal.budget_usd is not None:
            checks["budget"] = cost <= goal.budget_usd
            if not checks["budget"]:
                reasons.append(f"over budget: ~${cost:.2f} > ${goal.budget_usd}")
        if goal.time_limit_s is not None:
            checks["time"] = secs <= goal.time_limit_s
            if not checks["time"]:
                reasons.append(f"over the time limit: {_dur(secs)}")
        checks["memory"] = mem_gb <= avail_gb * 0.8
        if not checks["memory"]:
            reasons.append(f"needs ~{mem_gb:.1f} GB with {avail_gb:.1f} GB available: stream it (mlpilot.bigdata) or use a cluster")
        feasible = all(v is not False for v in checks.values()) and checks.get("quality", True) is not None
        reasons.append(f"quality from pilots on {', '.join(str(p['rows']) for p in lc.points)} rows, extrapolated to {n_train:,}")
        reasons.append(f"time: pilots scaled as n^{lc.time_exponent:.2f}" + ("" if c["engine"] == "dl" else ", plus the AutoML search budget"))
        reasons.append(f"cost at ${price:.3f}/hour ({c['hardware'].upper()})")
        cfg = dict(c["config"])
        if c["engine"] == "automl":
            cfg["time_budget"] = round(_automl_budget(n_train, pilot_secs), 1)
        plans.append(ExecutionPlan(c["name"], c["title"], c["engine"], cfg, c["hardware"], (lo, hi), round(secs, 1), round(cost, 4),
                                   round(mem_gb, 3), checks, feasible, reasons, lc.to_dict()))
    ok = [p for p in plans if p.feasible]
    rec = None
    if ok:
        mid = {p.name: sum(p.expected_metric) / 2 for p in ok}
        rec = min(ok, key=lambda p: (round(p.expected_cost_usd, 2), -mid[p.name] if higher else mid[p.name]))
        rec.reasons.insert(0, "the cheapest plan expected to meet the goal" if goal.threshold is not None else "the cheapest plan within the limits")
    return PlanSet(goal, task, metric, n, plans, rec, {"rows": n, "columns": df.width, "memory_gb": round(fe.memory_bytes / 1024 ** 3, 3),
                                                       "recommendation": fe.recommendation}, round(time.time() - t_start, 1))


def _automl_budget(n_train: int, pilot_secs: float) -> float:
    """The AutoML search time a full run gets: enough for several trials at the scaled single-fit cost."""
    return float(min(1800.0, max(10.0, 5 * pilot_secs)))


@dataclass
class ExecutionResult:
    plan: str
    model: object
    metric: str
    actual_metric: float
    expected_metric: tuple
    seconds: float
    expected_seconds: float
    cost_usd: float
    expected_cost_usd: float
    met_goal: bool | None

    def summary(self) -> str:
        lo, hi = self.expected_metric
        return (f"{self.plan}: {self.metric} {self.actual_metric:.4f} (expected {lo:.3f}-{hi:.3f}), {self.seconds:.0f}s "
                f"(expected {self.expected_seconds:.0f}s), ${self.cost_usd:.3f} (expected ${self.expected_cost_usd:.3f})"
                + ("" if self.met_goal is None else f"; goal {'met' if self.met_goal else 'missed'}"))

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "model"}


def execute(plan: ExecutionPlan, data, goal: Goal | None = None, *, metric: str | None = None, seed: int = 0) -> ExecutionResult:
    """Run an approved plan on the full data and score it on the pilots' holdout, against the prediction."""
    import polars as pl
    df = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
    target = goal.target if goal else None
    if target is None:
        raise ValueError("execute needs the goal (for the target)")
    task = _task(df, target)
    metric = metric or (goal.metric if goal and goal.metric != "auto" else ("auc" if task == "classification" else "r2"))
    df = df.filter(pl.col(target).is_not_null()).sample(fraction=1.0, shuffle=True, seed=seed)
    n_hold = max(50, int(df.height * 0.2))
    hold, train = df[:n_hold], df[n_hold:]             # the same holdout the pilots were scored on
    t0 = time.perf_counter()
    model: object
    if plan.engine == "automl":
        from ..automl import AutoML
        model = AutoML(target, time_budget=plan.config.get("time_budget", 60), include=plan.config["include"], verbose=False).fit(train)
    else:
        from ..dl import train as dl_train
        cfg = dict(plan.config)
        arch, device = cfg.pop("architecture"), cfg.pop("device")
        model = _DLAdapter(dl_train(train, target=target, architecture=arch, device=device, **cfg).model)
    secs = time.perf_counter() - t0
    actual = _score(model, hold, target, metric, task)
    rate = plan.expected_cost_usd / plan.expected_seconds if plan.expected_seconds else 0.0
    met = None
    if goal and goal.threshold is not None:
        met = actual >= goal.threshold if _HIGHER.get(metric, True) else actual <= goal.threshold
    return ExecutionResult(plan.name, model.m if isinstance(model, _DLAdapter) else model, metric, actual, plan.expected_metric, round(secs, 2),
                           plan.expected_seconds, round(secs * rate, 4), plan.expected_cost_usd, met)
