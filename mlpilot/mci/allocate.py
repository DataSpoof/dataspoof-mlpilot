"""Value of computation: spend compute where it is expected to pay, one decision at a time.

>>> res = allocate(df, "churn", budget_usd=0.50, utility=Utility(usd_per_point=300))
>>> print(res.summary())

At every step the allocator looks at what it could do next across the model lifecycle:

* **data**: train a model family on 10%, 30% or all of the rows (cheap looks first, if they pay);
* **features**: a feature step (date parts built in; add your own with :class:`Action`);
* **train**: each model family (linear, gradient boosting, random forest, LightGBM / XGBoost when
  installed, or your own ``fit``);
* **tune**: rounds of hyperparameter search for a family that has a full model;
* **ensemble**: a blend of the best models.

For each one it predicts the outcome (the score, its uncertainty, the time, the chance of failure),
from learning curves on the runs so far and from the :class:`~mlpilot.mci.ledger.ComputeLedger` of past
decisions. It then values the computation:

* **direct value**: the expected improvement over the best model so far, ``E[max(0, score - best)]``,
  times what a point of the metric is worth (:class:`Utility`), times the chance it doesn't fail;
* **information value** (small-sample runs only): how much a cheap look improves the decision about
  the expensive full run. A preposterior calculation: the full run's forecast after the look, its
  spread over the possible results of the look, and the expected net value of deciding then rather
  than now;
* **cost**: expected seconds times the price of the machine (and of waiting, if you say so).

It runs the action with the highest net value (value + information value - cost), records the
prediction and the outcome in the ledger, updates, and repeats. It stops when nothing left is worth its
cost, or the budget or time limit can't pay for anything more. The result says what it did and why,
step by step, with each prediction next to what happened.

Assumptions, stated where they bite: lookahead is one step for small-sample runs and myopic otherwise
(a full run's value doesn't count the tuning it unlocks); a running computation isn't interrupted, so
the last step can overshoot the budget by its own prediction error; decisions are scored on a
validation split and the reported quality is on a separate test split.
"""

from __future__ import annotations

import contextlib
import io
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .ledger import ComputeLedger, OutcomeModel, Prediction

_HIGHER = {"auc": True, "accuracy": True, "f1": True, "r2": True, "rmse": False, "mae": False}
_RUNGS = (0.1, 0.3, 1.0)
_MIN_RUNG_ROWS = 200
# prior seconds to fit 10,000 rows x 20 model columns on this kind of machine: crude on purpose, the
# ledger learns the real factor per family and machine
_PRIOR_SECS = {"linear": 0.4, "hist_gradient_boosting": 2.0, "random_forest": 4.0, "extra_trees": 3.0, "lightgbm": 1.5,
               "xgboost": 2.0}
# prior offset of a family's full-data score from the best family seen so far (normalised points)
_FAMILY_OFFSET = {"linear": -0.02, "hist_gradient_boosting": 0.004, "lightgbm": 0.004, "xgboost": 0.004,
                  "random_forest": -0.003, "extra_trees": -0.005}
_GAIN_PER_DOUBLING = 0.008
_TUNE_TRIALS = 6
_MAX_TUNE_ROUNDS = 3


# ── maths ─────────────────────────────────────────────────────────────────────
def _pdf(z: float) -> float:
    return math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)


def _cdf(z: float) -> float:
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def expected_improvement(mu: float, sd: float, best: float) -> float:
    """``E[max(0, X - best)]`` for ``X ~ N(mu, sd^2)``: what a computation is expected to add over the best
    result so far."""
    if sd <= 1e-12:
        return max(0.0, mu - best)
    z = (mu - best) / sd
    return (mu - best) * _cdf(z) + sd * _pdf(z)


def _bin_means(n: int = 64) -> np.ndarray:
    """The conditional means of a standard normal in ``n`` equal-probability bins. Averaging ``f`` over them
    is exact for piecewise-linear ``f`` with kinks at bin edges (the value functions here are made of
    ``max(0, ...)``), where Gauss-Hermite is off by percents."""
    from statistics import NormalDist
    nd = NormalDist()
    edges = [-math.inf] + [nd.inv_cdf(i / n) for i in range(1, n)] + [math.inf]
    dens = [0.0 if math.isinf(z) else math.exp(-z * z / 2) / math.sqrt(2 * math.pi) for z in edges]
    return np.array([(dens[i] - dens[i + 1]) * n for i in range(n)])


_BINS = _bin_means()


def gaussian_expectation(f: Callable[[float], float], mu: float, sd: float) -> float:
    """``E[f(X)]`` for ``X ~ N(mu, sd^2)``, over 64 equal-probability bins."""
    if sd <= 1e-12:
        return float(f(mu))
    return float(np.mean([f(mu + sd * z) for z in _BINS]))


# ── what the user values ──────────────────────────────────────────────────────
@dataclass
class Utility:
    """What results and compute are worth.

    ``usd_per_point``: the value of +1.0 of the metric (300 means +0.01 AUC is worth $3; for RMSE or MAE,
    a reduction of 1.0). Without it, the whole budget is taken to be worth +0.02 of the metric.
    ``usd_per_hour``: the price of this machine (default: list price for its CPUs, ``AC_PRICE_*``).
    ``usd_per_wait_hour``: what an hour of waiting costs you, on top of the machine.
    """
    usd_per_point: float | None = None
    usd_per_hour: float | None = None
    usd_per_wait_hour: float = 0.0


@dataclass
class Action:
    """One computation the allocator can choose. The built-in ones are made by :func:`allocate`; pass
    your own in ``actions=``:

    * ``Action("drop_outliers", stage="data", transform=fn)``: a data or feature step, a function
      ``df -> df`` or an object with ``fit``/``transform`` (an MLPilot step or pipeline). It is fitted on
      the training split, applied to all splits, and kept only if the best model refitted on the
      transformed data does better on validation;
    * ``Action("my_model", stage="train", fit=fn)``: another model, ``fit(train_df) -> model`` with
      ``predict(df)`` (and ``predict_proba(df)`` for AUC), both taking frames without the target.

    ``prior_gain`` is your guess of the metric change ``(mean, sd)`` and ``prior_seconds`` of the time;
    the ledger corrects both over time.
    """
    name: str
    stage: str
    family: str | None = None
    fraction: float = 1.0
    round: int = 1
    transform: object = None
    fit: Callable | None = None
    prior_gain: tuple = (0.0, 0.01)
    prior_seconds: float | None = None


@dataclass
class Decision:
    step: int
    action: str
    stage: str
    reason: str
    predicted: dict                # score range (metric units), seconds, failure risk
    value_usd: float
    information_usd: float
    cost_usd: float
    net_usd: float
    alternatives: list
    actual: dict                   # metric, seconds, failed, error, kept (features)
    best_after: dict

    def to_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class AllocationResult:
    metric: str
    task: str
    best: str
    validation: float | None
    test: float | None
    baseline: float
    model: object
    decisions: list
    spent_usd: float
    spent_seconds: float
    budget_usd: float
    stop_reason: str
    calibration: dict
    families: list = field(default_factory=list)      # the model families behind the best model (all members of a blend)
    kept_steps: list = field(default_factory=list)    # data and feature steps the best model's data went through
    session: str = ""                                 # this run's id in the ledger
    _predictor: Callable | None = field(default=None, repr=False)
    _export: dict | None = field(default=None, repr=False)

    @property
    def exportable(self) -> str | None:
        """None when :meth:`save` can write the chosen model; otherwise why it can't."""
        if self._export is None:
            return "no model beat the baseline within the budget"
        return self._export.get("problem")

    def save(self, path):
        """Save the chosen model as an MLPilot model: ``mlpilot.load_model(path)`` reads it back (an
        :class:`~mlpilot.AutoML`), the Hub registers and serves it. Kept data steps go with it when they
        are MLPilot steps; a step given as a plain function, or a model given as ``fit=``, can't be saved."""
        if self.exportable:
            raise ValueError(f"Can't save this model: {self.exportable}")
        from ..automl._persist import save_artifact
        e = self._export
        return save_artifact(path, "supervised", e["model"], e["manifest"], e["preprocess"])

    def predict(self, df):
        """Predictions of the chosen model for raw rows (accepted data and feature steps are applied)."""
        if self._predictor is None:
            raise ValueError("No model beat the baseline within the budget")
        return self._predictor(df)

    def summary(self) -> str:
        m = self.metric
        lines = [f"Spent ${self.spent_usd:.3f} of ${self.budget_usd:.2f} ({_dur(self.spent_seconds)} of compute) in "
                 f"{len(self.decisions)} decision{'s' if len(self.decisions) != 1 else ''}. Stopped: {self.stop_reason}."]
        if self.validation is not None:
            lines.append(f"Best: {self.best}, validation {m} {self.validation:.4f}, test {m} {self.test:.4f} "
                         f"(baseline {self.baseline:.4f}).")
        w = min(46, max([len(d.action) for d in self.decisions] + [6]) + 2)
        lines.append(f"{'#':>2}  {'action':<{w}}{'predicted ' + m:<20}{'actual':>8}{'time pred/actual':>20}{'value':>9}"
                     f"{'info':>8}{'cost':>8}{'net':>9}")
        for d in self.decisions:
            p, a = d.predicted, d.actual
            act = "failed" if a.get("failed") else f"{a['metric']:.4f}"
            lines.append(f"{d.step:>2}  {d.action[:w - 2]:<{w}}{p['low']:.3f}-{p['high']:.3f}{'':<9}{act:>8}"
                         f"{_dur(p['seconds']) + ' / ' + _dur(a['seconds']):>20}{'$' + format(d.value_usd, '.3f'):>9}"
                         f"{'$' + format(d.information_usd, '.3f'):>8}{'$' + format(d.cost_usd, '.3f'):>8}"
                         f"{('+' if d.net_usd >= 0 else '-') + '$' + format(abs(d.net_usd), '.3f'):>9}")
        c = self.calibration
        if c.get("score_within_80") is not None:
            lines.append(f"Predictions this run: {c['score_within_80'] * 100:.0f}% of results inside the 80% range; "
                         f"time inside its range {c['seconds_within_80'] * 100:.0f}% of the time.")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {k: (v if k != "decisions" else [d.to_dict() for d in v]) for k, v in self.__dict__.items()
                if k != "model" and not k.startswith("_")}


def _dur(s: float) -> str:
    return f"{s:.1f}s" if s < 90 else f"{s / 60:.1f}min" if s < 5400 else f"{s / 3600:.1f}h"


# ── the allocator ─────────────────────────────────────────────────────────────
class _Allocator:
    def __init__(self, data, target, *, metric, budget_usd, time_limit_s, utility, families, actions, ledger, seed, log):
        import polars as pl

        from ..automl.frame import infer_kinds
        from ..automl.models import model_specs
        from ..automl.tasks import detect_task
        from .estimate import _machine, price_per_hour

        df = data if isinstance(data, pl.DataFrame) else pl.from_pandas(data)
        if target not in df.columns:
            raise ValueError(f"No column {target!r}")
        df = df.filter(pl.col(target).is_not_null()).sample(fraction=1.0, shuffle=True, seed=seed)
        self.pl, self.target, self.seed, self.log = pl, target, seed, log or (lambda *_: None)
        info = detect_task(df, target, time_col=None)
        self.task_info = info
        if info.task == "clustering":
            raise ValueError("The allocator needs a target")
        self.task = info.task
        self.classify = info.task in ("binary", "multiclass")
        self.metric = metric if metric != "auto" else ("auc" if info.task == "binary" else "accuracy" if self.classify else "r2")
        if self.metric not in _HIGHER:
            raise ValueError(f"metric must be one of {sorted(_HIGHER)} or 'auto'")
        if self.metric == "auc" and info.task != "binary":
            raise ValueError("AUC needs a binary target; use accuracy or f1")
        self.higher = _HIGHER[self.metric]
        if self.classify:
            self.classes = sorted(df[target].unique().to_list(), key=str)
            self._cls_index = {c: i for i, c in enumerate(self.classes)}
        n = df.height
        n_hold = min(int(n * 0.2), 50_000)
        if n - 2 * n_hold < 100:
            raise ValueError(f"Too few rows ({n}) to allocate compute: need at least ~170 labelled rows")
        test, val, train = df[:n_hold], df[n_hold:2 * n_hold], df[2 * n_hold:]
        kinds = infer_kinds(train.drop(target))
        self.versions = {0: {"train": train, "val": val, "test": test, "kinds": kinds, "steps": [], "step_names": [], "pipes": []}}
        self.v = 0
        self.n_train, self.n_val = train.height, val.height
        mach = _machine()
        cpus = int(mach.get("cpus") or 1)
        self.utility = utility or Utility()
        hourly = self.utility.usd_per_hour if self.utility.usd_per_hour is not None else price_per_hour(cpus=cpus, ram_gb=16)
        self.price_s = (hourly + self.utility.usd_per_wait_hour) / 3600
        if budget_usd is None and time_limit_s is None:
            raise ValueError("Give budget_usd or time_limit_s: the allocator spends against a limit")
        self.budget = float(budget_usd) if budget_usd is not None else float(time_limit_s) * self.price_s
        self.time_limit = float(time_limit_s) if time_limit_s is not None else math.inf
        # the baseline (a constant prediction) is the first "best"
        self.base_raw = self._baseline_raw()
        self.base_score = self._norm(self.base_raw)
        if self.utility.usd_per_point is not None:
            self.vps = self.utility.usd_per_point * (1.0 if self.higher else self.base_raw)
            self.value_source = f"${self.utility.usd_per_point:g} per point of {self.metric}"
        else:
            self.vps = self.budget / 0.02
            self.value_source = f"the budget (${self.budget:.2f}) taken as worth +0.02 {self.metric}"
        self.noise = max(0.002, 0.6 / math.sqrt(self.n_val))
        self.ledger = ledger if ledger is not None else ComputeLedger()
        self.outcomes = OutcomeModel(self.ledger)
        self.session = uuid.uuid4().hex[:12]
        self.ctx = {"task": self.task, "metric": self.metric, "rows": self.n_train, "cols": df.width - 1,
                    "machine": f"{cpus}cpu" + ("+gpu" if mach.get("gpus") else "")}
        specs = {s.name: s for s in model_specs(self.task)}
        lin = "logistic_regression" if self.classify else "ridge"
        self.specs = {("linear" if k == lin else k): s for k, s in specs.items() if not s.baseline and not s.opt_in}
        fams = families or [f for f in ("linear", "hist_gradient_boosting", "random_forest", "lightgbm", "xgboost") if f in self.specs]
        unknown = [f for f in fams if f not in self.specs]
        if unknown:
            raise ValueError(f"Unknown model families {unknown}; available: {sorted(self.specs)}")
        self.families = list(fams)
        self.rungs = self._rungs()
        self.actions: list[Action] = []
        for fam in self.families:
            for frac in self.rungs:
                self.actions.append(Action(f"train {fam} on {frac:.0%} of rows", "train", fam, frac))
        for fam in self.families:
            for k in range(1, _MAX_TUNE_ROUNDS + 1):
                self.actions.append(Action(f"tune {fam} (round {k})", "tune", fam, 1.0, k))
        self.actions.append(Action("ensemble of the best models", "ensemble"))
        if any(k == "num" and self._is_temporal(train, c) for c, k in kinds.items()):
            from ..features import DateTimeFeatures
            self.actions.append(Action("date features", "features", transform=DateTimeFeatures(), prior_gain=(0.0, 0.012)))
        for a in actions or ():
            if a.stage == "train" and a.fit is not None:
                a.family = a.family or a.name
            self.actions.append(a)
        self.models: dict[str, dict] = {}
        self.curves: dict[tuple, list] = {}
        self.done: set = set()
        self.best = {"name": "baseline", "score": self.base_score}
        self.spent_usd = 0.0
        self.spent_s = 0.0
        self.decisions: list[Decision] = []
        self._cols_eff = {}

    # ── data helpers ────────────────────────────────────────────────────────
    def _is_temporal(self, df, col) -> bool:
        from .._detect import is_temporal
        return is_temporal(df.schema[col])

    def _rungs(self) -> list:
        out, last = [], 0
        for f in _RUNGS:
            rows = self.n_train if f == 1.0 else max(_MIN_RUNG_ROWS, int(f * self.n_train))
            if rows > last and (f == 1.0 or rows < 0.7 * self.n_train):
                out.append(f)
                last = rows
        return out

    def _rows(self, frac: float) -> int:
        return self.n_train if frac >= 1.0 else max(_MIN_RUNG_ROWS, int(frac * self.n_train))

    def _X(self, df, kinds):
        from ..automl.frame import to_model_frame
        return to_model_frame(df.drop(self.target) if self.target in df.columns else df, kinds)

    def _y(self, df):
        s = df[self.target]
        if self.classify:
            return np.array([self._cls_index.get(v, -1) for v in s.to_list()])
        return s.cast(self.pl.Float64).to_numpy()

    def _cols(self) -> float:
        if self.v not in self._cols_eff:
            ver = self.versions[self.v]
            tr = ver["train"]
            n = sum(1 if k == "num" else min(21, tr[c].n_unique()) for c, k in ver["kinds"].items())
            self._cols_eff[self.v] = max(1, n)
        return self._cols_eff[self.v]

    def _baseline_raw(self) -> float:
        ver = self.versions[0]
        ytr, yva = self._y(ver["train"]), self._y(ver["val"])
        if self.classify:
            counts = np.bincount(ytr[ytr >= 0], minlength=len(self.classes))
            prior = counts / max(1, counts.sum())
            proba = np.tile(prior, (len(yva), 1))
            return self._raw_metric(yva, proba.argmax(1), proba)
        pred = np.full(len(yva), float(np.median(ytr) if self.metric == "mae" else ytr.mean()))
        return self._raw_metric(yva, pred, None)

    def _raw_metric(self, y, pred, proba) -> float:
        from sklearn import metrics as M
        if self.metric == "auc":
            if proba is None or len(np.unique(y)) < 2:
                return 0.5
            return float(M.roc_auc_score(y == 1, proba[:, 1]))
        if self.metric == "accuracy":
            return float(M.accuracy_score(y, pred))
        if self.metric == "f1":
            return float(M.f1_score(y, pred, average="binary" if self.task == "binary" else "macro", zero_division=0))
        if self.metric == "r2":
            return float(M.r2_score(y, pred))
        if self.metric == "rmse":
            return float(math.sqrt(M.mean_squared_error(y, pred)))
        return float(M.mean_absolute_error(y, pred))

    def _norm(self, raw: float) -> float:
        """Metric -> score, higher is better. Errors become 1 - error / baseline error."""
        if self.higher:
            return raw
        return 1.0 - raw / self.base_raw if self.base_raw > 0 else -raw

    def _unnorm(self, s: float) -> float:
        if self.higher:
            return s
        return (1.0 - s) * self.base_raw if self.base_raw > 0 else -s

    def _bounded(self) -> bool:
        return self.metric in ("auc", "accuracy", "f1", "r2") or not self.higher

    # ── models ──────────────────────────────────────────────────────────────
    def _proba(self, model, X, custom=False):
        if not hasattr(model, "predict_proba"):
            return None
        p = np.asarray(model.predict_proba(X), dtype=float)
        if p.ndim == 1:
            p = np.column_stack([1 - p, p])
        if p.shape[1] == len(self.classes):
            return p
        full = np.zeros((p.shape[0], len(self.classes)))     # a model fitted on a sample missing a class
        for j, c in enumerate(getattr(model, "classes_", range(p.shape[1]))):
            if 0 <= int(c) < len(self.classes):
                full[:, int(c)] = p[:, j]
        return full

    def _evaluate(self, entry: dict, split: str) -> float:
        ver = self.versions[entry["version"]]
        df = ver[split]
        y = self._y(df)
        custom = entry.get("custom")
        X = df.drop(self.target) if custom else self._X(df, ver["kinds"])
        model = entry["model"]
        if self.classify:
            proba = self._proba(model, X, custom) if self.metric == "auc" else None
            pred = np.asarray(model.predict(X))
            if custom:
                pred = np.array([self._cls_index.get(v, v) for v in pred.tolist()])
            return self._raw_metric(y, pred.astype(int) if pred.dtype.kind in "fiu" else pred, proba)
        return self._raw_metric(y, np.asarray(model.predict(X), dtype=float), None)

    def _fit(self, family: str, rows: int, params: dict | None = None, version: int | None = None):
        from sklearn.pipeline import Pipeline as SkPipeline

        from ..automl.frame import make_preprocessor
        ver = self.versions[self.v if version is None else version]
        spec = self.specs[family]
        tr = ver["train"][:rows]
        y = self._y(tr)
        est = spec.build({**spec.defaults, **(params or {})}, self.seed, self.classify)
        pipe = SkPipeline([("pre", make_preprocessor(ver["kinds"], spec.scale)), ("model", est)])
        pipe.fit(self._X(tr, ver["kinds"]), y)
        return pipe

    # ── predictions (priors, before the ledger) ─────────────────────────────
    def _family_points(self, fam: str) -> list:
        return sorted(self.curves.get((fam, self.v), []))

    def _family_full_estimates(self, exclude: str) -> list:
        out = []
        for (fam, v), pts in self.curves.items():
            if v == self.v and fam != exclude and pts and fam in self.specs:
                out.append(self._curve_mean(sorted(pts), self.n_train)[0])
        return out

    def _gain_per_doubling(self, s: float) -> float:
        if self._bounded():
            return _GAIN_PER_DOUBLING * min(1.0, max(0.05, (1.0 - s) / 0.3))
        return _GAIN_PER_DOUBLING

    def _curve_mean(self, pts: list, rows: int) -> tuple[float, float]:
        """(mean, spread from the curve) at ``rows`` from measured (rows, score, seconds) points."""
        r_last, s_last = pts[-1][0], pts[-1][1]
        if rows <= r_last:
            return s_last, 0.0
        d = math.log2(rows / r_last)
        if len(pts) == 1:
            g = self._gain_per_doubling(s_last)
            return s_last + g * d, 0.01 + 0.5 * g * d
        use = pts[-3:]
        x = np.log([p[0] for p in use])
        y = np.array([p[1] for p in use])
        b = float(np.polyfit(x, y, 1)[0]) if len(use) >= 2 else 0.0
        b = max(0.0, b)
        resid = float(np.std(y - np.polyval(np.polyfit(x, y, 1), x))) if len(use) >= 3 else 0.0
        gain = 0.8 * b * math.log(rows / r_last)                 # diminishing returns: damp the log-linear trend
        return s_last + gain, 0.004 + resid + 0.35 * b * math.log(rows / r_last)

    def _cap(self, s: float) -> float:
        return min(s, 1.0) if self._bounded() else s

    def _prior_train(self, fam: str, rows: int, extra_points: list | None = None) -> tuple[Prediction, str]:
        pts = self._family_points(fam) + list(extra_points or [])
        pts.sort()
        notes = []
        if not pts:
            others = self._family_full_estimates(fam)
            short = self._gain_per_doubling(self.best["score"]) * math.log2(self.n_train / rows) if rows < self.n_train else 0.0
            if others:
                mean = max(others) + _FAMILY_OFFSET.get(fam, 0.0) - short
                sd = 0.03
                notes.append("no runs of this family yet: from the other families' curves")
            else:
                cold = {"auc": (0.78, 0.1), "accuracy": (min(0.98, self.base_raw + 0.12), 0.08), "f1": (0.65, 0.15), "r2": (0.4, 0.25)}
                mean, sd = cold.get(self.metric, (0.35, 0.25))
                mean += _FAMILY_OFFSET.get(fam, 0.0) - short
                notes.append("first run on this data: a wide prior")
            bucket = "0"
        else:
            mean, spread = self._curve_mean(pts, rows)
            sd = math.sqrt(self.noise ** 2 + spread ** 2)
            notes.append(f"learning curve from {len(pts)} run{'s' if len(pts) > 1 else ''} of this family")
            bucket = "1" if len(pts) == 1 else "2+"
        timed = [(r, t) for r, _, t in pts if t > 0]
        if timed:
            r_last, t_last = timed[-1]
            p = 1.1
            if len(timed) >= 2:
                p = float(np.clip(np.polyfit(np.log([r for r, _ in timed]), np.log([t for _, t in timed]), 1)[0], 0.7, 1.6))
            over = min(0.15, 0.5 * t_last)                     # setup and preprocessing don't scale with rows
            secs, logsd = over + (t_last - over) * (rows / r_last) ** p, (0.3 if len(timed) >= 2 else 0.45)
        else:
            secs = 0.05 + _PRIOR_SECS.get(fam, 3.0) * (rows / 1e4) ** 1.05 * (self._cols() / 20) ** 0.8
            logsd = 1.0
        return Prediction(self._cap(mean), max(sd, 1e-4), max(secs, 1e-3), logsd, 0.03, notes), bucket

    def _prior(self, a: Action) -> tuple[Prediction, str]:
        if a.stage == "train" and a.fit is None:
            return self._prior_train(a.family, self._rows(a.fraction))
        if a.stage == "train":                               # a custom model
            m, s = a.prior_gain
            return Prediction(self._cap(self.best["score"] + m), max(s, 1e-4), a.prior_seconds or 5.0, 1.0, 0.05,
                              ["your prior for this model"]), "custom"
        if a.stage == "tune":
            base = self._family_best(a.family)
            per = max(base["seconds"], 1e-3) * self._trial_factor(a.family)
            k = self._trials(a.family)
            # the best of k random trials: gains grow with log(k), and shrink each round
            g = 0.006 / a.round * math.log1p(k) / math.log1p(_TUNE_TRIALS)
            g *= (min(1.0, max(0.05, (1 - base["score"]) / 0.3)) if self._bounded() else 1.0)
            return Prediction(self._cap(base["score"] + g), 0.01 / math.sqrt(a.round), k * per, 0.5, 0.03,
                              [f"{k} trial{'s' if k > 1 else ''} around the full-data model; less to gain each round"]), str(min(a.round, 3))
        if a.stage == "ensemble":
            g = 0.003 * (min(1.0, max(0.05, (1 - self.best["score"]) / 0.3)) if self._bounded() else 1.0)
            return Prediction(self._cap(self.best["score"] + g), 0.006, 0.2 + self.n_val * 2e-5, 0.7, 0.01,
                              ["averages the best models of different families"]), "-"
        # data / features: refit the best model's family at its size on the transformed data
        ref = self._ref_model()
        m, s = a.prior_gain
        fit_pred, _ = self._prior_train(ref["family"], ref["rows"])
        secs = 0.1 + self.n_train * self._cols() * 2e-6 + max(ref["seconds"], fit_pred.seconds)
        return Prediction(self._cap(ref["score"] + m), max(s, 1e-4), secs, 0.6, 0.05,
                          [f"refits {ref['family']} on {ref['rows']:,} rows to measure the change"]), "-"

    def _trial_factor(self, fam: str) -> float:
        """How much a sampled trial costs against the default fit: the search space's average number of
        trees or iterations over the default 100 (boosting and forests), else a little more than one fit."""
        space = self.specs[fam].space
        for k in ("n_estimators", "max_iter"):
            s = space.get(k)
            if s and s[0] == "int":
                return max(1.0, (s[1] + s[2]) / 2 / 100) * 1.1
        return 1.3

    def _trials(self, fam: str) -> int:
        """Trials a tuning round gets: up to six, as many as the rest of the budget can pay for."""
        per = max(self._family_best(fam)["seconds"], 1e-3) * self._trial_factor(fam) * 1.3     # with some margin
        return int(max(1, min(_TUNE_TRIALS, self._left_seconds() * 0.8 // per)))

    def _left_seconds(self) -> float:
        return min((self.budget - self.spent_usd) / self.price_s if self.price_s > 0 else math.inf, self.time_limit - self.spent_s)

    def _family_best(self, fam: str) -> dict:
        full = [e for e in self.models.values() if e["family"] == fam and e["rows"] >= self.n_train and e["version"] == self.v]
        return max(full, key=lambda e: e["score"])

    def _ref_model(self) -> dict:
        cur = [e for e in self.models.values() if e["version"] == self.v and not e.get("custom") and e["family"] in self.specs]
        return max(cur, key=lambda e: e["score"])

    def _enabled(self, a: Action) -> bool:
        key = (a.name, self.v) if a.stage in ("ensemble", "tune") else a.name
        if key in self.done:
            return False
        if a.stage == "train" and a.fit is None:
            rows = self._rows(a.fraction)
            if any(r >= rows for r, _, _ in self.curves.get((a.family, self.v), [])):
                return False                      # a bigger sample of this family already ran: a smaller one says nothing new
            return (a.name, self.v) not in self.done
        if a.stage == "tune":
            if any(e for e in self.models.values() if e["family"] == a.family and e["rows"] >= self.n_train and e["version"] == self.v):
                return a.round == 1 or (f"tune {a.family} (round {a.round - 1})", self.v) in self.done
            return False
        if a.stage == "ensemble":
            fams = {e["family"] for e in self.models.values() if e["version"] == self.v and e["rows"] >= self.n_train
                    and not e.get("blend") and not e.get("custom")}
            return len(fams) >= 2
        if a.stage in ("data", "features"):
            return any(e["version"] == self.v and not e.get("custom") and e["family"] in self.specs for e in self.models.values())
        return True

    def predict_action(self, a: Action) -> tuple[Prediction, Prediction, dict, str]:
        prior, bucket = self._prior(a)
        key = {"stage": a.stage, "family": a.family, "bucket": bucket}
        pred, learned = self.outcomes.adjust(key, self.ctx, prior)
        return prior, pred, learned, bucket

    # ── value of computation ────────────────────────────────────────────────
    def _true_sd(self, sd: float) -> float:
        """The spread of a model's real quality: the predicted spread of its validation score, less the
        split's own sampling noise. Valuing the noise would pay for reruns that only look better."""
        return math.sqrt(max(sd ** 2 - self.noise ** 2, (0.3 * sd) ** 2))

    def value(self, a: Action, pred: Prediction) -> dict:
        best = self.best["score"]
        cost = pred.mean_seconds * self.price_s
        ei = expected_improvement(pred.score, self._true_sd(pred.score_sd), best) * (1 - pred.p_fail)
        direct = ei * self.vps
        info = 0.0
        if a.stage == "train" and a.fit is None and a.fraction < 1.0:
            full = next((x for x in self.actions if x.stage == "train" and x.family == a.family and x.fraction >= 1.0), None)
            if full is not None and self._enabled(full):
                _, now, learned, _ = self.predict_action(full)
                # the full run's forecast after this look: one more point on the curve, at this size
                after_prior, _ = self._prior_train(a.family, self.n_train, [(self._rows(a.fraction), pred.score, pred.seconds)])
                sd_now = self._true_sd(now.score_sd)
                sd_after = self._true_sd(after_prior.score_sd * learned["calibration"]["score"])
                s_pre = math.sqrt(max(0.0, sd_now ** 2 - sd_after ** 2))
                full_cost = now.mean_seconds * self.price_s
                left = self.budget - self.spent_usd - cost
                if now.seconds_quantile(0.84) * self.price_s <= left:
                    def nv(m: float, sd: float) -> float:
                        return max(0.0, self.vps * expected_improvement(m, sd, best) * (1 - now.p_fail) - full_cost)
                    info = max(0.0, gaussian_expectation(lambda m: nv(m, sd_after), now.score, s_pre) - nv(now.score, sd_now))
        option = self._tuning_option(a, pred, best, cost) if a.stage == "train" and a.fit is None and a.fraction >= 1.0 else 0.0
        return {"value": direct, "info": info + option, "option": option, "cost": cost, "net": direct + info + option - cost, "ei": ei}

    def _tuning_option(self, a: Action, pred: Prediction, best: float, cost: float) -> float:
        """What a full run is worth beyond its own result: the first tuning round it makes possible. The net value
        of that round, averaged over the full run's possible scores, sized to what the budget would have left."""
        tune = next((x for x in self.actions if x.stage == "tune" and x.family == a.family and x.round == 1), None)
        if tune is None or (tune.name, self.v) in self.done:
            return 0.0
        per = max(pred.seconds, 1e-3) * self._trial_factor(a.family)
        left = min((self.budget - self.spent_usd - cost) / self.price_s if self.price_s > 0 else math.inf,
                   self.time_limit - self.spent_s - pred.mean_seconds)
        k = int(min(_TUNE_TRIALS, left * 0.8 // (per * 1.3)))
        if k < 1:
            return 0.0                                          # nothing left to tune with after the full run
        tune_cost = k * per * self.price_s
        sd_t = self._true_sd(0.01)
        pf = pred.p_fail

        def nv(m: float) -> float:
            g = 0.006 * math.log1p(k) / math.log1p(_TUNE_TRIALS)
            g *= min(1.0, max(0.05, (1 - m) / 0.3)) if self._bounded() else 1.0
            return max(0.0, self.vps * expected_improvement(m + g, sd_t, max(best, m)) * (1 - pf) - tune_cost)
        return (1 - pf) * gaussian_expectation(nv, pred.score, self._true_sd(pred.score_sd))

    # ── running an action ───────────────────────────────────────────────────
    def _run(self, a: Action) -> dict:
        """Run ``a``; returns {"score", "entry"} (entry = the model to keep, if any) and sets ``kept`` for steps."""
        if a.stage == "train" and a.fit is None:
            rows = self._rows(a.fraction)
            t0 = time.perf_counter()
            model = self._fit(a.family, rows)
            secs = time.perf_counter() - t0
            entry = {"model": model, "family": a.family, "rows": rows, "version": self.v, "seconds": secs, "params": {}}
            entry["score"] = self._norm(self._evaluate(entry, "val"))
            self.curves.setdefault((a.family, self.v), []).append((rows, entry["score"], secs))
            return {"entry": entry}
        if a.stage == "train":
            ver = self.versions[self.v]
            model = a.fit(ver["train"])
            entry = {"model": model, "family": a.family, "rows": self.n_train, "version": self.v, "seconds": 0.0, "custom": True}
            entry["score"] = self._norm(self._evaluate(entry, "val"))
            return {"entry": entry}
        if a.stage == "tune":
            from ..automl.models import sample_params
            spec = self.specs[a.family]
            rng = np.random.default_rng(self.seed * 1009 + a.round * 31 + sum(map(ord, a.family)))   # stable across processes
            base = self._family_best(a.family)
            best = None
            left, t_start = self._left_seconds(), time.perf_counter()
            for i in range(self._trials(a.family)):
                elapsed = time.perf_counter() - t_start
                if i and elapsed + elapsed / i > left:
                    break                                  # the next trial wouldn't fit in what's left of the budget
                params = sample_params(spec.space, rng)
                t0 = time.perf_counter()
                model = self._fit(a.family, self.n_train, params)
                e = {"model": model, "family": a.family, "rows": self.n_train, "version": self.v,
                     "seconds": time.perf_counter() - t0, "params": params}
                e["score"] = self._norm(self._evaluate(e, "val"))
                if best is None or e["score"] > best["score"]:
                    best = e
            best["seconds"] = base["seconds"]                  # the family's single-fit time, for the next round's forecast
            return {"entry": best}
        if a.stage == "ensemble":
            cur = [e for e in self.models.values() if e["version"] == self.v and e["rows"] >= self.n_train
                   and not e.get("blend") and not e.get("custom")]                 # your own models take raw frames
            by_fam: dict = {}
            for e in sorted(cur, key=lambda e: -e["score"]):
                by_fam.setdefault(e["family"], e)
            members = list(by_fam.values())[:3]
            blend = _Blend([m["model"] for m in members], self.classify)
            entry = {"model": blend, "family": "ensemble", "rows": self.n_train, "version": self.v, "seconds": 0.0, "blend": True,
                     "members": [self._label(m) for m in members], "member_families": [m["family"] for m in members]}
            entry["score"] = self._norm(self._evaluate(entry, "val"))
            return {"entry": entry}
        # data / features: transform, refit the reference model, keep the transformed data only if it helps
        ref = self._ref_model()
        ver = self.versions[self.v]
        step = a.transform
        from ..core import Pipeline as MPipeline
        from ..core import Step as MStep
        saveable = None
        if isinstance(step, (MStep, MPipeline)):
            # fitted on the feature columns, as a saved model's preprocessing runs (the target is set aside)
            pipe = step if isinstance(step, MPipeline) else MPipeline([step], name=a.name)
            with contextlib.redirect_stdout(io.StringIO()):
                pipe.fit(ver["train"].drop(self.target))

            def apply(df, pipe=pipe):
                has_y = self.target in df.columns
                with contextlib.redirect_stdout(io.StringIO()):
                    X = pipe.transform(df.drop(self.target) if has_y else df)
                return X.with_columns(df[self.target]) if has_y else X
            saveable = pipe
        elif hasattr(step, "fit") and hasattr(step, "transform"):
            fitted = step.fit(ver["train"])
            fitted = fitted if hasattr(fitted, "transform") else step
            apply = fitted.transform
        else:
            apply = step
        new = {k: apply(ver[k]) for k in ("train", "val", "test")}
        if self.target not in new["train"].columns:
            raise ValueError(f"The step {a.name!r} dropped the target column")
        from ..automl.frame import infer_kinds
        nv = max(self.versions) + 1
        self.versions[nv] = {**new, "kinds": infer_kinds(new["train"].drop(self.target)), "steps": ver["steps"] + [apply],
                             "step_names": ver["step_names"] + [a.name], "pipes": ver["pipes"] + [saveable]}
        t0 = time.perf_counter()
        model = self._fit(ref["family"], ref["rows"], ref.get("params"), version=nv)
        entry = {"model": model, "family": ref["family"], "rows": ref["rows"], "version": nv,
                 "seconds": time.perf_counter() - t0, "params": ref.get("params", {})}
        entry["score"] = self._norm(self._evaluate(entry, "val"))
        kept = entry["score"] > ref["score"] + 0.5 * self.noise        # better by more than half the validation noise
        if kept:
            self.v = nv
            self.curves.setdefault((ref["family"], nv), []).append((ref["rows"], entry["score"], entry["seconds"]))
        else:
            del self.versions[nv]
        return {"entry": entry if kept else None, "score": entry["score"], "kept": kept}

    def _label(self, e: dict) -> str:
        if e.get("blend"):
            return "ensemble of " + ", ".join(e["members"])
        if e.get("custom"):
            return e["family"]
        size = "all rows" if e["rows"] >= self.n_train else f"{e['rows']:,} rows"
        tuned = ", tuned" if e.get("params") else ""
        return f"{e['family']} ({size}{tuned})" + (f", data v{e['version']}" if e["version"] else "")

    def _reason(self, a: Action, val: dict, pred: Prediction) -> str:
        m = self.metric
        gain = val["ei"] / max(1e-12, 1 - pred.p_fail)
        unit = gain if self.higher else gain * self.base_raw
        if val["info"] > val["value"] and val["info"] > 0:
            return (f"a cheap look: it tells whether the full {a.family} run is worth it (information worth ${val['info']:.3f}, "
                    f"costs ${val['cost']:.3f})")
        if a.stage in ("data", "features"):
            return f"may improve the data for every later model: expected +{unit:.4f} {m} for ${val['cost']:.3f}"
        s = f"expected +{unit:.4f} {m} over the best so far (worth ${val['value']:.3f}) for ${val['cost']:.3f}"
        opt = val.get("option", 0.0)
        if opt > 0 and val["value"] - val["cost"] <= 0 < val["net"]:
            s += f"; worth it for the tuning it unlocks (${opt:.3f})"
        elif opt > 0.01 * max(val["value"], 1e-9):
            s += f", plus ${opt:.3f} for the tuning it unlocks"
        return s

    def step(self) -> str | None:
        cands = [a for a in self.actions if self._enabled(a)]
        left_usd, left_s = self.budget - self.spent_usd, self.time_limit - self.spent_s
        scored = []
        for a in cands:
            prior, pred, learned, bucket = self.predict_action(a)
            if pred.seconds_quantile(0.84) * self.price_s > left_usd or pred.seconds_quantile(0.84) > left_s:
                continue
            scored.append((self.value(a, pred), a, prior, pred, learned, bucket))
        if not scored:
            return "the remaining budget can't pay for any further computation" if cands else "nothing left to try"
        scored.sort(key=lambda t: (-t[0]["net"], t[0]["cost"]))
        val, a, prior, pred, learned, bucket = scored[0]
        if val["net"] <= 0:
            return f"nothing left is worth its cost (best next: {a.name}, net -${-val['net']:.4f})"
        best_before = dict(self.best)
        self.log(f"step {len(self.decisions) + 1}: {a.name} (net ${val['net']:.4f})")
        t0 = time.perf_counter()
        failed, error, out = False, None, {}
        try:
            out = self._run(a)
        except Exception as exc:  # noqa: BLE001 - a failed computation is recorded and costed, not fatal
            failed, error = True, f"{type(exc).__name__}: {str(exc)[:200]}"
        secs = time.perf_counter() - t0
        self.spent_s += secs
        self.spent_usd += secs * self.price_s
        self.done.add((a.name, self.v) if a.stage in ("train", "tune", "ensemble") and a.fit is None else a.name)
        if a.stage in ("data", "features") and out.get("kept"):
            self.done.add(a.name)
        entry = out.get("entry")
        score = out.get("score", entry["score"] if entry else None)
        if entry is not None:
            name = f"{a.name}#{len(self.decisions) + 1}"
            self.models[name] = entry
            if entry["score"] > self.best["score"]:
                self.best = {"name": name, "score": entry["score"]}
        z = {}
        if not failed and score is not None:
            z = {"score": (score - pred.score) / learned["raw_sd"]["score"],
                 "seconds": (math.log(max(secs, 1e-4)) - math.log(pred.seconds)) / learned["raw_sd"]["seconds"]}
        rec = {"v": 1, "session": self.session, "ts": time.time(), "context": self.ctx,
               "action": {"name": a.name, "stage": a.stage, "family": a.family, "fraction": a.fraction, "round": a.round, "bucket": bucket},
               "prior": prior.to_dict(), "predicted": pred.to_dict(), "learned": {k: v for k, v in learned.items() if k != "raw_sd"},
               "value": {k: round(v, 6) for k, v in val.items()}, "best_before": best_before["score"],
               "alternatives": [{"name": t[1].name, "net": round(t[0]["net"], 6)} for t in scored[1:4]],
               "actual": {"score": score, "seconds": round(secs, 4), "failed": failed, "error": error, "kept": out.get("kept")},
               "z": z}
        self.ledger.append(rec)
        lo, hi = pred.score - _Z80 * pred.score_sd, pred.score + _Z80 * pred.score_sd
        rng_raw = sorted((self._unnorm(lo), self._unnorm(hi)))
        self.decisions.append(Decision(
            len(self.decisions) + 1, a.name, a.stage, self._reason(a, val, pred),
            {"low": round(rng_raw[0], 4), "high": round(rng_raw[1], 4), "seconds": round(pred.seconds, 3),
             "p_fail": round(pred.p_fail, 3), "notes": pred.notes, "learned": rec["learned"]},
            round(val["value"], 5), round(val["info"], 5), round(val["cost"], 5), round(val["net"], 5), rec["alternatives"],
            {"metric": None if score is None else round(self._unnorm(score), 5), "seconds": round(secs, 3), "failed": failed,
             "error": error, "kept": out.get("kept")},
            {"name": self.best["name"], "metric": round(self._unnorm(self.best["score"]), 5)}))
        if self.spent_usd >= self.budget:
            over = self.spent_usd - self.budget
            return "budget spent" + (f" (over by ${over:.4f}: '{a.name}' took {_dur(secs)} against {_dur(pred.seconds)} predicted)"
                                     if over > 0.02 * self.budget else "")
        if self.spent_s >= self.time_limit:
            return "time limit reached"
        return None

    def result(self, reason: str) -> AllocationResult:
        own = [d for d in self.decisions if not d.actual["failed"] and d.actual["metric"] is not None]
        inside = [d.predicted["low"] - 1e-9 <= d.actual["metric"] <= d.predicted["high"] + 1e-9 for d in own]
        t_in = [abs(math.log(max(d.actual["seconds"], 1e-4) / max(d.predicted["seconds"], 1e-4))) <=
                _Z80 * self._logsd_of(d) for d in own]
        cal = {"score_within_80": round(sum(inside) / len(inside), 3) if inside else None,
               "seconds_within_80": round(sum(t_in) / len(t_in), 3) if t_in else None, "ledger": self.ledger.calibration(),
               "value": self.value_source}
        if self.best["name"] == "baseline":
            return AllocationResult(self.metric, self.task, "baseline", None, None, round(self.base_raw, 5), None, self.decisions,
                                    round(self.spent_usd, 5), round(self.spent_s, 3), round(self.budget, 4), reason, cal,
                                    session=self.session)
        entry = self.models[self.best["name"]]
        test = self._evaluate(entry, "test")
        ver = self.versions[entry["version"]]
        export = self._export_parts(entry, ver, test)
        return AllocationResult(self.metric, self.task, self._label(entry), round(self._unnorm(entry["score"]), 5), round(test, 5),
                                round(self.base_raw, 5), entry["model"], self.decisions, round(self.spent_usd, 5),
                                round(self.spent_s, 3), round(self.budget, 4), reason, cal,
                                families=list(entry.get("member_families") or [entry["family"]]), kept_steps=list(ver["step_names"]),
                                session=self.session, _predictor=self._predictor(entry, ver["steps"], ver["kinds"]), _export=export)

    _AUTOML_METRIC = {"auc": "roc_auc", "accuracy": "accuracy", "f1": "f1_macro", "r2": "r2",
                      "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}

    def _export_parts(self, entry: dict, ver: dict, test: float) -> dict:
        """What :meth:`AllocationResult.save` writes: the model and a manifest in AutoML's format."""
        import dataclasses

        from ..core import Pipeline as MPipeline
        if entry.get("custom"):
            return {"problem": f"the best model ({entry['family']}) was given as fit=; save it yourself"}
        if any(p is None for p in ver["pipes"]):
            bad = [n for n, p in zip(ver["step_names"], ver["pipes"]) if p is None]
            return {"problem": f"the kept step {bad[0]!r} is a plain function; make it an MLPilot step (mlpilot.FunctionStep) to save"}
        pre = None
        if ver["pipes"]:
            pre = MPipeline([s for p in ver["pipes"] for s in p.steps], name="allocation steps")
            first, last = ver["pipes"][0], ver["pipes"][-1]
            for attr, src in (("input_schema_", first), ("output_schema_", last), ("fitted_at_", last)):
                if hasattr(src, attr):
                    setattr(pre, attr, getattr(src, attr))
        name = self._AUTOML_METRIC[self.metric]
        sign = 1.0 if self.higher else -1.0
        trials = [{"model": d.action, "score": None if d.actual["metric"] is None else sign * d.actual["metric"], "std": 0.0,
                   "params": {}, "seconds": d.actual["seconds"], "error": d.actual["error"]} for d in self.decisions]
        best = {"model": self._label(entry), "score": sign * self._unnorm(entry["score"]), "std": 0.0, "params": entry.get("params") or {},
                "seconds": entry.get("seconds", 0.0), "error": None}
        manifest = {"target": self.target, "task": dataclasses.asdict(self.task_info), "metric": name,
                    "classes": list(self.classes) if self.classify else None, "feature_kinds": ver["kinds"], "dropped_leaky": [],
                    "best": best, "trials": trials, "cv": "allocation: decided on a validation split, reported on a test split",
                    "n_rows": self.n_train, "n_features": len(ver["kinds"]), "fit_seconds": round(self.spent_s, 3), "leakage": None,
                    "conformal": None, "class_weight": None,
                    "allocation": {"session": self.session, "decisions": len(self.decisions), "spent_usd": round(self.spent_usd, 6),
                                   "validation": round(self._unnorm(entry["score"]), 6), "test": round(test, 6),
                                   "kept_steps": list(ver["step_names"])}}
        return {"model": entry["model"], "manifest": manifest, "preprocess": pre}

    def _logsd_of(self, d: Decision) -> float:
        for r in reversed(self.ledger.records()):
            if r.get("session") == self.session and r["action"]["name"] == d.action:
                return r["predicted"]["seconds_logsd"]
        return 1.0

    def _predictor(self, entry, steps, kinds):
        classes = getattr(self, "classes", None)

        def predict(df):
            import polars as pl
            df = df if isinstance(df, pl.DataFrame) else pl.from_pandas(df)
            for s in steps:
                df = s(df)
            X = df.drop(self.target) if entry.get("custom") else self._X(df, kinds)
            out = np.asarray(entry["model"].predict(X))
            if classes is not None and not entry.get("custom"):
                return [classes[int(i)] for i in out]
            return out.tolist()
        return predict


_Z80 = 1.2816


class _Blend:
    """Equal-weight average of models' probabilities (classification) or predictions (regression)."""

    def __init__(self, models, classify):
        self.models, self.classify = models, classify

    def predict_proba(self, X):
        return np.mean([np.asarray(m.predict_proba(X), dtype=float) for m in self.models], axis=0)

    def predict(self, X):
        if self.classify:
            return self.predict_proba(X).argmax(1)
        return np.mean([np.asarray(m.predict(X), dtype=float) for m in self.models], axis=0)


def allocate(data, target: str, *, metric: str = "auto", budget_usd: float | None = None, time_limit_s: float | None = None,
             utility: Utility | None = None, families: list | None = None, actions: list | None = None,
             ledger: ComputeLedger | str | None = None, max_steps: int = 40, seed: int = 0, log=None,
             on_decision: Callable | None = None) -> AllocationResult:
    """Spend up to ``budget_usd`` (or ``time_limit_s``) of compute on ``data`` where it is expected to pay most.

    ``utility`` says what a point of the metric is worth; ``families`` limits the model families;
    ``actions`` adds your own data, feature or model steps; ``ledger`` (a :class:`ComputeLedger` or a
    path) keeps the decisions so later runs predict better. ``on_decision(decision, spent_usd)`` is called
    after each computation (for progress). Returns an :class:`AllocationResult`.
    """
    if isinstance(ledger, (str, bytes)) or hasattr(ledger, "__fspath__"):
        ledger = ComputeLedger(ledger)
    al = _Allocator(data, target, metric=metric, budget_usd=budget_usd, time_limit_s=time_limit_s, utility=utility,
                    families=families, actions=actions, ledger=ledger, seed=seed, log=log)
    reason = None
    for _ in range(max_steps):
        n = len(al.decisions)
        reason = al.step()
        if on_decision is not None and len(al.decisions) > n:
            on_decision(al.decisions[-1], al.spent_usd)
        if reason:
            break
    return al.result(reason or f"stopped after {max_steps} decisions")


__all__ = ["Action", "AllocationResult", "Decision", "Utility", "allocate", "expected_improvement", "gaussian_expectation"]
