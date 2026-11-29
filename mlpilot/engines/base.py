"""The contract every modality engine follows, and the pipeline that runs any engine end to end.

An engine turns raw data of one kind (a table, texts, images, audio, video, or a mix) into a
feature table; the shared :class:`EnginePipeline` then validates, splits, trains with AutoML,
evaluates on a held-out set and returns a standard :class:`EngineResult`, so every modality
produces the same artefacts (dataset metadata, configuration, model, metrics, quality report,
reproducibility manifest, execution log and lineage).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _versions() -> dict:
    from importlib import metadata
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for dist in ("dataspoof-mlpilot", "polars", "numpy", "scikit-learn", "lightgbm", "xgboost", "opencv-python-headless",
                 "pillow", "soundfile", "sentence-transformers"):
        try:
            out[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            pass
    return out


@dataclasses.dataclass
class EngineResult:
    """What every engine pipeline returns."""

    engine: str
    task: str
    target: str
    dataset: dict                 # rows, columns, label distribution, fingerprint, source
    config: dict                  # the pipeline configuration, enough to rebuild it
    model: Any                    # the fitted AutoML
    metrics: dict                 # held-out metrics
    quality: dict | None          # the engine's data-quality report
    manifest: dict                # library versions, platform, seed, timestamps, data fingerprint
    logs: list                    # [{time, step, message, seconds}]
    lineage: dict                 # inputs and outputs
    extras: dict = dataclasses.field(default_factory=dict)   # engine-specific results (e.g. modality importance)

    def summary(self) -> str:
        m = ", ".join(f"{k}={v:.4g}" for k, v in self.metrics.items() if isinstance(v, (int, float)))
        lines = [f"{self.engine} engine · {self.task} on '{self.target}' · {self.dataset.get('rows')} samples, "
                 f"{self.dataset.get('features')} features", f"  held-out: {m}"]
        if self.quality and self.quality.get("issues"):
            lines.append(f"  data quality: {len(self.quality['issues'])} issue type(s) "
                         f"({', '.join(i.get('check', '?') for i in self.quality['issues'][:5])})")
        for k, v in self.extras.items():
            lines.append(f"  {k}: {v}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict:
        return {k: v for k, v in dataclasses.asdict(self).items() if k != "model"}

    def save(self, path) -> Path:
        """Model (``model/``), ``result.json`` (everything else) and ``manifest.json``."""
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save(out / "model")
        self.lineage = {**self.lineage, "outputs": [str(out / "model")]}
        (out / "result.json").write_text(json.dumps(self.to_dict(), indent=2, default=str), encoding="utf-8")
        (out / "manifest.json").write_text(json.dumps(self.manifest, indent=2, default=str), encoding="utf-8")
        return out


class ModalityEngine:
    """Base class for an engine. Subclasses set the class attributes and override the hooks.

    ``requires`` lists importable module names the engine needs; ``extra`` is the pip extra that
    provides them. Discovering an engine never imports them: only running it does."""

    name = "base"
    modality = "base"
    description = ""
    extra: str | None = None
    capability: str = "core"            # the capability package that installs this engine (mlpilot.packages)
    requires: tuple = ()
    file_exts: tuple = ()
    # AutoML's leakage guard drops columns that predict the target almost perfectly - right for
    # business tables, wrong for features computed from the content of an image / sound / clip,
    # where a strong feature is the signal. Content engines only warn (model.leakage_ keeps the report).
    on_leakage: str = "drop"

    # ── capability checks ───────────────────────────────────────────────────
    @classmethod
    def missing(cls) -> list:
        return [r for r in cls.requires if importlib.util.find_spec(r) is None]

    @classmethod
    def installed(cls) -> bool:
        return not cls.missing()

    @classmethod
    def install_hint(cls) -> str:
        from ..packages import requirement
        return f'pip install "{requirement([cls.capability])}"'

    def require(self):
        miss = self.missing()
        if miss:
            raise ImportError(f"The {self.name} engine needs {', '.join(miss)}: {self.install_hint()}")

    def can_handle(self, source) -> float:
        """How confident this engine is that it suits ``source`` (0..1)."""
        return 0.0

    # ── the lifecycle hooks ─────────────────────────────────────────────────
    def ingest(self, source, *, labels=None, target: str = "label") -> pl.DataFrame:
        raise NotImplementedError

    def validate(self, dataset: pl.DataFrame, *, target: str = "label"):
        """A quality report with ``to_dict()`` and ``summary()`` (or ``None``)."""
        return None

    def preprocess(self, dataset: pl.DataFrame) -> pl.DataFrame:
        return dataset

    def extract_features(self, dataset: pl.DataFrame, **options) -> pl.DataFrame:
        raise NotImplementedError

    def model_preprocess(self, target: str, features: pl.DataFrame):
        """The AutoML ``preprocess`` for this engine's features (``"auto"`` by default)."""
        return "auto"

    def create_pipeline(self, config: dict | None = None, **kw) -> "EnginePipeline":
        return EnginePipeline(self, **{**(config or {}), **kw})

    def evaluate(self, model, features: pl.DataFrame) -> dict:
        return model.evaluate(features)

    def extra_results(self, model, test: pl.DataFrame, pipeline: "EnginePipeline") -> dict:
        return {}


def _is_classification(y: pl.Series, task: str) -> bool:
    if task in ("binary", "multiclass", "classification"):
        return True
    if task == "regression":
        return False
    return y.dtype in (pl.String, pl.Categorical, pl.Boolean) or y.n_unique() <= max(2, min(20, y.len() // 10))


def _split(df: pl.DataFrame, target: str, test_size: float, seed: int, classification: bool):
    from sklearn.model_selection import train_test_split
    idx = np.arange(df.height)
    strat = None
    if classification:
        counts = df[target].value_counts()["count"]
        if counts.min() >= 2 and df.height * test_size >= counts.len():
            strat = df[target].cast(pl.String).to_numpy()
    tr, te = train_test_split(idx, test_size=test_size, random_state=seed, stratify=strat)
    return df[sorted(tr.tolist())], df[sorted(te.tolist())]


class EnginePipeline:
    """Ingest → validate → preprocess → features → split → AutoML → evaluate, for any engine.

    ``automl`` holds keyword arguments for :class:`mlpilot.AutoML` (time budget, models, ...);
    ``features`` holds keyword arguments for the engine's feature extractor."""

    def __init__(self, engine: ModalityEngine, *, target: str = "label", task: str = "auto", test_size: float = 0.25,
                 seed: int = 0, automl: dict | None = None, features: dict | None = None, drop_unusable: bool = True):
        self.engine = engine
        self.target, self.task, self.test_size, self.seed = target, task, float(test_size), int(seed)
        self.automl_kw = dict(automl or {})
        self.feature_kw = dict(features or {})
        self.drop_unusable = drop_unusable
        self.model_: Any = None
        self.result_: EngineResult | None = None
        self._logs: list = []

    @property
    def config(self) -> dict:
        return {"engine": self.engine.name, "target": self.target, "task": self.task, "test_size": self.test_size,
                "seed": self.seed, "automl": self.automl_kw, "features": self.feature_kw,
                **getattr(self.engine, "config", lambda: {})()}

    def _step(self, step: str, fn, *args, **kw):
        t0 = time.perf_counter()
        out = fn(*args, **kw)
        self._logs.append({"time": _now(), "step": step, "seconds": round(time.perf_counter() - t0, 3),
                           "message": getattr(out, "shape", None) and f"shape={tuple(out.shape)}" or ""})
        return out

    def _featurize(self, source, labels=None, *, training: bool) -> tuple:
        ds = self._step("ingest", self.engine.ingest, source, labels=labels, target=self.target)
        report = self._step("validate", self.engine.validate, ds, target=self.target) if training else None
        if self.drop_unusable:
            ds = self._step("preprocess", self.engine.preprocess, ds)
        feats = self._step("extract_features", self.engine.extract_features, ds, **self.feature_kw)
        return ds, feats, report

    def fit(self, source, labels=None) -> EngineResult:
        """Train on ``source`` (a path, folder, glob, list of files or DataFrame, per engine).
        Media engines take labels from ``labels`` ({path: label} or a DataFrame with ``path`` and the
        target) or, by default, from each file's parent folder name."""
        from ..automl import AutoML
        from ..orchestration.tools import frame_fingerprint

        self.engine.require()
        self._logs = []
        started = _now()
        ds, feats, report = self._featurize(source, labels, training=True)
        if self.target not in feats.columns:
            raise ValueError(f"No target column '{self.target}' after feature extraction (columns: {feats.columns[:12]})")
        feats = feats.filter(pl.col(self.target).is_not_null())
        if feats.height < 8:
            raise ValueError(f"Only {feats.height} labelled samples: need at least 8 to train and hold out a test set")
        classification = _is_classification(feats[self.target], self.task)
        train, test = self._step("split", _split, feats, self.target, self.test_size, self.seed, classification)
        keep = [c for c in feats.columns if c != "path"]
        kw = {"time_budget": 60, "verbose": False, "seed": self.seed, **self.automl_kw}
        if self.task != "auto":
            kw.setdefault("task", self.task)
        kw.setdefault("on_leakage", self.engine.on_leakage)
        kw.setdefault("preprocess", self.engine.model_preprocess(self.target, train.select(keep)))
        if min(train.height, 1000) < 5 * kw.get("cv", 5):
            kw.setdefault("cv", 3)
        model = self._step("train", AutoML(self.target, **kw).fit, train.select(keep))
        metrics = self._step("evaluate", self.engine.evaluate, model, test.select(keep))
        self.model_ = model
        extras = self.engine.extra_results(model, test.select(keep), self)
        dataset = {"source": str(source) if not isinstance(source, pl.DataFrame) else "<DataFrame>",
                   "modality": self.engine.modality, "rows": feats.height, "train_rows": train.height,
                   "test_rows": test.height, "features": len(keep) - 1, "raw_rows": ds.height,
                   "fingerprint": frame_fingerprint(feats.drop("path", strict=False)),
                   "label_distribution": dict(feats[self.target].cast(pl.String).value_counts().iter_rows())
                   if classification else None}
        manifest = {"created_at": _now(), "started_at": started, "seed": self.seed, "engine": self.engine.name,
                    "config": self.config, "data_fingerprint": dataset["fingerprint"], "versions": _versions(),
                    "best_model": (getattr(model, "best_", None) or {}).get("model"),
                    "cv_score": (getattr(model, "best_", None) or {}).get("score"),
                    "metric": getattr(model, "metric_", None)}
        self.result_ = EngineResult(
            engine=self.engine.name, task=model.task_.task, target=self.target, dataset=dataset, config=self.config,
            model=model, metrics=metrics, quality=report.to_dict() if report is not None else None, manifest=manifest,
            logs=list(self._logs), lineage={"inputs": [dataset["source"]], "outputs": []}, extras=extras)
        return self.result_

    def predict(self, source) -> pl.DataFrame:
        """Predictions for new data: ``path`` (media) or the input rows (tables), plus ``prediction``
        and, for classifiers, one ``proba_<class>`` column per class."""
        if self.model_ is None:
            raise RuntimeError("Call fit() first (or EnginePipeline.load)")
        _, feats, _ = self._featurize(source, None, training=False)
        X = feats.drop("path", strict=False)
        out = feats.select("path") if "path" in feats.columns else feats
        out = out.with_columns(self.model_.predict(X).alias("prediction"))
        if self.model_.classes_ is not None:
            proba = self.model_.predict_proba(X)
            out = pl.concat([out, proba.rename({c: c if c.startswith("proba_") else f"proba_{c}" for c in proba.columns})],
                            how="horizontal")
        return out

    def save(self, path) -> Path:
        if self.model_ is None:
            raise RuntimeError("Nothing to save: call fit() first")
        out = Path(path)
        out.mkdir(parents=True, exist_ok=True)
        if self.result_ is not None:
            self.result_.save(out)
        else:
            self.model_.save(out / "model")
        (out / "pipeline.json").write_text(json.dumps(self.config, indent=2, default=str), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path) -> "EnginePipeline":
        from ..automl import load_model
        from .registry import get_engine
        p = Path(path)
        cfg = json.loads((p / "pipeline.json").read_text(encoding="utf-8"))
        from .registry import engine_class
        engine = get_engine(cfg["engine"], **{k: cfg[k] for k in getattr(engine_class(cfg["engine"]), "config_keys", ())
                                             if k in cfg})
        pipe = cls(engine, target=cfg["target"], task=cfg["task"], test_size=cfg["test_size"], seed=cfg["seed"],
                   automl=cfg.get("automl"), features=cfg.get("features"))
        pipe.model_ = load_model(p / "model")
        return pipe

    def __repr__(self) -> str:
        state = "fitted" if self.model_ is not None else "not fitted"
        return f"{type(self).__name__}(engine={self.engine.name!r}, target={self.target!r}, {state})"
