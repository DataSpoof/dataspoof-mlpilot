"""Training at scale. Distributed preprocessing and distributed training are different capabilities;
this module covers the training side:

* ``IncrementalTrainer`` - out-of-core / online learning: streams batches into any scikit-learn model with
  ``partial_fit`` (SGD classifier / regressor, passive-aggressive, naive Bayes, MiniBatchKMeans,
  IncrementalPCA), with a held-out stream for early stopping and checkpoints to resume.
* ``distributed_cv`` - cross-validation folds trained in parallel on any back-end.
* ``distributed_search`` - hyperparameter search: candidate configs evaluated in parallel (Optuna's
  ask / tell when installed, else random search), each trial on a worker.
* ``predict_dataset`` - distributed batch inference: every partition scored by a worker that loads the
  saved model once; resumable ``Job`` output.
* ``shard_dataset`` / ``torchrun_command`` - per-rank shards of a dataset for PyTorch DistributedDataParallel
  (``VisionClassifier`` / ``AudioClassifier`` already train under ``torchrun``) and the launch command.
* ``train_lightgbm_dask`` - LightGBM's own distributed training over a Dask cluster (when installed).
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def _xy(df: pl.DataFrame, target: str, features=None):
    feats = features or [c for c in df.columns if c != target]
    X = df.select(feats).to_numpy().astype(np.float64)
    y = df[target].to_numpy() if target in df.columns else None
    return np.nan_to_num(X), y


class IncrementalTrainer:
    """``IncrementalTrainer(SGDClassifier(), target="label").fit(dataset)`` - one pass (``epochs``) per
    streamed batch; the model never sees the whole dataset at once."""

    def __init__(self, model=None, *, target: str, features=None, task: str = "auto", epochs: int = 1, batch_rows: int = 50_000,
                 holdout: float = 0.05, patience: int = 3, checkpoint: str | None = None, classes=None, seed: int = 0):
        self.model, self.target, self.features, self.task = model, target, features, task
        self.epochs, self.batch_rows, self.holdout, self.patience = epochs, batch_rows, holdout, patience
        self.checkpoint, self.classes, self.seed = checkpoint, classes, seed
        self.history_: list = []
        self.scaler_: Any = None

    def _default_model(self, classification: bool):
        from sklearn.linear_model import SGDClassifier, SGDRegressor
        return SGDClassifier(loss="log_loss", random_state=self.seed) if classification else SGDRegressor(random_state=self.seed)

    def fit(self, dataset, *, classes=None):
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(self.seed)
        start_batch = 0
        if self.checkpoint and Path(self.checkpoint).exists():
            state = pickle.loads(Path(self.checkpoint).read_bytes())
            self.model, self.scaler_, self.history_, start_batch = state["model"], state["scaler"], state["history"], state["batch"]
        cols = None if self.features is None else list(self.features) + [self.target]
        classes = classes or self.classes
        if classes is None and self.task in ("auto", "classification"):
            prof = dataset.profile(columns=[self.target])
            row = prof.row(0, named=True)
            numeric_target = row["mean"] is not None
            if self.task == "classification" or not numeric_target or row["approx_distinct"] <= 20:
                classes = np.array(sorted(dataset.sql(f'SELECT DISTINCT "{self.target}" AS c FROM data')["c"].drop_nulls().to_list()))
        classification = classes is not None
        self.classification_ = classification
        if self.model is None:
            self.model = self._default_model(classification)
        if self.scaler_ is None:
            self.scaler_ = StandardScaler()
        hold_X, hold_y = [], []
        best, bad, n_batch = -np.inf, 0, 0
        for epoch in range(self.epochs):
            for b in dataset.batches(columns=cols, batch_rows=self.batch_rows):
                n_batch += 1
                if n_batch <= start_batch:
                    continue
                b = b.filter(pl.col(self.target).is_not_null())
                X, y = _xy(b, self.target, self.features)
                mask = rng.random(len(X)) < self.holdout
                if epoch == 0 and mask.any() and sum(len(h) for h in hold_X) < 200_000:
                    hold_X.append(X[mask])
                    hold_y.append(y[mask])
                X, y = X[~mask], y[~mask]
                if not len(X):
                    continue
                self.scaler_.partial_fit(X)
                Xs = self.scaler_.transform(X)
                if classification:
                    self.model.partial_fit(Xs, y, classes=classes)
                else:
                    self.model.partial_fit(Xs, y)
                if hold_X and n_batch % 5 == 0:
                    score = float(self.model.score(self.scaler_.transform(np.vstack(hold_X)), np.concatenate(hold_y)))
                    self.history_.append({"batch": n_batch, "epoch": epoch, "holdout_score": round(score, 5)})
                    if score > best + 1e-4:
                        best, bad = score, 0
                    else:
                        bad += 1
                if self.checkpoint:
                    tmp = Path(str(self.checkpoint) + ".tmp")
                    tmp.write_bytes(pickle.dumps({"model": self.model, "scaler": self.scaler_, "history": self.history_,
                                                  "batch": n_batch}))
                    tmp.replace(self.checkpoint)
                if self.patience and bad >= self.patience:
                    break
            if self.patience and bad >= self.patience:
                break
        if hold_X:
            self.holdout_score_ = float(self.model.score(self.scaler_.transform(np.vstack(hold_X)), np.concatenate(hold_y)))
        return self

    def predict(self, df: pl.DataFrame):
        X, _ = _xy(df, self.target, self.features)
        return self.model.predict(self.scaler_.transform(X))

    def predict_proba(self, df: pl.DataFrame):
        X, _ = _xy(df, self.target, self.features)
        return self.model.predict_proba(self.scaler_.transform(X))

    def save(self, path) -> Path:
        Path(path).write_bytes(pickle.dumps(self))
        return Path(path)


class _Fold:
    def __init__(self, make_model, X, y, scorer):
        self.make_model, self.X, self.y, self.scorer = make_model, X, y, scorer

    def __call__(self, split):
        tr, te = split
        m = self.make_model()
        t0 = time.perf_counter()
        m.fit(self.X[tr], self.y[tr])
        score = self.scorer(m, self.X[te], self.y[te]) if self.scorer else m.score(self.X[te], self.y[te])
        return {"score": float(score), "seconds": round(time.perf_counter() - t0, 3)}


def distributed_cv(make_model, X, y, *, folds: int = 5, backend: str = "local", workers: int | None = None, scorer=None,
                   stratify: bool = True, seed: int = 0) -> dict:
    """K-fold cross-validation with folds trained in parallel. ``make_model``: a zero-argument factory."""
    from sklearn.model_selection import KFold, StratifiedKFold

    from .executor import Executor
    X, y = np.asarray(X), np.asarray(y)
    cv = StratifiedKFold(folds, shuffle=True, random_state=seed) if stratify and len(np.unique(y)) < 50 else \
        KFold(folds, shuffle=True, random_state=seed)
    splits = list(cv.split(X, y))
    with Executor.create(backend, workers=workers or folds) as ex:
        res = ex.map(_Fold(make_model, X, y, scorer), splits)
    scores = [r["score"] for r in res]
    return {"scores": scores, "mean": float(np.mean(scores)), "std": float(np.std(scores)), "folds": folds}


class _Trial:
    def __init__(self, make_model, X, y, folds, scorer, seed):
        self.make_model, self.X, self.y, self.folds, self.scorer, self.seed = make_model, X, y, folds, scorer, seed

    def __call__(self, params):
        from sklearn.model_selection import KFold
        scores = []
        for tr, te in KFold(self.folds, shuffle=True, random_state=self.seed).split(self.X):
            m = self.make_model(**params)
            m.fit(self.X[tr], self.y[tr])
            scores.append(self.scorer(m, self.X[te], self.y[te]) if self.scorer else m.score(self.X[te], self.y[te]))
        return float(np.mean(scores))


def _sample_params(space: dict, rng) -> dict:
    out = {}
    for k, v in space.items():
        if isinstance(v, list):
            out[k] = v[int(rng.integers(len(v)))]
        elif isinstance(v, tuple) and len(v) == 3 and v[2] == "log":
            out[k] = float(np.exp(rng.uniform(np.log(v[0]), np.log(v[1]))))
        elif isinstance(v, tuple) and all(isinstance(x, int) for x in v[:2]):
            out[k] = int(rng.integers(v[0], v[1] + 1))
        elif isinstance(v, tuple):
            out[k] = float(rng.uniform(v[0], v[1]))
        else:
            out[k] = v
    return out


def distributed_search(make_model, space: dict, X, y, *, trials: int = 20, parallel: int = 4, backend: str = "local",
                       folds: int = 3, scorer=None, seed: int = 0) -> dict:
    """Hyperparameter search with ``parallel`` trials at a time on any back-end. ``space``: ``{"alpha": (1e-5, 1e-1, "log"),
    "max_depth": (2, 10), "loss": ["hinge", "log_loss"]}``. Uses Optuna's TPE (ask / tell) when installed."""
    from .executor import Executor
    X, y = np.asarray(X), np.asarray(y)
    rng = np.random.default_rng(seed)
    trial_fn = _Trial(make_model, X, y, folds, scorer, seed)
    history: list = []
    try:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    except ImportError:
        study = None
    with Executor.create(backend, workers=parallel) as ex:
        done = 0
        while done < trials:
            n = min(parallel, trials - done)
            if study is not None:
                asked = [study.ask() for _ in range(n)]
                params = []
                for t in asked:
                    p: dict = {}
                    for k, v in space.items():
                        if isinstance(v, list):
                            p[k] = t.suggest_categorical(k, v)
                        elif isinstance(v, tuple) and len(v) == 3 and v[2] == "log":
                            p[k] = t.suggest_float(k, v[0], v[1], log=True)
                        elif isinstance(v, tuple) and all(isinstance(x, int) for x in v[:2]):
                            p[k] = t.suggest_int(k, v[0], v[1])
                        elif isinstance(v, tuple):
                            p[k] = t.suggest_float(k, v[0], v[1])
                        else:
                            p[k] = v
                    params.append(p)
            else:
                params = [_sample_params(space, rng) for _ in range(n)]
            scores = ex.map(trial_fn, params, raise_errors=False)
            for i, (p, s) in enumerate(zip(params, scores)):
                ok = not isinstance(s, BaseException)
                history.append({"params": p, "score": float(s) if ok else None, "error": None if ok else str(s)})
                if study is not None:
                    if ok:
                        study.tell(asked[i], float(s))
                    else:
                        study.tell(asked[i], state=optuna.trial.TrialState.FAIL)
            done += n
    good = [h for h in history if h["score"] is not None]
    best = max(good, key=lambda h: h["score"]) if good else None
    return {"best_params": best["params"] if best else None, "best_score": best["score"] if best else None,
            "trials": pl.DataFrame([{**h["params"], "score": h["score"]} for h in history])}


class _Scorer:
    def __init__(self, model_path, keep, proba):
        self.model_path, self.keep, self.proba = str(model_path), keep, proba

    def __call__(self, df: pl.DataFrame) -> pl.DataFrame:
        from ..scale import _cached_model
        model = _cached_model(self.model_path)
        pred = model.predict(df)
        out = df.select([c for c in (self.keep or []) if c in df.columns]).with_columns(pl.Series("prediction", pred))
        if self.proba and hasattr(model, "predict_proba"):
            try:
                out = pl.concat([out, model.predict_proba(df)], how="horizontal")
            except Exception:  # noqa: BLE001 - regression models
                pass
        return out


def predict_dataset(model_path, dataset, output: str, *, keep=None, proba: bool = True, backend: str = "auto",
                    workers: int | None = None, **job_kw):
    """Distributed batch inference with a saved MLPilot model (``AutoML.save`` / ``load_model``); resumable."""
    from .jobs import Job
    return Job(job_kw.pop("name", "predict"), dataset, _Scorer(model_path, keep, proba), output, backend=backend,
               workers=workers, models={"model": str(model_path)}, **job_kw).run()


def shard_dataset(dataset, *, rank: int, world_size: int):
    """The files (or partitions) this rank of a distributed training job should read - disjoint across ranks."""
    from .dataset import BigDataset
    files = [f for i, f in enumerate(dataset.files) if i % world_size == rank]
    return BigDataset(files, storage=dataset.storage, uri=dataset.uri)


def torchrun_command(script: str, *, nproc_per_node: int | str = "gpu", nnodes: int = 1, node_rank: int = 0,
                     master_addr: str = "127.0.0.1", master_port: int = 29500, args=()) -> list:
    """The ``torchrun`` command for multi-GPU / multi-node training of a script that uses ``VisionClassifier`` /
    ``AudioClassifier`` (they pick up DistributedDataParallel from the environment)."""
    return ["torchrun", f"--nproc_per_node={nproc_per_node}", f"--nnodes={nnodes}", f"--node_rank={node_rank}",
            f"--master_addr={master_addr}", f"--master_port={master_port}", script, *map(str, args)]


def train_lightgbm_dask(dataset, target: str, *, features=None, params: dict | None = None, address: str | None = None,
                        task: str = "classification"):
    """LightGBM data-parallel training on a Dask cluster (``pip install lightgbm 'dask[distributed]'``)."""
    try:
        import dask.dataframe as dd
        import lightgbm as lgb
        from distributed import Client, LocalCluster
    except ImportError as exc:
        raise ImportError("train_lightgbm_dask needs: pip install lightgbm 'dask[distributed]'") from exc
    paths = [f.path for f in dataset.tabular_files]
    client = Client(address) if address else Client(LocalCluster(dashboard_address=None))
    try:
        ddf = dd.read_parquet(paths) if dataset.tabular_files[0].format == "parquet" else dd.read_csv(paths)
        feats = features or [c for c in ddf.columns if c != target and str(ddf[c].dtype) not in ("object", "string")]
        X, y = ddf[feats], ddf[target]
        est = (lgb.DaskLGBMClassifier if task == "classification" else lgb.DaskLGBMRegressor)(client=client, **(params or {}))
        est.fit(X, y)
        return est.to_local()
    finally:
        client.close()
