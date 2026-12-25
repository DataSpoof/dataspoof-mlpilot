"""Saving and loading trained models.

A saved model is a directory:

* ``manifest.json``   what was trained, how it scored, library versions, and the SHA-256 of
                      the model file;
* ``model.joblib``    the fitted scikit-learn estimator (trained models can't be expressed as
                      JSON, so joblib/pickle is the standard format);
* ``preprocess.json`` the fitted cleaning/feature pipeline (plain JSON, as everywhere else).

Loading verifies the checksum before unpickling, which catches a corrupted or swapped model
file, then unpickles with an allowlist (``mlpilot.safe_pickle``) so a booby-trapped file can't run code.
Pass ``trusted=True`` to ``load_model`` (or set ``AC_TRUST_PICKLES=1``) for models you built yourself that use
classes outside the allowlist.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import hashlib
import json
import platform
import warnings
from pathlib import Path

import polars as pl

from ..core import MLPilotWarning, Pipeline
from ..quality.checks import jsonable

FORMAT = "dataspoof.automl"
FORMAT_VERSION = 1
MODEL_FILE, MANIFEST_FILE, PREPROCESS_FILE = "model.joblib", "manifest.json", "preprocess.json"
_TRUSTED = contextvars.ContextVar("mlpilot_trusted_pickles", default=None)


@contextlib.contextmanager
def trust(trusted: bool | None):
    """Within the block, load pickles with (False) or without (True) the allowlist; None: the default."""
    token = _TRUSTED.set(trusted)
    try:
        yield
    finally:
        _TRUSTED.reset(token)


def unpickle(model_path):
    """Load a joblib file: with the allowlist unless trusted (see ``mlpilot.safe_pickle``)."""
    from ..safe_pickle import safe_load, trusted_by_default
    trusted = _TRUSTED.get()
    if trusted is None:
        trusted = trusted_by_default()
    if trusted:
        import joblib
        return joblib.load(model_path)
    return safe_load(model_path)


def file_sha256(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def versions() -> dict:
    from importlib import metadata
    out = {"python": platform.python_version(), "polars": pl.__version__}
    for key, pkg in (("scikit-learn", "scikit-learn"), ("mlpilot", "dataspoof-mlpilot"), ("lightgbm", "lightgbm"),
                     ("xgboost", "xgboost")):
        try:
            out[key] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def save_artifact(path, kind: str, model, manifest: dict, preprocess: Pipeline | None) -> Path:
    import joblib

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path / MODEL_FILE)
    if preprocess is not None:
        preprocess.save(path / PREPROCESS_FILE)
    full = {"format": FORMAT, "format_version": FORMAT_VERSION, "kind": kind, **manifest,
            "saved_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "versions": versions(), "model_file": MODEL_FILE,
            "model_sha256": file_sha256(path / MODEL_FILE)}
    (path / MANIFEST_FILE).write_text(json.dumps(jsonable(full), indent=2, ensure_ascii=False),
                                      encoding="utf-8")
    return path


def load_artifact(path, kind: str):
    """Return ``(manifest, model, preprocess)`` after verifying the model checksum."""
    path = Path(path)
    manifest = json.loads((path / MANIFEST_FILE).read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT or manifest.get("kind") != kind:
        raise ValueError(f"{path} is not a saved {kind} model")
    if manifest.get("format_version", 0) > FORMAT_VERSION:
        raise ValueError(f"{path} was saved by a newer version; upgrade mlpilot")
    model_path = path / manifest["model_file"]
    if file_sha256(model_path) != manifest["model_sha256"]:
        raise ValueError(f"{model_path} doesn't match the checksum in its manifest; it may be "
                         f"corrupted or replaced. Refusing to load it.")
    saved = manifest.get("versions", {}).get("scikit-learn")
    current = versions().get("scikit-learn")
    if saved and current and saved != current:
        warnings.warn(f"Model was trained with scikit-learn {saved}; you have {current}. "
                      f"Predictions may differ or loading may fail.", MLPilotWarning, stacklevel=3)
    model = unpickle(model_path)
    preprocess = Pipeline.load(path / PREPROCESS_FILE) if (path / PREPROCESS_FILE).exists() else None
    return manifest, model, preprocess
