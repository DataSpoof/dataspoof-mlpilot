"""Engine discovery: built-in engines, engines registered at run time, and plugins from other
installed distributions (Python entry points in the ``mlpilot.engines`` group).

A plugin distribution declares, in its ``pyproject.toml``::

    [project.entry-points."mlpilot.engines"]
    lidar = "mlpilot_lidar.plugin:LidarEngine"

Discovery only imports the engine *class* (keep that module light); the engine's heavy
dependencies are imported when it runs. ``list_engines()`` reports which engines are usable here
and how to install the rest.
"""

from __future__ import annotations

import importlib
from importlib.metadata import entry_points

import polars as pl

from .base import EnginePipeline, ModalityEngine

BUILTIN = {
    "tabular": "mlpilot.engines.builtin:TabularEngine",
    "text": "mlpilot.engines.builtin:TextEngine",
    "image": "mlpilot.engines.builtin:ImageEngine",
    "audio": "mlpilot.engines.builtin:AudioEngine",
    "video": "mlpilot.engines.builtin:VideoEngine",
    "multimodal": "mlpilot.engines.multimodal:MultimodalEngine",
}
_RUNTIME: dict = {}
_ALIASES = {"vision": "image", "images": "image", "nlp": "text", "speech": "audio", "table": "tabular", "tables": "tabular"}


def _load(spec: str):
    module, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(module), attr)
    if isinstance(obj, type) and issubclass(obj, ModalityEngine):
        return obj
    if callable(obj):                              # a register() function returning the class
        obj = obj()
    if not (isinstance(obj, type) and issubclass(obj, ModalityEngine)):
        raise TypeError(f"{spec} is not a ModalityEngine subclass")
    return obj


def _plugins() -> dict:
    try:
        eps = entry_points(group="mlpilot.engines")
    except Exception:                              # pragma: no cover - broken metadata
        return {}
    return {ep.name: ep.value for ep in eps}


def register_engine(cls: type, name: str | None = None) -> type:
    """Register an engine class at run time (also usable as a class decorator)."""
    if not (isinstance(cls, type) and issubclass(cls, ModalityEngine)):
        raise TypeError("register_engine needs a ModalityEngine subclass")
    _RUNTIME[name or cls.name] = cls
    return cls


def engine_specs() -> dict:
    """``{name: (source, spec_or_class)}``: built-ins first, then plugins, then run-time engines."""
    out: dict = {n: ("builtin", s) for n, s in BUILTIN.items()}
    for n, s in _plugins().items():
        if n not in out or out[n][1] != s:
            out.setdefault(n, ("plugin", s))
    for n, c in _RUNTIME.items():
        out[n] = ("runtime", c)
    return out


def engine_class(name: str) -> type:
    name = _ALIASES.get(name, name)
    specs = engine_specs()
    if name not in specs:
        raise KeyError(f"Unknown engine {name!r}; available: {sorted(specs)}")
    spec = specs[name][1]
    return spec if isinstance(spec, type) else _load(spec)


def get_engine(name: str, **kw) -> ModalityEngine:
    """An engine instance by name (``tabular``, ``text``, ``image``/``vision``, ``audio``, ``video``,
    ``multimodal`` or any installed plugin)."""
    return engine_class(name)(**kw)


def list_engines() -> pl.DataFrame:
    """Every known engine: whether it can run here, what is missing, and how to install it."""
    rows = []
    for name, (source, spec) in engine_specs().items():
        try:
            cls = spec if isinstance(spec, type) else _load(spec)
            miss = cls.missing()
            rows.append({"engine": name, "modality": cls.modality, "source": source, "installed": not miss,
                         "missing": ", ".join(miss) or None, "install": cls.install_hint(),
                         "description": cls.description})
        except Exception as exc:                   # a broken plugin must not hide the others
            rows.append({"engine": name, "modality": None, "source": source, "installed": False,
                         "missing": f"failed to load: {type(exc).__name__}: {exc}"[:200], "install": None,
                         "description": None})
    return pl.DataFrame(rows)


def engines_report() -> str:
    lines = ["Installed MLPilot engines:", ""]
    for r in list_engines().iter_rows(named=True):
        mark = "✓" if r["installed"] else "✗"
        tail = "" if r["installed"] else f"   ({r['missing']}; {r['install']})"
        lines.append(f"  {mark} {r['engine']:<11} {r['description'] or ''}{tail}")
    return "\n".join(lines)


def detect_modality(source) -> str:
    """The engine best suited to ``source`` (a DataFrame, file, folder, glob or list of files)."""
    best, score = "tabular", 0.0
    for name in BUILTIN:
        try:
            s = engine_class(name)().can_handle(source)
        except Exception:
            continue
        if s > score:
            best, score = name, s
    return best


def auto_pipeline(source, target: str = "label", **kw) -> EnginePipeline:
    """Pick the engine for ``source`` and return an unfitted pipeline: ``auto_pipeline(src, "y").fit(src)``."""
    name = detect_modality(source)
    engine = get_engine(name)
    engine.require()
    return EnginePipeline(engine, target=target, **kw)
