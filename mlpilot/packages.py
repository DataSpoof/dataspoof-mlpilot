"""Install only what you need: MLPilot's capability packages.

MLPilot is one code base with a lean core (Polars, NumPy, scikit-learn, YAML) and optional
dependency groups. Each capability below maps to those groups and has a slim distribution on
PyPI that installs the core plus exactly those dependencies::

    pip install dataspoof-mlpilot-vision      # core + image / OpenCV / OCR dependencies only
    pip install dataspoof-mlpilot-audio       # core + audio decoding
    mlpilot install vision audio              # the same through the CLI (prints the pip command)

Nothing heavy is imported until it is used, so ``import mlpilot`` works with the core alone and a
missing dependency raises an ImportError that names the package to install.
"""

from __future__ import annotations

import sys
from importlib import metadata

DIST = "dataspoof-mlpilot"

PACKAGES: dict = {
    "core": {"extras": [], "description": "Pipelines, cleaning steps, data quality, contracts, registry, lineage, "
                                          "orchestration engine, domain intelligence"},
    "tabular": {"extras": ["automl", "explain", "excel", "sql", "dashboard"],
                "description": "Tabular data science: ingestion connectors, EDA dashboard, AutoML model families, SHAP"},
    "text": {"extras": ["text", "nlp", "pii", "text-multilingual", "documents"],
             "description": "Multilingual text and NLP: any language, quality, keywords, topics, search, "
                            "documents, classifiers, embeddings, drift"},
    "vision": {"extras": ["image", "vision", "ocr"],
               "description": "Computer vision: dataset intelligence, embeddings, annotation, curation, leakage, "
                              "drift, AutoCV, evaluation, conditions, faces, plates, OCR"},
    "audio": {"extras": ["audio"], "description": "Audio intelligence: dataset reports, speech (VAD, diarization, speakers), "
                                               "sound events, anomalies, music, augmentation, AutoAudio, drift"},
    "video": {"extras": ["video"], "description": "Video: decoding, scenes, motion, quality audits, features"},
    "multimodal": {"extras": ["image", "vision", "audio", "video", "text"],
                   "description": "Multimodal fusion over tables, text, images, audio and video"},
    "bigdata": {"extras": ["bigdata", "distributed"],
                "description": "Big data and distributed execution: streaming datasets, Dask / Ray / Spark, "
                               "checkpointed jobs, catalog, governance, workflows, Kubernetes, benchmarks"},
    "dl": {"extras": ["dl", "dl-keras"],
           "description": "Deep learning: one training contract for tables, sequences and images (PyTorch, Keras), "
                          "GPU selection, checkpoints, DDP, hyperparameter search"},
    "serving": {"extras": ["serve", "onnx", "skops", "signing"],
                "description": "Production serving: WSGI servers, ONNX export, safe formats, model signing"},
    "agents": {"extras": ["llm"], "description": "LLM-assisted goals, narratives and categorical fixes (Claude)"},
    "hub": {"extras": ["hub"], "description": "The MLPilot Hub / Command Center web platform"},
    "integrations": {"extras": ["mlflow", "dvc", "feast", "aws", "azure"],
                     "description": "MLflow, DVC, Feast, AWS and Azure bridges"},
    "all": {"extras": ["all"], "description": "Everything"},
}
ALIASES = {"image": "vision", "images": "vision", "cv": "vision", "nlp": "text", "speech": "audio", "ml": "tabular",
           "dashboard": "hub", "server": "hub", "llm": "agents", "deploy": "serving",
           "distributed": "bigdata", "deep-learning": "dl", "torch": "dl", "pytorch": "dl", "keras": "dl", "dask": "bigdata", "ray": "bigdata", "spark": "bigdata"}


def distribution(name: str) -> str:
    """The slim distribution name for a capability (``vision`` -> ``dataspoof-mlpilot-vision``)."""
    name = ALIASES.get(name, name)
    if name not in PACKAGES:
        raise KeyError(f"Unknown capability {name!r}; choose from {sorted(PACKAGES)}")
    return f"{DIST}-{name}"


def extras_for(names) -> list:
    out: list = []
    for n in names:
        n = ALIASES.get(n, n)
        if n not in PACKAGES:
            raise SystemExit(f"Unknown capability {n!r}; choose from {', '.join(sorted(PACKAGES))}")
        out += [e for e in PACKAGES[n]["extras"] if e not in out]
    return out


def requirement(names) -> str:
    """``dataspoof-mlpilot[...]`` for the given capabilities (what the slim distributions depend on)."""
    extras = extras_for(names)
    return f"{DIST}[{','.join(extras)}]" if extras else DIST


def install_command(names) -> list:
    return [sys.executable, "-m", "pip", "install", requirement(names)]


def _extra_requirements() -> dict:
    """``{extra: [requirement strings]}`` from the installed distribution's metadata."""
    try:
        reqs = metadata.requires(DIST) or []
    except metadata.PackageNotFoundError:
        return {}
    out: dict = {}
    for r in reqs:
        if "extra ==" in r:
            req, _, marker = r.partition(";")
            extra = marker.split("extra ==")[1].strip().strip("'\"")
            out.setdefault(extra, []).append(req.strip())
    return out


def _installed(req: str) -> bool:
    import re
    name = re.split(r"[\s\[<>=!~;]", req, maxsplit=1)[0]
    if name.lower().startswith(DIST):
        return True
    try:
        metadata.version(name)
        return True
    except metadata.PackageNotFoundError:
        return False


def capabilities():
    """Which capability packages are fully installed here (a Polars DataFrame)."""
    import polars as pl
    reqs = _extra_requirements()
    rows = []
    for name, spec in PACKAGES.items():
        if name == "all":
            continue
        need = [r for e in spec["extras"] for r in reqs.get(e, [])
                if "platform_system" not in r]                     # e.g. gunicorn vs waitress
        missing = sorted({r.split(";")[0] for r in need if not _installed(r)})
        rows.append({"capability": name, "installed": not missing, "missing": ", ".join(missing) or None,
                     "install": f"pip install {distribution(name)}", "description": spec["description"]})
    return pl.DataFrame(rows)


__all__ = ["PACKAGES", "ALIASES", "distribution", "extras_for", "requirement", "install_command", "capabilities"]
