"""Multimodal engine: one table whose columns hold tabular values, free text and paths to images,
audio or video files, fused into one model.

* **Detection:** each column's modality is inferred (file extensions of its values, text length),
  or given explicitly: ``modalities={"review": "text", "photo": "image", "call": "audio"}``.
* **Features:** every media column is turned into numeric features by its engine's extractor
  (prefixed ``<column>__``); text columns are embedded inside the model pipeline (TF-IDF + SVD,
  or sentence embeddings); tabular columns go through the usual cleaning and features.
* **Fusion:** early fusion (concatenated features) trained with AutoML.
* **Missing modalities:** a row without a file (or with an unreadable one) keeps its other
  modalities: its features for that column are missing (imputed by the pipeline) and a
  ``<column>__missing`` indicator is added, so the model can learn from absence too.
* **Evaluation:** held-out metrics plus *modality importance*: how much the metric drops when a
  whole modality is shuffled across rows.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from .base import EnginePipeline, ModalityEngine
from .builtin import _frame

_EXTS = {"image": (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"),
         "audio": (".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif"),
         "video": (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv")}
MEDIA = ("image", "audio", "video")


def detect_column_modalities(df: pl.DataFrame, target: str | None = None) -> dict:
    """``{column: modality}`` for every column but the target: ``image`` / ``audio`` / ``video`` when
    most values are paths with that extension, ``text`` for long varied strings, else ``tabular``."""
    out = {}
    for c, t in df.schema.items():
        if c == target:
            continue
        kind = "tabular"
        if t == pl.String:
            s = df[c].drop_nulls().head(500)
            if s.len():
                low = s.str.to_lowercase()
                for mod, exts in _EXTS.items():
                    share = sum(int(low.str.ends_with(e).sum()) for e in exts) / s.len()
                    if share > 0.6:
                        kind = mod
                        break
                if kind == "tabular" and s.n_unique() > 0.5 * s.len():
                    from ..quality.profile import text_length
                    chars = text_length(s)                     # CJK characters weigh more than Latin letters
                    words = float(s.str.split(" ").list.len().mean() or 0)  # type: ignore[arg-type]
                    if chars > 30 or words >= 3:               # varied, sentence-like values
                        kind = "text"
        out[c] = kind
    return out


def _extractor(modality: str):
    if modality == "image":
        from ..media import image_features
        return image_features
    if modality == "audio":
        from ..media import audio_features
        return audio_features
    from ..media.video import video_features
    return video_features


class MultimodalEngine(ModalityEngine):
    name = modality = "multimodal"
    description = "Tables mixing tabular values, text and image/audio/video file paths: fused features, AutoML"
    extra = "multimodal"
    capability = "multimodal"
    requires = ("sklearn",)
    config_keys = ("modalities", "n_frames", "text_components", "feature_columns")
    on_leakage = "warn"            # media features are content; check tabular columns with mlpilot.detect_leakage

    def __init__(self, modalities: dict | None = None, *, n_frames: int = 6, text_components: int = 16,
                 feature_columns: dict | None = None):
        self.modalities = dict(modalities) if modalities else None
        self.n_frames, self.text_components = n_frames, text_components
        # media column -> the feature columns it produced in training; a batch where every row
        # lacks that modality still gets the same (empty) columns at prediction time
        self.feature_columns: dict = dict(feature_columns or {})
        self.groups_: dict = {}

    def config(self) -> dict:
        return {"modalities": self.modalities, "n_frames": self.n_frames, "text_components": self.text_components,
                "feature_columns": self.feature_columns}

    def can_handle(self, source) -> float:
        if not isinstance(source, pl.DataFrame):
            return 0.0
        kinds = set(detect_column_modalities(source).values()) - {"tabular"}
        return 0.95 if len(kinds) >= 2 or (kinds & set(MEDIA)) else 0.0

    def ingest(self, source, *, labels=None, target: str = "label") -> pl.DataFrame:
        df = _frame(source)
        if self.modalities is None:
            self.modalities = {c: m for c, m in detect_column_modalities(df, target).items() if m != "tabular"}
        missing = [c for c in self.modalities if c not in df.columns]
        if missing:
            raise ValueError(f"Columns not in the data: {missing}")
        bad = {c: m for c, m in self.modalities.items() if m not in (*MEDIA, "text", "tabular")}
        if bad:
            raise ValueError(f"Unknown modality for {bad}: use image, audio, video, text or tabular")
        for c, m in self.modalities.items():
            if m in MEDIA and m != "audio":
                mod = "PIL" if m == "image" else "cv2"
                import importlib.util
                if importlib.util.find_spec(mod) is None:
                    raise ImportError(f'Column {c!r} holds {m} files: pip install "dataspoof-mlpilot[{"image" if m == "image" else "video"}]"')
        return df

    def validate(self, dataset, *, target: str = "label"):
        from ..media.image import MediaIssue, MediaQualityReport
        issues, stats = [], {}
        for c, m in (self.modalities or {}).items():
            if m in MEDIA:
                vals = dataset[c]
                absent = vals.null_count()
                lost = [p for p in vals.drop_nulls().unique().to_list() if not Path(p).is_file()]
                stats[c] = {"modality": m, "missing_rows": absent, "missing_files": len(lost)}
                if absent:
                    issues.append(MediaIssue(f"{c}: missing_modality", "low",
                                             f"{absent} of {dataset.height} rows have no {m} ({absent / dataset.height:.0%})", []))
                if lost:
                    issues.append(MediaIssue(f"{c}: files_not_found", "high", f"{len(lost)} {m} path(s) don't exist",
                                             lost[:50]))
            elif m == "text":
                empty = int((dataset[c].is_null() | (dataset[c].str.strip_chars() == "")).sum())
                stats[c] = {"modality": "text", "empty": empty}
                if empty:
                    issues.append(MediaIssue(f"{c}: empty_text", "low", f"{empty} empty text value(s)", []))
        return MediaQualityReport("multimodal", dataset.height, issues, stats)

    def extract_features(self, dataset, **options) -> pl.DataFrame:
        out = dataset
        self.groups_ = {}
        mods = self.modalities or {}
        for c, m in mods.items():
            if m not in MEDIA:
                self.groups_.setdefault(m if m == "tabular" else c, []).append(c)
                continue
            paths = [p for p in dataset[c].drop_nulls().unique().to_list() if Path(p).is_file()]
            kw = {"n_frames": self.n_frames} if m == "video" else {}
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")              # unreadable files become a missing modality
                feats = _extractor(m)(paths, **kw) if paths else pl.DataFrame({"path": []}, schema={"path": pl.String})
            feats = feats.rename({k: f"{c}__{k}" for k in feats.columns if k != "path"}).rename({"path": c})
            expected = self.feature_columns.get(c)
            if expected:                                 # same columns as in training, in the same order
                feats = feats.with_columns([pl.lit(None, dtype=pl.Float64).alias(k) for k in expected
                                            if k not in feats.columns]).select(c, *expected)
            elif len(feats.columns) > 1:
                self.feature_columns[c] = [k for k in feats.columns if k != c]
            cols = [k for k in feats.columns if k != c]
            out = out.join(feats, on=c, how="left")
            flag = f"{c}__missing"
            out = out.with_columns((pl.col(cols[0]).is_null() if cols else pl.lit(True)).cast(pl.Int8).alias(flag)).drop(c)
            self.groups_[c] = [*cols, flag]
        others = [k for k in dataset.columns if k not in mods]
        if others:
            self.groups_.setdefault("tabular", []).extend(others)
        return out

    def model_preprocess(self, target, features):
        texts = [c for c, m in (self.modalities or {}).items() if m == "text"]
        if not texts:
            return "auto"
        from ..cleaners import default_cleaning_pipeline
        from ..core import Pipeline
        from ..features import default_feature_pipeline
        from ..features.text import TextEmbeddings
        n = max(2, min(self.text_components, features.height // 3))
        return Pipeline([*default_cleaning_pipeline().steps, TextEmbeddings(columns=texts, n_components=n, min_df=1),
                         *default_feature_pipeline(target, drop_leakage=False).steps],
                        name="multimodal-engine", target=target)

    def extra_results(self, model, test: pl.DataFrame, pipeline: EnginePipeline) -> dict:
        return {"modality_importance": modality_importance(model, test, self.groups_, target=pipeline.target,
                                                           seed=pipeline.seed)}


def modality_importance(model, test: pl.DataFrame, groups: dict, *, target: str, n_repeats: int = 3,
                        seed: int = 0) -> dict:
    """Drop in the held-out metric when every column of one modality is shuffled together
    (``{group: drop}``, largest first; ``f1_macro`` for classifiers, ``r2`` for regression)."""
    key = "f1_macro" if model.classes_ is not None else "r2"
    base = model.evaluate(test)[key]
    rng = np.random.default_rng(seed)
    out = {}
    for g, cols in groups.items():
        cols = [c for c in cols if c in test.columns and c != target]
        if not cols:
            continue
        drops = []
        for _ in range(n_repeats):
            perm = rng.permutation(test.height)
            shuffled = test.with_columns([test[c].gather(perm).alias(c) for c in cols])
            drops.append(base - model.evaluate(shuffled)[key])
        out[g] = round(float(np.mean(drops)), 4)
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def MultimodalPipeline(target: str = "label", *, modalities: dict | None = None, n_frames: int = 6,
                       text_components: int = 16, **kw) -> EnginePipeline:
    """``MultimodalPipeline("churned", modalities={"notes": "text", "photo": "image"}).fit(df)``"""
    return EnginePipeline(MultimodalEngine(modalities, n_frames=n_frames, text_components=text_components),
                          target=target, **kw)
