"""The built-in engines: tabular, text, image, audio and video.

Each one wraps capabilities MLPilot already has (ingestion and quality checks, text embeddings,
the media feature extractors) behind the :class:`~mlpilot.engines.base.ModalityEngine` contract.
"""

from __future__ import annotations

from collections import Counter

import glob as _glob
from pathlib import Path

import numpy as np
import polars as pl

from .base import EnginePipeline, ModalityEngine

TABULAR_EXTS = (".csv", ".tsv", ".parquet", ".pq", ".json", ".ndjson", ".jsonl", ".xlsx", ".xls", ".arrow", ".feather",
                ".ipc", ".avro", ".gz")
TEXT_EXTS = (".txt", ".md", ".text", ".eml", ".html", ".htm")


def _frame(source) -> pl.DataFrame:
    from ..ingestion import read
    out = read(source) if not isinstance(source, pl.DataFrame) else source
    if isinstance(out, pl.LazyFrame):
        out = out.collect()
    if not isinstance(out, pl.DataFrame):          # pandas / arrow
        out = pl.DataFrame(out)
    return out


def _files(source, exts) -> list:
    if isinstance(source, (str, Path)):
        s = str(source)
        if Path(s).is_dir():
            return sorted(str(p) for p in Path(s).rglob("*") if p.suffix.lower() in exts)
        if Path(s).is_file():
            return [s]
        return sorted(p for p in _glob.glob(s, recursive=True) if Path(p).suffix.lower() in exts)
    if isinstance(source, (list, tuple)):
        return [str(p) for p in source]
    return []


def _ext_share(source, exts) -> float:
    files = _files(source, tuple(e for e in exts))
    if isinstance(source, (str, Path)) and Path(str(source)).is_dir():
        every = [p for p in Path(str(source)).rglob("*") if p.is_file()]
        return len(files) / len(every) if every else 0.0
    return 1.0 if files else 0.0


def _attach_labels(scan: pl.DataFrame, labels, target: str) -> pl.DataFrame:
    """Media scans carry ``label`` (from folders); rename it to the target or join explicit labels."""
    if labels is None:
        return scan.rename({"label": target}) if target != "label" and "label" in scan.columns else scan
    if isinstance(labels, dict):
        lab = pl.DataFrame({"path": [str(k) for k in labels], target: [labels[k] for k in labels]})
    else:
        lab = _frame(labels)
        if target not in lab.columns:
            raise ValueError(f"labels must have a 'path' and a '{target}' column")
        lab = lab.select(pl.col("path").cast(pl.String), target)
    return scan.drop("label").join(lab, on="path", how="left")


class _MediaEngine(ModalityEngine):
    """Shared plumbing for the file-based engines (image, audio, video)."""

    on_leakage = "warn"            # features come from the file's content, not from the label

    def _scan(self, source, label_from_folder: bool = True):
        raise NotImplementedError

    def _report(self, scan):
        raise NotImplementedError

    def _features(self, paths, **options) -> pl.DataFrame:
        raise NotImplementedError

    def can_handle(self, source) -> float:
        return _ext_share(source, self.file_exts)

    def ingest(self, source, *, labels=None, target: str = "label") -> pl.DataFrame:
        self.require()
        scan = self._scan(source, label_from_folder=labels is None)
        if not scan.height:
            raise ValueError(f"No {self.modality} files found in {source!r} (looked for {', '.join(self.file_exts)})")
        self._scan_cols = {c for c in scan.columns if c not in ("path", "label")}   # audit columns, not features
        return _attach_labels(scan, labels, target)

    def validate(self, dataset, *, target: str = "label"):
        scan = dataset.rename({target: "label"}) if target != "label" and target in dataset.columns else dataset
        return self._report(scan)

    def preprocess(self, dataset):
        return dataset.filter(pl.col("error").is_null())

    def extract_features(self, dataset, **options) -> pl.DataFrame:
        feats = self._features(dataset["path"].to_list(), **options)
        if not feats.height:
            raise ValueError(f"No readable {self.modality} files to extract features from")
        audit = getattr(self, "_scan_cols", set()) | (set(feats.columns) - {"path"})
        extra = [c for c in dataset.columns if c not in audit and c != "path"]      # labels and user columns
        return feats.join(dataset.select("path", *extra), on="path", how="left")


class TabularEngine(ModalityEngine):
    name = modality = "tabular"
    description = "Tables (CSV, Parquet, Excel, JSON, SQL, warehouses): cleaning, features, AutoML"
    extra = None
    capability = "core"
    requires = ("sklearn", "polars")
    file_exts = TABULAR_EXTS

    def can_handle(self, source) -> float:
        if isinstance(source, pl.DataFrame):
            return 0.6
        if isinstance(source, (str, Path)):
            s = str(source).lower()
            if "://" in s and not s.startswith(("http://", "https://", "file://")):
                return 0.9                            # database / warehouse / cloud table
            return 1.0 if s.endswith(TABULAR_EXTS) or ".csv" in s else 0.0
        return 0.0

    def ingest(self, source, *, labels=None, target: str = "label") -> pl.DataFrame:
        df = _frame(source)
        if labels is not None:
            raise ValueError("The tabular engine reads the target from a column; pass target=, not labels=")
        return df

    def validate(self, dataset, *, target: str = "label"):
        from ..quality import check_quality
        return check_quality(dataset)

    def preprocess(self, dataset):
        return dataset

    def extract_features(self, dataset, **options) -> pl.DataFrame:
        return dataset                               # AutoML's preprocessing does cleaning + features


class TextEngine(ModalityEngine):
    name = modality = "text"
    description = "Free text (a text column, or a folder of .txt files): cleaning, TF-IDF/SVD or sentence embeddings, AutoML"
    extra = "text"
    capability = "text"
    requires = ("sklearn",)
    file_exts = TEXT_EXTS
    config_keys = ("text_column",)
    on_leakage = "warn"

    def __init__(self, text_column: str | None = None, *, method: str = "tfidf_svd", n_components: int = 32):
        self.text_column, self.method, self.n_components = text_column, method, n_components

    def config(self) -> dict:
        return {"text_column": self.text_column, "embedding_method": self.method, "n_components": self.n_components}

    def can_handle(self, source) -> float:
        if isinstance(source, pl.DataFrame):
            return 0.8 if self._guess_column(source) else 0.0
        return _ext_share(source, self.file_exts)

    @staticmethod
    def _guess_column(df: pl.DataFrame) -> str | None:
        best, best_len = None, 0.0
        for c, t in df.schema.items():
            if t == pl.String:
                s = df[c].drop_nulls().head(500)
                if s.len() and s.n_unique() > 0.5 * s.len():
                    from ..quality.profile import text_length
                    avg = text_length(s)                     # CJK characters weigh more than Latin letters
                    if avg > 30 and avg > best_len:
                        best, best_len = c, avg
        return best

    def ingest(self, source, *, labels=None, target: str = "label") -> pl.DataFrame:
        if isinstance(source, pl.DataFrame) or (isinstance(source, (str, Path)) and str(source).lower().endswith(TABULAR_EXTS)):
            df = _frame(source)
            self.text_column = self.text_column or self._guess_column(df)
            if self.text_column is None or self.text_column not in df.columns:
                raise ValueError("Couldn't find a free-text column: pass TextPipeline(text_column=...)")
            return df
        files = _files(source, self.file_exts)
        if not files:
            raise ValueError(f"No text files found in {source!r}")
        self.text_column = self.text_column or "text"
        rows = [{"path": f, self.text_column: Path(f).read_text(encoding="utf-8", errors="replace"),
                 "label": Path(f).parent.name} for f in files]
        return _attach_labels(pl.DataFrame(rows), labels, target)

    def validate(self, dataset, *, target: str = "label"):
        from ..media.image import MediaIssue, MediaQualityReport
        col = dataset[self.text_column]
        issues = []
        empty = dataset.filter(col.is_null() | (col.str.strip_chars().str.len_chars() == 0))
        if empty.height:
            issues.append(MediaIssue("empty_text", "high", f"{empty.height} empty text(s)", []))
        from ..text.language import detect_language
        from ..text.tokenize import count_tokens
        texts = col.cast(pl.String).to_list()
        words = [count_tokens(t) if t else 0 for t in texts]       # language-aware: CJK characters count
        short = [i for i, n in enumerate(words) if 0 < n < 3]
        if short:
            issues.append(MediaIssue("very_short", "low", f"{len(short)} text(s) shorter than 3 words", short[:50]))
        langs = Counter(detect_language(t) for t in texts[:2000] if t and t.strip())
        langs.pop("und", None)
        dup = dataset.filter(col.is_duplicated() & col.is_not_null())
        if dup.height:
            issues.append(MediaIssue("duplicates", "medium", f"{dup.height} texts appear more than once", []))
        if target in dataset.columns:
            counts = dataset[target].drop_nulls().value_counts(sort=True)["count"].to_list()
            if len(counts) >= 2 and counts[0] >= 5 * counts[-1]:
                issues.append(MediaIssue("label_imbalance", "medium",
                                         f"most common label has {counts[0]} texts, rarest {counts[-1]}", []))
        stats = {"median_chars": col.str.len_chars().median(), "texts": dataset.height,
                 "median_words": float(np.median(words)) if words else 0.0,
                 "languages": dict(langs.most_common(10))}
        if len(langs) > 1:
            main, n_main = langs.most_common(1)[0]
            if n_main >= 0.6 * sum(langs.values()):
                issues.append(MediaIssue("language_mix", "low", f"{sum(langs.values()) - n_main} text(s) are not in the "
                                         f"main language ({main}); {len(langs)} languages found", []))
        return MediaQualityReport("text", dataset.height, issues, stats)

    def preprocess(self, dataset):
        col = pl.col(self.text_column)
        return dataset.filter(col.is_not_null() & (col.str.strip_chars().str.len_chars() > 0))

    def extract_features(self, dataset, **options) -> pl.DataFrame:
        return dataset                               # embeddings are learned inside the model pipeline

    def model_preprocess(self, target, features):
        from ..cleaners import default_cleaning_pipeline
        from ..core import Pipeline
        from ..features import default_feature_pipeline
        from ..features.text import TextEmbeddings
        n = max(2, min(self.n_components, features.height // 3))
        emb = TextEmbeddings(columns=[self.text_column], method=self.method, n_components=n, min_df=1)
        # clean (and de-duplicate) on the original text first, then embed: texts that differ only in
        # tokens the embedding ignores (numbers, ids) must not collapse into duplicate rows
        return Pipeline([*default_cleaning_pipeline().steps, emb,
                         *default_feature_pipeline(target, drop_leakage=False).steps], name="text-engine", target=target)


class ImageEngine(_MediaEngine):
    name = modality = "image"
    description = "Images: quality audit (corrupt, duplicates, blur, exposure), features, AutoML classification"
    extra = "image"
    capability = "vision"
    requires = ("PIL",)
    from ..media.image import IMAGE_EXTS as file_exts

    def _scan(self, source, label_from_folder=True):
        from ..media import scan_images
        return scan_images(source, label_from_folder=label_from_folder)

    def _report(self, scan):
        from ..media import image_quality_report
        return image_quality_report(scan)

    def _features(self, paths, **options):
        from ..media import image_features
        return image_features(paths, **options)


class AudioEngine(_MediaEngine):
    name = modality = "audio"
    description = "Audio: quality audit (silence, clipping, DC offset), resampling, MFCC/spectral features, AutoML"
    extra = "audio"
    capability = "audio"
    requires = ()                                    # WAV needs nothing; soundfile adds FLAC/OGG/MP3
    file_exts = (".wav", ".flac", ".ogg", ".mp3", ".aiff", ".aif")

    def _scan(self, source, label_from_folder=True):
        from ..media import scan_audio
        return scan_audio(source, label_from_folder=label_from_folder)

    def _report(self, scan):
        from ..media import audio_quality_report
        return audio_quality_report(scan)

    def _features(self, paths, **options):
        from ..media import audio_features
        return audio_features(paths, **options)


class VideoEngine(_MediaEngine):
    name = modality = "video"
    description = "Video: decoding, quality audit (frozen, dark, duplicates), scenes, motion, features, AutoML"
    extra = "video"
    capability = "video"
    requires = ("cv2",)
    from ..media.video import VIDEO_EXTS as file_exts

    def _scan(self, source, label_from_folder=True):
        from ..media.video import scan_videos
        return scan_videos(source, label_from_folder=label_from_folder)

    def _report(self, scan):
        from ..media.video import video_quality_report
        return video_quality_report(scan)

    def _features(self, paths, **options):
        from ..media.video import video_features
        return video_features(paths, **options)


# ── convenience constructors: one class per modality ───────────────────────
def TabularPipeline(target: str, **kw) -> EnginePipeline:
    """``TabularPipeline(target="churn").fit("customers.csv")``"""
    return EnginePipeline(TabularEngine(), target=target, **kw)


def TextPipeline(target: str = "label", *, text_column: str | None = None, method: str = "tfidf_svd",
                 n_components: int = 32, **kw) -> EnginePipeline:
    """``TextPipeline(target="sentiment", text_column="review").fit(df)`` or ``.fit("texts/")``
    (one sub-folder per label)."""
    return EnginePipeline(TextEngine(text_column, method=method, n_components=n_components), target=target, **kw)


def VisionPipeline(target: str = "label", **kw) -> EnginePipeline:
    """``VisionPipeline().fit("images/")`` with one sub-folder per class, or ``labels={path: label}``."""
    return EnginePipeline(ImageEngine(), target=target, **kw)


def AudioPipeline(target: str = "label", **kw) -> EnginePipeline:
    return EnginePipeline(AudioEngine(), target=target, **kw)


def VideoPipeline(target: str = "label", **kw) -> EnginePipeline:
    return EnginePipeline(VideoEngine(), target=target, **kw)
