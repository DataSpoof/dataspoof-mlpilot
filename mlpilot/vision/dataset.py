"""Image datasets: load from anywhere, analyze, recommend, curate and version.

>>> ds = mlpilot.vision.load("./images")                 # folder (labels from sub-folders), glob,
...                                                       # list, URLs, DataFrame, COCO / YOLO / VOC
>>> report = ds.analyze()                                # readiness report
>>> print(report.summary())
>>> mlpilot.vision.recommend(ds)                         # task + model suggestions
>>> plan = ds.curate(); plan.apply(approved=True, out="curated")
>>> ds.commit("data_repo", "pets")                       # versioned manifest
"""

from __future__ import annotations

from typing import Any

import dataclasses
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

from ._io import image_list, is_url, name_of


class ImageDataset:
    def __init__(self, items, labels=None, *, annotations=None, splits=None, root=None, metadata=None):
        self.items = list(items)
        self.labels = list(labels) if labels is not None else None
        self.annotations = annotations
        self.splits = list(splits) if splits is not None else None
        self.root = root
        self.metadata = metadata
        self._scan: pl.DataFrame | None = None
        self._vectors = None
        self._encoder = None

    def __len__(self) -> int:
        return len(self.items)

    def __repr__(self) -> str:
        lab = f", {len(set(map(str, self.labels)))} classes" if self.labels is not None else ""
        ann = f", {self.annotations!r}" if self.annotations is not None else ""
        return f"ImageDataset({len(self.items)} images{lab}{ann})"

    @property
    def names(self) -> list:
        return [name_of(it, i) for i, it in enumerate(self.items)]

    def frame(self) -> pl.DataFrame:
        out = {"image": self.names}
        if self.labels is not None:
            out["label"] = [None if v is None else (", ".join(map(str, v)) if isinstance(v, (list, tuple, set)) else str(v))
                            for v in self.labels]
        if self.splits is not None:
            out["split"] = [str(s) for s in self.splits]
        return pl.DataFrame(out)

    def subset(self, indices) -> "ImageDataset":
        idx = list(indices)
        return ImageDataset([self.items[i] for i in idx], [self.labels[i] for i in idx] if self.labels is not None else None,
                            splits=[self.splits[i] for i in idx] if self.splits is not None else None, root=self.root)

    def split(self, name: str) -> "ImageDataset":
        if self.splits is None:
            raise ValueError("this dataset has no splits")
        return self.subset([i for i, s in enumerate(self.splits) if str(s) == name])

    # -- cached building blocks -------------------------------------------------
    def scan(self) -> pl.DataFrame:
        if self._scan is None:
            from ..media.image import scan_images
            paths = [it for it in self.items if isinstance(it, str)]
            lab = {it: (str(l) if not isinstance(l, (list, tuple, set)) else ", ".join(map(str, l)))
                   for it, l in zip(self.items, self.labels)} if self.labels is not None else None
            self._scan = scan_images(paths, labels=lab) if paths else pl.DataFrame()
        return self._scan

    def embeddings(self, encoder=None) -> np.ndarray:
        from .encoders import ImageEncoder
        enc = ImageEncoder(encoder) if isinstance(encoder, str) else encoder
        if self._vectors is None or (enc is not None and enc is not self._encoder):
            self._encoder = enc or ImageEncoder("auto")
            readable = self.readable_indices()
            vec = self._encoder.encode([self.items[i] for i in readable])
            full = np.zeros((len(self.items), vec.shape[1]))
            full[readable] = vec
            self._vectors = full
        return self._vectors

    def readable_indices(self) -> list:
        sc = self.scan()
        if not sc.height:
            return list(range(len(self.items)))
        bad = set(sc.filter(pl.col("error").is_not_null())["path"].to_list())
        return [i for i, it in enumerate(self.items) if not (isinstance(it, str) and it in bad)]

    # -- analysis ---------------------------------------------------------------
    def analyze(self, *, encoder=None, semantic_analysis: bool = True, detect_duplicates: bool = True,
                detect_outliers: bool = True, analyze_labels: bool = True, conditions: bool = True,
                content: bool = True, sample: int = 500) -> "DatasetReport":
        """Inspect properties and content, find duplicates / clusters / outliers / label problems, and
        estimate complexity and readiness. ``sample`` caps the per-image content analysis."""
        return analyze_dataset(self, encoder=encoder, semantic_analysis=semantic_analysis,
                               detect_duplicates=detect_duplicates, detect_outliers=detect_outliers,
                               analyze_labels=analyze_labels, conditions=conditions, content=content, sample=sample)

    def curate(self, report: "DatasetReport | None" = None, **options):
        from .curation import plan_curation
        return plan_curation(self, report or self.analyze(), **options)

    def leakage(self, **options):
        from .leakage import detect_leakage
        if self.splits is None:
            raise ValueError("leakage needs splits: load(..., splits=...) or folders named train / val / test")
        groups: dict = {}
        for it, s in zip(self.items, self.splits):
            groups.setdefault(str(s), []).append(it)
        return detect_leakage(groups, **options)

    # -- versioning -------------------------------------------------------------
    def manifest(self) -> pl.DataFrame:
        """One row per image: path, content hash, size, label, split, annotation hash."""
        rows = []
        for i, it in enumerate(self.items):
            name = name_of(it, i)
            if isinstance(it, str) and Path(it).exists():
                data = Path(it).read_bytes()
                sha, size = hashlib.sha256(data).hexdigest(), len(data)
            else:
                sha, size = None, None
            ann = None
            if self.annotations is not None:
                a = self.annotations.get(name)
                ann = hashlib.sha1(json.dumps({"l": a.labels, "b": [b.box + [b.label] for b in a.boxes],
                                               "p": [p.points + [p.label] for p in a.polygons]}, default=str).encode()).hexdigest()[:16]
            lab = self.labels[i] if self.labels is not None else None
            rows.append({"path": name, "sha256": sha, "bytes": size,
                         "label": None if lab is None else (", ".join(map(str, lab)) if isinstance(lab, (list, tuple, set)) else str(lab)),
                         "split": str(self.splits[i]) if self.splits is not None else None, "annotation": ann})
        return pl.DataFrame(rows, schema={"path": pl.String, "sha256": pl.String, "bytes": pl.Int64, "label": pl.String,
                                          "split": pl.String, "annotation": pl.String})

    def commit(self, repo, name: str, *, message: str = "", tags=None):
        """Version the dataset (files, labels, splits, annotations) in a ``DataRepository``."""
        from ..versioning import DataRepository
        r = repo if isinstance(repo, DataRepository) else DataRepository(repo)
        return r.commit(self.manifest(), name, message=message, tags=tags)


def diff_versions(repo, name: str, a: int, b: int) -> dict:
    """What changed between two committed versions (image or audio datasets): added / removed files and,
    for every recorded column (label, split, annotation, transcript, speaker, content ...), the changed files."""
    from ..versioning import DataRepository
    r = repo if isinstance(repo, DataRepository) else DataRepository(repo)
    old, new = r.checkout(name, a), r.checkout(name, b)
    j = old.join(new, on="path", how="full", suffix="_new", coalesce=True)
    out = {"added": j.filter(pl.col("sha256").is_null())["path"].to_list(),
           "removed": j.filter(pl.col("sha256_new").is_null())["path"].to_list()}
    both = j.filter(pl.col("sha256").is_not_null() & pl.col("sha256_new").is_not_null())
    for col in [c for c in old.columns if c not in ("path", "bytes") and f"{c}_new" in j.columns]:
        changed = both.filter(pl.col(col).ne_missing(pl.col(f"{col}_new")))
        out[f"changed_{'content' if col == 'sha256' else col}"] = changed["path"].to_list()
    return out


def load(source, *, labels=None, label_from_folder: bool | None = None, annotations=None, splits=None,
         image_column: str = "image", label_column: str | None = "label", split_column: str | None = "split",
         root=None) -> ImageDataset:
    """Load an image dataset from a folder, glob, list of paths / URLs / PIL images, a DataFrame or CSV with
    an image column, or annotation files (``annotations=`` a COCO json path, a YOLO / VOC / LabelMe
    folder, or an ``AnnotationSet``).

    Folder layouts understood: ``root/<class>/*.jpg`` (labels from folders) and
    ``root/<train|val|test>/<class>/*.jpg`` (splits and labels)."""
    from .annotations import AnnotationSet
    if isinstance(source, (str, Path)) and str(source).lower().endswith((".csv", ".parquet")):
        source = pl.read_csv(source) if str(source).lower().endswith(".csv") else pl.read_parquet(source)
    if isinstance(source, pl.DataFrame):
        items = source[image_column].to_list()
        if root:
            items = [str(Path(root) / p) if not is_url(p) and not Path(p).is_absolute() else p for p in items]
        lab = source[label_column].to_list() if label_column and label_column in source.columns else labels
        spl = source[split_column].to_list() if split_column and split_column in source.columns else splits
        return ImageDataset(items, lab, splits=spl, root=root, metadata=source)
    items = image_list(source)
    root = root or (str(source) if isinstance(source, (str, Path)) and Path(str(source)).is_dir() else None)
    if splits is None and root:
        parts = [Path(p).relative_to(root).parts if isinstance(p, str) else () for p in items]
        if parts and all(len(pp) >= 2 and pp[0].lower() in ("train", "val", "valid", "validation", "test") for pp in parts):
            splits = [{"valid": "val", "validation": "val"}.get(pp[0].lower(), pp[0].lower()) for pp in parts]
            if label_from_folder is None:
                label_from_folder = all(len(pp) >= 3 for pp in parts)
            if label_from_folder and labels is None:
                labels = [pp[1] for pp in parts]
    if labels is None and (label_from_folder or (label_from_folder is None and root)):
        folders = [Path(p).parent.name if isinstance(p, str) else None for p in items]
        if label_from_folder or (len(set(folders)) > 1 and Path(str(root)).name not in set(folders)):
            labels = folders
    if isinstance(labels, dict):
        labels = [labels.get(name_of(it, i)) for i, it in enumerate(items)]
    ann = None
    if annotations is not None:
        if isinstance(annotations, AnnotationSet):
            ann = annotations
        else:
            p = Path(annotations)
            if p.is_file() and p.suffix == ".json":
                ann = AnnotationSet.from_coco(p)
            elif p.is_dir() and any(p.glob("*.xml")):
                ann = AnnotationSet.from_voc(p)
            elif p.is_dir() and any(p.glob("*.json")):
                ann = AnnotationSet.from_labelme(p)
            elif p.is_dir():
                ann = AnnotationSet.from_yolo(p, items)
        if ann is not None and labels is None and any(a.labels for a in ann.images):
            labels = [(ann.get(name_of(it, i)).labels or [None])[0] for i, it in enumerate(items)]
    return ImageDataset(items, labels, annotations=ann, splits=splits, root=root)


# ── the readiness report ─────────────────────────────────────────────────────

@dataclasses.dataclass
class DatasetReport:
    n_images: int
    readiness: float
    quality: Any
    stats: dict
    issues: list                      # (severity, kind, message)
    clusters: Any = None
    outliers: pl.DataFrame | None = None
    duplicates: pl.DataFrame | None = None
    label_issues: pl.DataFrame | None = None
    content: pl.DataFrame | None = None
    conditions: pl.DataFrame | None = None
    recommendation: dict | None = None

    def summary(self) -> str:
        s = self.stats
        lines = [f"Image dataset: {self.n_images} images, readiness {self.readiness:.0f}/100"]
        if s.get("classes"):
            lines.append(f"  classes: {s['classes']} (largest {s['largest_class']}, smallest {s['smallest_class']})")
        if s.get("median_size"):
            lines.append(f"  median size {s['median_size']}, formats {s.get('formats')}")
        if s.get("complexity") is not None:
            lines.append(f"  visual complexity {s['complexity']:.2f}, backgrounds {s.get('backgrounds')}")
        if self.clusters is not None:
            lines.append(f"  {self.clusters.summary()}")
        for sev, kind, msg in self.issues:
            lines.append(f"  [{sev}] {kind}: {msg}")
        if self.recommendation:
            r = self.recommendation
            lines.append(f"  recommended: {r['task']} with {r['model']} - {r['why']}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict:
        return {"n_images": self.n_images, "readiness": self.readiness, "stats": self.stats,
                "issues": [{"severity": a, "kind": b, "message": c} for a, b, c in self.issues],
                "recommendation": self.recommendation}

    def save_html(self, path) -> Path:
        """A shareable HTML version of the report."""
        import html as h
        rows = "".join(f"<tr><td>{h.escape(a)}</td><td>{h.escape(b)}</td><td>{h.escape(c)}</td></tr>" for a, b, c in self.issues)
        stats = "".join(f"<tr><td>{h.escape(str(k))}</td><td>{h.escape(str(v))}</td></tr>" for k, v in self.stats.items())
        page = (f"<!doctype html><meta charset='utf-8'><title>Image dataset report</title><style>body{{font-family:system-ui;"
                f"margin:24px}}td,th{{border-bottom:1px solid #eee;padding:4px 10px;text-align:left}}</style>"
                f"<h1>Image dataset: readiness {self.readiness:.0f}/100</h1><p>{self.n_images} images</p>"
                f"<h2>Issues</h2><table><tr><th>severity</th><th>kind</th><th>detail</th></tr>{rows}</table>"
                f"<h2>Statistics</h2><table>{stats}</table>"
                + (f"<h2>Recommendation</h2><p>{h.escape(json.dumps(self.recommendation))}</p>" if self.recommendation else ""))
        Path(path).write_text(page, encoding="utf-8")
        return Path(path)


_WEIGHT = {"high": 1.0, "medium": 0.5, "low": 0.2}


def analyze_dataset(ds: ImageDataset, *, encoder=None, semantic_analysis=True, detect_duplicates=True, detect_outliers=True,
                    analyze_labels=True, conditions=True, content=True, sample=500) -> DatasetReport:
    from ..media.image import image_quality_report
    issues: list = []
    stats: dict = {}
    scan = ds.scan()
    quality = image_quality_report(scan) if scan.height else None
    affected = 0.0
    if quality is not None:
        for i in quality.issues:
            issues.append((i.severity, i.check, i.message))
            affected += len(i.files) * _WEIGHT.get(i.severity, 0.2)
        ok = scan.filter(pl.col("error").is_null())
        if ok.height:
            stats["median_size"] = f"{int(ok['width'].median() or 0)}x{int(ok['height'].median() or 0)}"  # type: ignore[arg-type]
            stats["formats"] = dict(ok["format"].value_counts().iter_rows())
    readable = ds.readable_indices()
    n = len(ds.items)
    if ds.labels is not None:
        flat = [v for lab in ds.labels for v in (lab if isinstance(lab, (list, tuple, set)) else [lab]) if v is not None]
        counts = Counter(map(str, flat))
        stats["classes"] = len(counts)
        if counts:
            stats["largest_class"] = f"{counts.most_common(1)[0][0]} ({counts.most_common(1)[0][1]})"
            stats["smallest_class"] = f"{counts.most_common()[-1][0]} ({counts.most_common()[-1][1]})"
            stats["unlabelled"] = sum(1 for v in ds.labels if v is None)
            if min(counts.values()) < 10:
                issues.append(("medium", "few_examples", f"{sum(1 for v in counts.values() if v < 10)} class(es) with < 10 images"))
    vec = None
    if (semantic_analysis or detect_outliers or detect_duplicates or analyze_labels) and len(readable) >= 3:
        vec = ds.embeddings(encoder)[readable]
    clusters = outliers = dups = label_issues = None
    names = [ds.names[i] for i in readable]
    if semantic_analysis and vec is not None:
        from .intelligence import cluster_images
        clusters = cluster_images(vec)
        clusters.names = names
        stats["visual_clusters"] = clusters.k
    if detect_outliers and vec is not None and len(readable) >= 8:
        from .intelligence import find_outliers
        outliers = find_outliers(vec).with_columns(pl.col("image").map_elements(lambda i: names[int(i)], return_dtype=pl.String))
        flagged = outliers.filter(pl.col("outlier")).height
        if flagged:
            issues.append(("low", "visual_outliers", f"{flagged} image(s) look unlike the rest"))
            affected += flagged * 0.2
    if detect_duplicates and vec is not None:
        sims = vec @ vec.T
        iu = np.triu_indices(len(vec), 1)
        mask = sims[iu] >= 0.985
        dups = pl.DataFrame({"a": [names[i] for i in iu[0][mask]], "b": [names[j] for j in iu[1][mask]],
                             "similarity": np.round(sims[iu][mask], 4)})
        if dups.height and not any(k in ("exact_duplicates", "near_duplicates") for _, k, _ in issues):
            issues.append(("medium", "semantic_duplicates", f"{dups.height} pair(s) of visually near-identical images"))
    if analyze_labels and ds.labels is not None and vec is not None:
        label_issues = _label_issues(vec, [ds.labels[i] for i in readable], names, dups)
        if label_issues.height:
            issues.append(("medium", "label_issues", f"{label_issues.height} image(s) whose label looks wrong "
                                                     "(disagrees with visually similar images, or a duplicate carries another label)"))
            affected += label_issues.height * 0.5
    content_df = cond_df = None
    pick = readable[:sample]
    if content and pick:
        from .intelligence import analyze_content, repeated_overlay
        content_df = analyze_content([ds.items[i] for i in pick])
        good = content_df.filter(pl.col("error").is_null())
        if good.height:
            stats["complexity"] = round(float(good["complexity"].mean() or 0), 3)  # type: ignore[arg-type]
            stats["backgrounds"] = dict(good["background"].value_counts().iter_rows())
            stats["median_object_estimate"] = float(good["object_estimate"].median() or 0)  # type: ignore[arg-type]
            wm = good.filter(pl.col("watermark_score") >= 0.5).height
            if wm:
                issues.append(("low", "watermarks", f"{wm} image(s) seem to carry a watermark or caption"))
            rot = good.filter(pl.col("suggested_rotation") != 0).height
            if rot:
                issues.append(("low", "orientation", f"{rot} image(s) may be stored rotated"))
            syn = good.filter(pl.col("synthetic_score") >= 0.5).height
            if syn:
                issues.append(("low", "synthetic", f"{syn} image(s) carry signs of being AI-generated"))
            comp = good.filter(pl.col("composition_issues").is_not_null()).height
            if comp > 0.3 * good.height:
                issues.append(("low", "composition", f"{comp} image(s) have framing issues (cut-off or off-centre subjects)"))
        overlay = repeated_overlay([ds.items[i] for i in pick])
        if overlay["found"]:
            issues.append(("medium", "repeated_overlay", f"the same overlay (logo / watermark) appears across images at {overlay['bbox']}"))
    if conditions and pick:
        from ..media.conditions import condition_report
        try:
            per, cov = condition_report([ds.items[i] for i in pick if isinstance(ds.items[i], str)] or [ds.items[i] for i in pick])
            cond_df = per
            stats["conditions"] = cov if isinstance(cov, dict) else None
        except Exception:      # noqa: BLE001 - conditions are optional extras
            cond_df = None
    if ds.splits is not None:
        try:
            lk = ds.leakage()
            if lk.leaked:
                issues.append(("high", "split_leakage", lk.summary().split("\n")[0]))
                affected += lk.findings.height
        except Exception:      # noqa: BLE001
            pass
    penalty = affected / max(1, n)
    readiness = round(max(0.0, 100.0 * (1 - min(1.0, penalty))) - (10 if n < 100 else 0), 1)
    report = DatasetReport(n, max(0.0, readiness), quality, stats, issues, clusters, outliers, dups, label_issues,
                           content_df, cond_df)
    from .autocv import recommend
    report.recommendation = recommend(ds, report=report)
    return report


def _label_issues(vec, labels, names, dups) -> pl.DataFrame:
    """Images whose label disagrees with most of their nearest visual neighbours, and duplicates with different labels."""
    labs = [", ".join(map(str, v)) if isinstance(v, (list, tuple, set)) else (None if v is None else str(v)) for v in labels]
    rows = []
    sims = vec @ vec.T
    np.fill_diagonal(sims, -np.inf)
    k = min(7, len(vec) - 1)
    for i in range(len(vec)):
        if labs[i] is None:
            continue
        nn = np.argsort(-sims[i])[:k]
        votes = Counter(labs[j] for j in nn if labs[j] is not None)
        if not votes:
            continue
        top, cnt = votes.most_common(1)[0]
        if top != labs[i] and cnt >= max(3, int(0.7 * k)) and votes.get(labs[i], 0) <= 1:
            rows.append({"image": names[i], "label": labs[i], "suggested": top, "reason": f"{cnt}/{k} nearest neighbours are '{top}'"})
    by_name = dict(zip(names, labs))
    if dups is not None:
        for r in dups.iter_rows(named=True):
            if by_name.get(r["a"]) != by_name.get(r["b"]):
                rows.append({"image": r["b"], "label": by_name.get(r["b"]), "suggested": by_name.get(r["a"]),
                             "reason": f"near-identical to {Path(r['a']).name} labelled '{by_name.get(r['a'])}'"})
    return pl.DataFrame(rows, schema={"image": pl.String, "label": pl.String, "suggested": pl.String, "reason": pl.String})


def copy_dataset(ds: ImageDataset, out, indices=None) -> Path:
    """Copy (never move) the selected images into ``out/<label>/`` folders."""
    out = Path(out)
    for i in (indices if indices is not None else range(len(ds.items))):
        it = ds.items[i]
        if not isinstance(it, str) or not Path(it).exists():
            continue
        lab = ds.labels[i] if ds.labels is not None else None
        dest = out / (str(lab) if lab is not None and not isinstance(lab, (list, tuple, set)) else "")
        dest.mkdir(parents=True, exist_ok=True)
        shutil.copy2(it, dest / Path(it).name)
    return out
