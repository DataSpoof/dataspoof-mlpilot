"""Audio datasets: load, analyze (the Audio Dataset Intelligence Report), detect leakage, version.

>>> ds = mlpilot.audio.load("./calls")                    # folder (labels from sub-folders, train/val/test
...                                                        # splits), glob, list, DataFrame / CSV manifest
>>> report = ds.analyze()                                 # recordings, hours, duplicates, low quality, noise,
>>> print(report.summary())                               # environments, speakers, languages, clusters,
...                                                        # outliers, label problems, leakage, balance, readiness
>>> mlpilot.audio.recommend(ds)                           # what to do next
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ._io import Clip, audio_list, is_url, load, name_of


class AudioDataset:
    def __init__(self, items, labels=None, *, transcripts=None, speakers=None, splits=None, root=None, metadata=None):
        self.items = list(items)
        self.labels = list(labels) if labels is not None else None
        self.transcripts = list(transcripts) if transcripts is not None else None
        self.speakers = list(speakers) if speakers is not None else None
        self.splits = list(splits) if splits is not None else None
        self.root, self.metadata = root, metadata
        self._clips: dict = {}
        self._vectors: Any = None
        self._encoder: Any = None
        self._measures: Any = None

    def __len__(self) -> int:
        return len(self.items)

    def __repr__(self) -> str:
        lab = f", {len({str(v) for v in self.labels if v is not None})} classes" if self.labels is not None else ""
        tr = ", transcripts" if self.transcripts is not None else ""
        return f"AudioDataset({len(self.items)} clips{lab}{tr})"

    @property
    def names(self) -> list:
        return [name_of(it, i) for i, it in enumerate(self.items)]

    def clip(self, i: int, sr: int = 16000) -> Clip:
        key = (i, sr)
        if key not in self._clips:
            self._clips[key] = load(self.items[i], sr=sr)
        return self._clips[key]

    def frame(self) -> pl.DataFrame:
        out: dict = {"audio": self.names}
        for k in ("labels", "transcripts", "speakers", "splits"):
            v = getattr(self, k)
            if v is not None:
                out[k.rstrip("s") if k != "speakers" else "speaker"] = [None if x is None else str(x) for x in v]
        return pl.DataFrame(out)

    def subset(self, idx) -> "AudioDataset":
        idx = list(idx)
        pick = lambda v: [v[i] for i in idx] if v is not None else None  # noqa: E731
        return AudioDataset([self.items[i] for i in idx], pick(self.labels), transcripts=pick(self.transcripts),
                            speakers=pick(self.speakers), splits=pick(self.splits), root=self.root)

    def split(self, name: str) -> "AudioDataset":
        if self.splits is None:
            raise ValueError("this dataset has no splits")
        return self.subset([i for i, s in enumerate(self.splits) if str(s) == name])

    def scan(self) -> pl.DataFrame:
        from ..media.audio import scan_audio
        paths = [it for it in self.items if isinstance(it, str)]
        return scan_audio(paths) if paths else pl.DataFrame()

    def readable_indices(self) -> list:
        ok = []
        for i in range(len(self.items)):
            try:
                if self.clip(i).duration > 0:
                    ok.append(i)
            except Exception:      # noqa: BLE001 - unreadable file
                continue
        return ok

    def embeddings(self, encoder=None) -> np.ndarray:
        from .encoders import AudioEncoder
        enc = AudioEncoder(encoder) if isinstance(encoder, str) else encoder
        if self._vectors is None or (enc is not None and enc is not self._encoder):
            self._encoder = enc or AudioEncoder("handcrafted")
            ok = self.readable_indices()
            vec = self._encoder.encode([self.clip(i) for i in ok])
            full = np.zeros((len(self.items), vec.shape[1]))
            full[ok] = vec
            self._vectors = full
        return self._vectors

    def measures(self) -> pl.DataFrame:
        """Per-clip signal statistics (cached): duration, loudness, noise floor, SNR, speech ratio, bandwidth, hum ..."""
        if self._measures is None:
            from .drift import clip_measures
            rows = []
            for i in self.readable_indices():
                m = clip_measures(self.clip(i))
                rows.append({"audio": self.names[i], **m})
            self._measures = pl.DataFrame(rows)
        return self._measures

    def analyze(self, **options) -> "AudioDatasetReport":
        return analyze_dataset(self, **options)

    def leakage(self, **options):
        from .leakage import detect_leakage
        if self.splits is None:
            raise ValueError("leakage needs splits: folders named train / val / test or a split column")
        groups: dict = {}
        speakers: dict = {}
        for i, s in enumerate(self.splits):
            groups.setdefault(str(s), []).append(self.items[i])
            if self.speakers is not None:
                speakers.setdefault(str(s), []).append(self.speakers[i])
        return detect_leakage(groups, speakers=speakers or None, **options)

    def manifest(self) -> pl.DataFrame:
        rows = []
        for i, it in enumerate(self.items):
            sha = size = None
            if isinstance(it, str) and Path(it).exists():
                data = Path(it).read_bytes()
                sha, size = hashlib.sha256(data).hexdigest(), len(data)
            rows.append({"path": name_of(it, i), "sha256": sha, "bytes": size,
                         "label": None if self.labels is None or self.labels[i] is None else str(self.labels[i]),
                         "transcript": None if self.transcripts is None else self.transcripts[i],
                         "speaker": None if self.speakers is None else str(self.speakers[i]),
                         "split": None if self.splits is None else str(self.splits[i])})
        return pl.DataFrame(rows, schema={"path": pl.String, "sha256": pl.String, "bytes": pl.Int64, "label": pl.String,
                                          "transcript": pl.String, "speaker": pl.String, "split": pl.String})

    def commit(self, repo, name: str, *, message: str = "", tags=None, pipeline=None):
        """Version files, labels, transcripts, speakers and splits (and a preprocessing config) in a ``DataRepository``."""
        from ..versioning import DataRepository
        r = repo if isinstance(repo, DataRepository) else DataRepository(repo)
        m = self.manifest()
        if pipeline is not None:
            cfg = pipeline.to_dict() if hasattr(pipeline, "to_dict") else pipeline
            m = m.with_columns(pl.lit(json.dumps(cfg, sort_keys=True)).alias("pipeline"))
        return r.commit(m, name, message=message, tags=tags)


def load_dataset(source, *, labels=None, label_from_folder: bool | None = None, audio_column: str = "audio",
                 label_column: str | None = "label", transcript_column: str | None = "transcript",
                 speaker_column: str | None = "speaker", split_column: str | None = "split", root=None) -> AudioDataset:
    """Load an audio dataset from a folder (``root/<class>/*.wav`` or ``root/<train|val|test>/<class>/*.wav``),
    a glob, a list of paths / URLs / clips, or a DataFrame / CSV / Parquet manifest with audio, label,
    transcript, speaker and split columns. Folders with ``.txt`` / ``.lab`` files next to each clip
    get those as transcripts."""
    if isinstance(source, (str, Path)) and str(source).lower().endswith((".csv", ".parquet", ".tsv")):
        s = str(source).lower()
        source = pl.read_parquet(source) if s.endswith(".parquet") else pl.read_csv(source, separator="\t" if s.endswith(".tsv") else ",")
    if isinstance(source, pl.DataFrame):
        col = audio_column if audio_column in source.columns else next(c for c in ("audio", "path", "file", "filename") if c in source.columns)
        items = source[col].to_list()
        if root:
            items = [str(Path(root) / p) if not is_url(p) and not Path(p).is_absolute() else p for p in items]
        get = lambda c: source[c].to_list() if c and c in source.columns else None  # noqa: E731
        return AudioDataset(items, get(label_column) if labels is None else labels, transcripts=get(transcript_column),
                            speakers=get(speaker_column), splits=get(split_column), root=root, metadata=source)
    items = audio_list(source)
    root = root or (str(source) if isinstance(source, (str, Path)) and Path(str(source)).is_dir() else None)
    splits = None
    if root:
        parts = [Path(p).relative_to(root).parts if isinstance(p, str) else () for p in items]
        if parts and all(len(pp) >= 2 and pp[0].lower() in ("train", "val", "valid", "validation", "test", "dev") for pp in parts):
            splits = [{"valid": "val", "validation": "val", "dev": "val"}.get(pp[0].lower(), pp[0].lower()) for pp in parts]
            if labels is None and (label_from_folder or label_from_folder is None) and all(len(pp) >= 3 for pp in parts):
                labels = [pp[1] for pp in parts]
    if labels is None and (label_from_folder or (label_from_folder is None and root)):
        folders = [Path(p).parent.name if isinstance(p, str) else None for p in items]
        if label_from_folder or (len(set(folders)) > 1 and Path(str(root)).name not in set(folders)):
            labels = folders
    if isinstance(labels, dict):
        labels = [labels.get(name_of(it, i)) for i, it in enumerate(items)]
    transcripts = None
    side = [next((Path(p).with_suffix(e) for e in (".txt", ".lab") if Path(p).with_suffix(e).exists()), None)
            if isinstance(p, str) else None for p in items]
    if any(side):
        transcripts = [s.read_text(encoding="utf-8").strip() if s else None for s in side]
    return AudioDataset(items, labels, transcripts=transcripts, splits=splits, root=root)


# ── the Audio Dataset Intelligence Report ────────────────────────────────────

@dataclasses.dataclass
class AudioDatasetReport:
    n_clips: int
    hours: float
    readiness: float
    stats: dict
    issues: list                          # (severity, kind, message)
    actions: list
    measures: pl.DataFrame
    clusters: Any = None
    outliers: pl.DataFrame | None = None
    duplicates: pl.DataFrame | None = None
    label_issues: pl.DataFrame | None = None
    recommendation: dict | None = None

    def summary(self) -> str:
        s = self.stats
        lines = [f"Audio Dataset Intelligence Report: {self.n_clips} recordings, {self.hours:.2f} hours, "
                 f"readiness {self.readiness:.0f}/100",
                 f"  duplicates {s.get('duplicate_share', 0):.1%}, low quality {s.get('low_quality_share', 0):.1%}, "
                 f"median {s.get('median_duration', 0):.1f}s (p5 {s.get('p5_duration', 0):.1f}s, p95 {s.get('p95_duration', 0):.1f}s)"]
        if s.get("classes"):
            lines.append(f"  classes {s['classes']} (largest {s['largest_class']}, smallest {s['smallest_class']})")
        lines.append(f"  speech in {s.get('speech_clip_share', 0):.0%} of clips; noise: {s.get('noise_profile')}; "
                     f"environments: {s.get('environments')}")
        if s.get("estimated_speakers"):
            lines.append(f"  estimated distinct speakers {s['estimated_speakers']}")
        if s.get("languages"):
            lines.append(f"  languages {s['languages']}")
        if self.clusters is not None:
            lines.append(f"  {self.clusters}")
        for sev, kind, msg in self.issues:
            lines.append(f"  [{sev}] {kind}: {msg}")
        if self.actions:
            lines.append("  recommended actions:")
            lines += [f"    - {a}" for a in self.actions]
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict:
        return {"n_clips": self.n_clips, "hours": self.hours, "readiness": self.readiness, "stats": self.stats,
                "issues": [{"severity": a, "kind": b, "message": c} for a, b, c in self.issues], "actions": self.actions,
                "recommendation": self.recommendation}

    def save_html(self, path) -> Path:
        import html as h
        s = self.stats
        cards = [("Total recordings", f"{self.n_clips:,}"), ("Total audio hours", f"{self.hours:,.2f}"),
                 ("Potential duplicates", f"{s.get('duplicate_share', 0):.1%}"), ("Low-quality recordings", f"{s.get('low_quality_share', 0):.1%}"),
                 ("Readiness", f"{self.readiness:.0f}/100")]
        card_html = "".join(f"<div class='k'><div class='v'>{h.escape(v)}</div><div class='l'>{h.escape(l_)}</div></div>" for l_, v in cards)
        issues = "".join(f"<tr><td>{h.escape(a)}</td><td>{h.escape(b)}</td><td>{h.escape(c)}</td></tr>" for a, b, c in self.issues)
        acts = "".join(f"<li>{h.escape(a)}</li>" for a in self.actions)
        page = (f"<!doctype html><meta charset='utf-8'><title>Audio Dataset Intelligence Report</title><style>body{{font-family:"
                f"system-ui;margin:24px;color:#222}}.ks{{display:flex;gap:12px;flex-wrap:wrap}}.k{{border:1px solid #ddd;border-radius:8px;"
                f"padding:12px 16px;min-width:150px}}.v{{font-size:26px;font-weight:600}}.l{{color:#666;font-size:13px}}td,th{{border-bottom:"
                f"1px solid #eee;padding:4px 10px;text-align:left}}</style><h1>Audio Dataset Intelligence Report</h1>"
                f"<div class='ks'>{card_html}</div><h2>Recommended actions</h2><ul>{acts}</ul><h2>Issues</h2><table>"
                f"<tr><th>severity</th><th>kind</th><th>detail</th></tr>{issues}</table><h2>Statistics</h2><pre>"
                f"{h.escape(json.dumps(s, indent=1, default=str))}</pre>")
        Path(path).write_text(page, encoding="utf-8")
        return Path(path)


_W = {"high": 1.0, "medium": 0.5, "low": 0.2}


def _environment(m: dict) -> str:
    if m.get("bandwidth_hz", 8000) < 3800:
        return "telephone / narrowband"
    if (m.get("snr_db") or 40) < 10:
        return "noisy"
    if m.get("hum"):
        return "indoor (mains hum)"
    if (m.get("noise_floor_db") or -90) < -60:
        return "quiet / studio"
    return "ordinary room / outdoor"


def _noise_kind(c: Clip) -> str:
    """Background noise class of the quietest frames: hum, hiss (white-ish), rumble (low), babble, none."""
    from ._io import frames
    hop = int(0.05 * c.sr)
    fr = frames(c.x, hop, hop)
    if not len(fr):
        return "none"
    e = np.sqrt((fr ** 2).mean(axis=1))
    quiet = fr[e <= np.quantile(e, 0.2)]
    if not len(quiet) or np.sqrt((quiet ** 2).mean()) < 10 ** (-65 / 20):
        return "none"
    spec = np.abs(np.fft.rfft(quiet * np.hanning(hop), axis=1)).mean(axis=0)
    freqs = np.fft.rfftfreq(hop, 1 / c.sr)
    from .dsp import detect_hum
    if detect_hum(Clip(quiet.reshape(-1), c.sr)):
        return "hum"
    low = spec[freqs < 300].sum() / spec.sum()
    flat = np.exp(np.log(spec + 1e-12).mean()) / (spec.mean() + 1e-12)
    speechy = spec[(freqs > 300) & (freqs < 3500)].sum() / spec.sum()
    if low > 0.6:
        return "rumble"
    if flat > 0.5:
        return "hiss"
    if speechy > 0.6:
        return "babble"
    return "broadband"


def analyze_dataset(ds: AudioDataset, *, encoder=None, quality: bool = True, embeddings: bool = True, clustering: bool = True,
                    duplicates: bool = True, detect_outliers: bool = True, analyze_labels: bool = True, speakers: bool = True,
                    language_fn=None, sample: int = 1000, seed: int = 0) -> AudioDatasetReport:
    """The Audio Dataset Intelligence Report (``language_fn``: e.g. ``lambda c: identify_language(c)["language"]``)."""
    issues: list = []
    stats: dict = {}
    affected = 0.0
    n = len(ds.items)
    readable = ds.readable_indices()
    unreadable = n - len(readable)
    if unreadable:
        issues.append(("high", "unreadable", f"{unreadable} file(s) can't be decoded"))
        affected += unreadable
    rng = np.random.default_rng(seed)
    pick = readable if len(readable) <= sample else sorted(rng.choice(readable, sample, replace=False).tolist())
    meas = ds.measures()
    durations = meas["duration"].to_numpy() if meas.height else np.zeros(1)
    hours = float(durations.sum() / 3600 * (len(readable) / max(1, meas.height)))
    stats.update({"recordings": n, "median_duration": float(np.median(durations)), "p5_duration": float(np.percentile(durations, 5)),
                  "p95_duration": float(np.percentile(durations, 95)), "total_hours": round(hours, 4)})
    if quality and meas.height:
        bad = meas.filter((pl.col("clipped_ratio") > 0.001) | (pl.col("silence_ratio") > 0.8) | (pl.col("duration") < 0.5)
                          | (pl.col("snr_db").fill_null(99) < 5))
        stats["low_quality_share"] = round(bad.height / max(1, meas.height), 4)
        for name, cond, sev, text in (
                ("clipping", pl.col("clipped_ratio") > 0.001, "medium", "have clipped (distorted) samples"),
                ("mostly_silent", pl.col("silence_ratio") > 0.8, "medium", "are more than 80% silence"),
                ("too_short", pl.col("duration") < 0.5, "medium", "are shorter than 0.5 s"),
                ("very_noisy", pl.col("snr_db").fill_null(99) < 5, "medium", "have an SNR below 5 dB"),
                ("narrowband", pl.col("bandwidth_hz") < 3800, "low", "are telephone-band (< 3.8 kHz)"),
                ("hum", pl.col("hum"), "low", "carry 50 / 60 Hz mains hum")):
            k = meas.filter(cond).height
            if k:
                issues.append((sev, name, f"{k} clip(s) {text}"))
                affected += k * _W[sev]
        if np.percentile(durations, 95) > 20 * max(np.percentile(durations, 5), 1e-3):
            issues.append(("low", "duration_spread", f"durations range from {np.percentile(durations, 5):.1f}s to "
                                                     f"{np.percentile(durations, 95):.1f}s: crop / segment to a common length"))
        rows = meas.to_dicts()
        stats["environments"] = dict(Counter(_environment(m) for m in rows).most_common())
        stats["speech_clip_share"] = round(float(np.mean([m["speech_ratio"] > 0.3 for m in rows])), 4)
        stats["noise_profile"] = dict(Counter(_noise_kind(ds.clip(i)) for i in pick[:300]).most_common())
        rates = ds.scan()["sample_rate"].value_counts().to_dicts() if any(isinstance(i, str) for i in ds.items) else []
        stats["sample_rates"] = {r["sample_rate"]: r["count"] for r in rates if r["sample_rate"] is not None}
        if len(stats["sample_rates"]) > 1:
            issues.append(("low", "mixed_sample_rates", f"sample rates {stats['sample_rates']} (resample to one rate)"))
    shas: dict = {}
    for i in readable:
        it = ds.items[i]
        key = hashlib.sha256(Path(it).read_bytes()).hexdigest() if isinstance(it, str) and Path(it).exists() else \
            hashlib.sha256(ds.clip(i).x.tobytes()).hexdigest()
        shas.setdefault(key, []).append(i)
    exact = [i for g in shas.values() if len(g) > 1 for i in g[1:]]
    if exact:
        issues.append(("medium", "exact_duplicates", f"{len(exact)} clip(s) are identical copies"))
        affected += len(exact) * 0.5
    vec = ds.embeddings(encoder)[readable] if (embeddings or clustering or detect_outliers or duplicates) and len(readable) >= 3 else None
    names = [ds.names[i] for i in readable]
    dups = None
    if duplicates and vec is not None:
        from .music import FingerprintIndex
        sims = vec @ vec.T
        iu = np.triu_indices(len(vec), 1)
        cand = [(i, j) for i, j in zip(*iu) if sims[i, j] >= 0.995]
        # confirm perceptual duplicates with audio fingerprints (re-encoded / trimmed copies)
        confirmed = []
        for i, j in cand[:500]:
            idx = FingerprintIndex().add(ds.clip(readable[i]))
            m = idx.match(ds.clip(readable[j]))
            if m and m[0]["score"] >= 5:
                confirmed.append({"a": names[i], "b": names[j], "similarity": round(float(sims[i, j]), 4), "fingerprint_votes": m[0]["score"]})
        dups = pl.DataFrame(confirmed, schema={"a": pl.String, "b": pl.String, "similarity": pl.Float64, "fingerprint_votes": pl.Int64})
        near = {r["b"] for r in confirmed} - {ds.names[i] for i in exact}
        stats["duplicate_share"] = round((len(exact) + len(near)) / max(1, n), 4)
        if near:
            issues.append(("low", "perceptual_duplicates", f"{len(near)} clip(s) are re-encoded / trimmed copies of another"))
    else:
        stats["duplicate_share"] = round(len(exact) / max(1, n), 4)
    clusters = outliers = label_issues = None
    if clustering and vec is not None:
        from ..vision.intelligence import cluster_images
        cr = cluster_images(vec, max_k=10)
        cr.names = names
        clusters = cr.summary().replace("visual", "acoustic")
        stats["acoustic_clusters"] = cr.k
    if detect_outliers and vec is not None and len(vec) >= 8:
        from ..vision.intelligence import find_outliers
        outliers = find_outliers(vec).with_columns(pl.col("image").map_elements(lambda i: names[int(i)], return_dtype=pl.String)
                                                   .alias("audio")).drop("image")
        k = outliers.filter(pl.col("outlier")).height
        if k:
            issues.append(("low", "outliers", f"{k} clip(s) sound unlike the rest"))
            affected += 0.2 * k
    if ds.labels is not None:
        flat = [str(v) for v in ds.labels if v is not None]
        counts = Counter(flat)
        stats["classes"] = len(counts)
        if counts:
            stats["largest_class"] = f"{counts.most_common(1)[0][0]} ({counts.most_common(1)[0][1]})"
            stats["smallest_class"] = f"{counts.most_common()[-1][0]} ({counts.most_common()[-1][1]})"
            if len(counts) > 1 and counts.most_common(1)[0][1] >= 5 * counts.most_common()[-1][1]:
                issues.append(("medium", "class_imbalance", f"largest class {counts.most_common(1)[0][1]}, smallest {counts.most_common()[-1][1]}"))
        if analyze_labels and vec is not None:
            from ..vision.dataset import _label_issues
            label_issues = _label_issues(vec, [ds.labels[i] for i in readable], names, None).rename({"image": "audio"})
            if label_issues.height:
                issues.append(("medium", "label_issues", f"{label_issues.height} clip(s) whose label disagrees with acoustically similar clips"))
                affected += 0.5 * label_issues.height
    if speakers and ds.speakers is None and len(pick) >= 4 and stats.get("speech_clip_share", 0) > 0.3:
        from .speech import _standardize, speaker_embedding
        ratio = dict(zip(meas["audio"].to_list(), meas["speech_ratio"].to_list())) if meas.height else {}
        speech = [i for i in pick[:300] if (ratio.get(ds.names[i]) or 0) > 0.3]
        if len(speech) >= 4:
            from sklearn.cluster import AgglomerativeClustering
            z = _standardize(np.stack([speaker_embedding(ds.clip(i)) for i in speech]))
            lab = AgglomerativeClustering(n_clusters=None, distance_threshold=0.9, metric="cosine", linkage="average").fit_predict(z)
            stats["estimated_speakers"] = int(len(set(lab)))
            stats["clips_per_speaker_max_share"] = round(float(np.bincount(lab).max() / len(lab)), 4)
    elif ds.speakers is not None:
        sc = Counter(str(s) for s in ds.speakers if s is not None)
        stats["speakers"] = len(sc)
        if sc and sc.most_common(1)[0][1] > 0.3 * sum(sc.values()) and len(sc) > 3:
            issues.append(("low", "speaker_imbalance", f"speaker {sc.most_common(1)[0][0]} has {sc.most_common(1)[0][1]} clips"))
    if language_fn is not None:
        stats["languages"] = dict(Counter(language_fn(ds.clip(i)) for i in pick[:300]).most_common())
    if ds.splits is not None:
        try:
            lk = ds.leakage()
            if lk.leaked:
                issues.append(("high", "split_leakage", lk.summary().split("\n")[0]))
                affected += lk.findings.height
        except Exception:      # noqa: BLE001
            pass
    readiness = round(max(0.0, 100 * (1 - min(1.0, affected / max(1, n))) - (10 if n < 100 else 0)), 1)
    report = AudioDatasetReport(n, hours, readiness, stats, issues, [], meas, clusters, outliers, dups, label_issues)
    from .autoaudio import recommend
    report.recommendation = recommend(ds, report=report)
    report.actions = report.recommendation["actions"]
    return report
