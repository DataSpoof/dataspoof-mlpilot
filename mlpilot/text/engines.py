"""The three text engines: data engineering, NLP intelligence, model engineering.

``TextDataEngine``      raw text -> clean, de-duplicated, language-tagged, quality-checked text
``NLPIntelligence``     clean text -> keywords, topics, entities, summaries, sentiment, search
``TextModelEngine``     labelled text -> trained, compared, evaluated and monitored models

Each engine has one main method returning a result with ``summary()``; everything they use is
also available as plain functions in ``mlpilot.text``.
"""

from __future__ import annotations

import dataclasses
import time
from collections import Counter
from typing import Any

import polars as pl

# ── 1. data engineering ──────────────────────────────────────────────────────


@dataclasses.dataclass
class TextDataResult:
    data: pl.DataFrame
    column: str
    before: Any
    after: Any
    actions: list

    def summary(self) -> str:
        lines = [f"Text data engine on '{self.column}': quality {self.before.score:.0f} -> {self.after.score:.0f}/100, "
                 f"{self.before.n_texts} -> {self.after.n_texts} texts"]
        lines += [f"  - {a}" for a in self.actions]
        langs = ", ".join(f"{r['name']} {r['share']:.0%}" for r in self.after.languages.head(5).iter_rows(named=True))
        lines.append(f"  languages: {langs}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


class TextDataEngine:
    """Normalize, filter and de-duplicate a text column, and measure quality before and after."""

    def __init__(self, *, normalize: str | dict | None = "ml", dedupe: float | None = 0.9, remove_empty: bool = True,
                 boilerplate: bool = True, languages=None, drop_gibberish: float | None = 0.8, mask_pii: bool = False,
                 add_language: bool = True):
        self.normalize, self.dedupe, self.remove_empty = normalize, dedupe, remove_empty
        self.boilerplate, self.languages, self.drop_gibberish = boilerplate, languages, drop_gibberish
        self.mask_pii, self.add_language = mask_pii, add_language

    def run(self, data, column: str | None = None, *, label: str | None = None) -> TextDataResult:
        from .language import detect_language, detect_script
        from .normalize import PRESETS, normalize_text
        from .quality import analyze_text_quality, gibberish_score, near_duplicate_groups, remove_boilerplate
        df = data if isinstance(data, pl.DataFrame) else pl.DataFrame({column or "text": [None if t is None else str(t)
                                                                                          for t in data]})
        if column is None:
            from ..engines.builtin import TextEngine
            column = TextEngine._guess_column(df) or ("text" if "text" in df.columns else df.columns[0])
        before = analyze_text_quality(df, column, label=label, check_labels=False)
        actions = []
        texts = df[column].cast(pl.String).to_list()
        if self.boilerplate:
            from .quality import boilerplate_lines
            lines = boilerplate_lines(texts)
            if lines:
                texts = remove_boilerplate(texts, lines)
                actions.append(f"removed {len(lines)} boilerplate lines repeated across documents")
        if self.normalize:
            opts: dict = dict(PRESETS[self.normalize]) if isinstance(self.normalize, str) else dict(self.normalize)
            if self.mask_pii:
                opts = {**opts, "emails": "token", "urls": "token"}
            texts = [normalize_text(t, **opts) if t is not None else None for t in texts]
            actions.append(f"normalized text ({self.normalize if isinstance(self.normalize, str) else 'custom'})")
        if self.mask_pii:
            texts = [_mask_pii(t) for t in texts]
            actions.append("masked phone numbers, card numbers and other personal data")
        df = df.with_columns(pl.Series(column, texts, dtype=pl.String))
        if self.remove_empty:
            n = df.height
            df = df.filter(pl.col(column).is_not_null() & (pl.col(column).str.strip_chars().str.len_chars() > 0))
            if df.height < n:
                actions.append(f"dropped {n - df.height} empty texts")
        if self.drop_gibberish:
            n = df.height
            df = df.filter(pl.Series([gibberish_score(t) < self.drop_gibberish for t in df[column].to_list()]))
            if df.height < n:
                actions.append(f"dropped {n - df.height} gibberish texts")
        if self.add_language or self.languages:
            df = df.with_columns(pl.Series(f"{column}_language", [detect_language(t) for t in df[column].to_list()]),
                                 pl.Series(f"{column}_script", [detect_script(t) or "none" for t in df[column].to_list()]))
            actions.append(f"added {column}_language and {column}_script")
        if self.languages:
            keep = [self.languages] if isinstance(self.languages, str) else list(self.languages)
            n = df.height
            df = df.filter(pl.col(f"{column}_language").is_in(keep))
            actions.append(f"kept languages {keep}: dropped {n - df.height} texts")
        if self.dedupe:
            groups = near_duplicate_groups(df[column].to_list(), threshold=self.dedupe)
            drop = {i for g in groups for i in g[1:]}
            if drop:
                df = df.with_row_index("_r").filter(~pl.col("_r").is_in(sorted(drop))).drop("_r")
                actions.append(f"dropped {len(drop)} near-duplicate texts (MinHash, threshold {self.dedupe})")
        after = analyze_text_quality(df, column, label=label, check_labels=False)
        return TextDataResult(df, column, before, after, actions)


def _mask_pii(text):
    if text is None:
        return None
    from .quality import _PII
    for kind, pattern in _PII.items():
        text = pattern.sub(f"<{kind}>", text)
    return text


# ── 2. NLP intelligence ──────────────────────────────────────────────────────

@dataclasses.dataclass
class NLPReport:
    n_texts: int
    languages: pl.DataFrame
    keywords: list
    topics: Any
    entities: pl.DataFrame
    summary_text: str
    vocabulary: pl.DataFrame
    sentiment: dict | None = None

    def summary(self) -> str:
        lines = [f"NLP intelligence over {self.n_texts} texts"]
        lines.append("  languages: " + ", ".join(f"{r['name']} {r['share']:.0%}" for r in self.languages.head(5).iter_rows(named=True)))
        lines.append("  keywords: " + ", ".join(k for k, _ in self.keywords[:12]))
        if self.topics is not None:
            lines += ["  " + ln for ln in self.topics.summary().split("\n")]
        if self.entities.height:
            counts = self.entities.group_by("label").len().sort("len", descending=True)
            lines.append("  entities: " + ", ".join(f"{r['label']} {r['len']}" for r in counts.iter_rows(named=True)))
        if self.sentiment:
            lines.append("  sentiment: " + ", ".join(f"{k} {v:.0%}" for k, v in self.sentiment.items()))
        if self.summary_text:
            lines.append(f"  summary: {self.summary_text[:300]}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()


class NLPIntelligence:
    """Corpus-level understanding in one call; every part also works on its own."""

    def __init__(self, *, n_topics: int = 6, top_keywords: int = 20, entity_backend: str = "rules",
                 sentiment: bool = False, language: str | None = None):
        self.n_topics, self.top_keywords, self.entity_backend = n_topics, top_keywords, entity_backend
        self.sentiment, self.language = sentiment, language

    def analyze(self, texts) -> NLPReport:
        from .language import detect_language, language_profile
        from .nlp import TopicModel, corpus_languages, entities_frame, extract_keywords, summarize, vocabulary
        texts = [t for t in (["" if t is None else str(t) for t in texts]) if t.strip()]
        langs = [self.language] if self.language else corpus_languages(texts)
        lang = langs[0]
        # keywords per language (a phrase never mixes languages), weighted by each language's share
        by_lang: dict = {}
        for t in texts[:5000]:
            by_lang.setdefault(self.language or detect_language(t), []).append(t)
        keywords = []
        for code in langs:
            group = by_lang.get(code, [])
            if not group:
                continue
            share = len(group) / max(1, sum(len(g) for g in by_lang.values()))
            k = max(3, round(self.top_keywords * share))
            keywords += [(p, round(s * share, 4)) for p, s in
                         extract_keywords("\n".join(group[:2000]), top_k=k, language=code)]
        keywords.sort(key=lambda kv: -kv[1])
        topics = None
        if len(texts) >= 10:
            try:
                topics = TopicModel(n_topics=self.n_topics, language=langs).fit(texts)
            except ValueError:
                topics = None
        entities = entities_frame(texts[:5000], backend=self.entity_backend)
        sent = None
        if self.sentiment:
            from .transformers_tasks import sentiment
            labels = Counter(r["label"] for r in sentiment(texts[:2000]))
            total = sum(labels.values()) or 1
            sent = {k: v / total for k, v in labels.most_common()}
        summary_text = summarize("\n\n".join(by_lang.get(lang, texts)[:200]), sentences=3, language=lang)
        return NLPReport(len(texts), language_profile(texts), keywords, topics, entities, summary_text,
                         vocabulary(texts, language=langs), sent)

    def search_index(self, texts, method: str = "hybrid", **options):
        from .search import SearchIndex
        return SearchIndex(texts, method=method if method != "hybrid" or _has_st() else "bm25", **options)


def _has_st() -> bool:
    from .embeddings import _has
    return _has("sentence_transformers")


# ── 3. model engineering ─────────────────────────────────────────────────────

@dataclasses.dataclass
class TextModelResult:
    best: object
    leaderboard: pl.DataFrame
    approach: str

    def summary(self) -> str:
        lines = [f"Text model engine: best approach '{self.approach}'"]
        for r in self.leaderboard.iter_rows(named=True):
            lines.append("  " + ", ".join(f"{k}={v}" for k, v in r.items()))
        return "\n".join(lines)

    def __repr__(self) -> str:
        return self.summary()

    def predict(self, texts):
        return self.best.predict(texts)


class TextModelEngine:
    """Train and compare text classifiers, then hand back the best one and a drift monitor.

    ``approaches``: any of ``"tfidf"`` (word + char TF-IDF, linear), ``"lsa"`` (dense local embeddings),
    an encoder preset such as ``"multilingual-minilm"`` / ``"e5"`` / ``"labse"`` (needs
    sentence-transformers), or ``"transformer"`` (fine-tuning; needs transformers + torch).
    """

    def __init__(self, approaches=("tfidf", "lsa"), *, metric: str = "f1", mode: str = "auto",
                 fine_tune_model: str = "multilingual", seed: int = 0):
        self.approaches, self.metric, self.mode = list(approaches), metric, mode
        self.fine_tune_model, self.seed = fine_tune_model, seed

    def train(self, texts, labels, *, test_size: float = 0.2) -> TextModelResult:
        from sklearn.model_selection import train_test_split

        from .classify import TextClassifier
        texts = ["" if t is None else str(t) for t in texts]
        labels = list(labels)
        strat = labels if not isinstance(labels[0], (list, set, tuple)) and min(Counter(map(str, labels)).values()) >= 2 else None
        tr_x, te_x, tr_y, te_y = train_test_split(texts, labels, test_size=test_size, random_state=self.seed, stratify=strat)
        rows, models = [], {}
        for approach in self.approaches:
            t0 = time.perf_counter()
            try:
                if approach == "transformer":
                    from .finetune import fine_tune
                    model = fine_tune(tr_x, tr_y, model=self.fine_tune_model, seed=self.seed)
                else:
                    model = TextClassifier(mode=self.mode, features=approach, seed=self.seed).fit(tr_x, tr_y, evaluate=False)
                metrics = model.evaluate(te_x, te_y)
            except ImportError as exc:
                rows.append({"approach": approach, "status": f"skipped: {exc}"})
                continue
            models[approach] = model
            rows.append({"approach": approach, "status": "ok", "seconds": round(time.perf_counter() - t0, 2),
                         **{k: v for k, v in metrics.items() if isinstance(v, (int, float))}})
        ok = [r for r in rows if r["status"] == "ok"]
        if not ok:
            raise RuntimeError("no approach could be trained: " + "; ".join(r["status"] for r in rows))
        best = max(ok, key=lambda r: r.get(self.metric, r.get("f1", 0)))
        board = pl.DataFrame(rows).sort(self.metric, descending=True, nulls_last=True) if self.metric in ok[0] else pl.DataFrame(rows)
        # refit the winner on all data (fine-tuned models stay as trained)
        winner = models[best["approach"]]
        if best["approach"] != "transformer":
            winner = TextClassifier(mode=self.mode, features=best["approach"], seed=self.seed).fit(texts, labels, evaluate=False)
            winner.metrics_ = {k: v for k, v in best.items() if k not in ("approach", "status", "seconds")}
        return TextModelResult(winner, board, best["approach"])

    @staticmethod
    def monitor(reference_texts, **options):
        from .monitor import TextDriftMonitor
        return TextDriftMonitor(reference_texts, **options)
