"""Pipeline steps for multilingual text (usable in ``mlpilot.Pipeline`` and YAML/JSON configs).

* ``text_normalize`` - ``normalize_text`` on text columns (every option available as a parameter).
* ``text_language`` - adds ``<col>_language`` and ``<col>_script``.
* ``text_features`` - numeric quality features (words, sentences, readability, lexical diversity, ...).
* ``text_dedupe`` - drops near-duplicate rows (MinHash), fit-only.
* ``text_remove_boilerplate`` - learns lines repeated across documents and removes them everywhere.
* ``text_filter_language`` - keeps rows in the given languages, fit-only.
"""

from __future__ import annotations

import polars as pl

from ..core import Step, register_step


def _text_cols(df, columns):
    if columns is not None:
        return [c for c in columns if c in df.columns]
    from ..features.text import _text_columns
    return _text_columns(df)


@register_step
class TextNormalize(Step):
    name = "text_normalize"

    def __init__(self, *, columns=None, preset: str | None = None, fit_only=None, **options):
        super().__init__(fit_only=fit_only, columns=columns, preset=preset, **options)

    def _fit(self, df):
        return {"columns": _text_cols(df, self.params["columns"])}

    def _transform(self, df):
        from .normalize import PRESETS, normalize_text
        opts = {k: v for k, v in self.params.items() if k not in ("columns", "preset")}
        if self.params.get("preset"):
            opts = {**PRESETS[self.params["preset"]], **opts}
        cols = [c for c in self.state_["columns"] if c in df.columns]
        return df.with_columns([pl.col(c).map_elements(lambda t: normalize_text(t, **opts), return_dtype=pl.String)
                                .alias(c) for c in cols]) if cols else df


@register_step
class TextLanguage(Step):
    name = "text_language"

    def __init__(self, *, columns=None, script: bool = True, fit_only=None):
        super().__init__(fit_only=fit_only, columns=columns, script=script)

    def _fit(self, df):
        return {"columns": _text_cols(df, self.params["columns"])}

    def _transform(self, df):
        from .language import detect_language, detect_script
        out = []
        for c in self.state_["columns"]:
            if c not in df.columns:
                continue
            out.append(pl.col(c).map_elements(detect_language, return_dtype=pl.String).alias(f"{c}_language"))
            if self.params["script"]:
                out.append(pl.col(c).map_elements(lambda t: detect_script(t) or "none", return_dtype=pl.String)
                           .alias(f"{c}_script"))
        return df.with_columns(out) if out else df


_FEATURES = ("chars", "words", "sentences", "lexical_diversity", "repetition", "gibberish", "information_density",
             "readability", "toxicity", "upper_share")


@register_step
class TextFeatures(Step):
    name = "text_features"

    def __init__(self, *, columns=None, features=None, fit_only=None):
        super().__init__(fit_only=fit_only, columns=columns, features=list(features or _FEATURES))

    def _fit(self, df):
        return {"columns": _text_cols(df, self.params["columns"])}

    def _transform(self, df):
        from .quality import text_stats
        out = []
        for c in self.state_["columns"]:
            if c not in df.columns:
                continue
            stats = [text_stats(t) for t in df[c].to_list()]
            for f in self.params["features"]:
                out.append(pl.Series(f"{c}_{f}", [None if s[f] is None else float(s[f]) for s in stats], dtype=pl.Float64))
        return df.with_columns(out) if out else df


@register_step
class TextDedupe(Step):
    name = "text_dedupe"
    fit_only = True

    def __init__(self, *, column: str | None = None, threshold: float = 0.85, fit_only=None):
        super().__init__(fit_only=fit_only, column=column, threshold=threshold)

    def _column(self, df):
        if self.params["column"]:
            return self.params["column"]
        cols = _text_cols(df, None)
        return cols[0] if cols else None

    def row_mask(self, df):
        from .quality import near_duplicate_groups
        col = self._column(df)
        keep = [True] * df.height
        if col and col in df.columns:
            for g in near_duplicate_groups(df[col].to_list(), threshold=self.params["threshold"]):
                for i in g[1:]:
                    keep[i] = False
        return pl.Series("_keep", keep, dtype=pl.Boolean)

    def _transform(self, df):
        return df.filter(self.row_mask(df))


@register_step
class TextRemoveBoilerplate(Step):
    name = "text_remove_boilerplate"

    def __init__(self, *, columns=None, min_share: float = 0.05, min_count: int = 3, fit_only=None):
        super().__init__(fit_only=fit_only, columns=columns, min_share=min_share, min_count=min_count)

    def _fit(self, df):
        from .quality import boilerplate_lines
        cols = _text_cols(df, self.params["columns"])
        return {"lines": {c: [ln for ln, _ in boilerplate_lines(df[c].to_list(), min_share=self.params["min_share"],
                                                                 min_count=self.params["min_count"])] for c in cols}}

    def _transform(self, df):
        from .quality import remove_boilerplate
        out = []
        for c, lines in self.state_["lines"].items():
            if c in df.columns and lines:
                out.append(pl.Series(c, remove_boilerplate(df[c].to_list(), [(ln, 0) for ln in lines]), dtype=pl.String))
        return df.with_columns(out) if out else df


@register_step
class TextFilterLanguage(Step):
    name = "text_filter_language"
    fit_only = True

    def __init__(self, *, column: str, languages, fit_only=None):
        super().__init__(fit_only=fit_only, column=column,
                         languages=[languages] if isinstance(languages, str) else list(languages))

    def row_mask(self, df):
        from .language import detect_language
        if self.params["column"] not in df.columns:
            return pl.Series("_keep", [True] * df.height, dtype=pl.Boolean)
        wanted = set(self.params["languages"])
        return pl.Series("_keep", [detect_language(t) in wanted for t in df[self.params["column"]].to_list()],
                         dtype=pl.Boolean)

    def _transform(self, df):
        return df.filter(self.row_mask(df))
