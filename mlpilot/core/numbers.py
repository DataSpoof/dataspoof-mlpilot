"""Reading numbers written the way people type them: "1,20,000", "₹5,00,000", "Rs. 75,000/-", "$1,200.50", "NA"."""
from __future__ import annotations

import polars as pl

#: Text that means "no value" in a spreadsheet column of numbers.
GAP_MARKERS = ("", "-", "--", "?", "na", "n/a", "nan", "null", "none", "#n/a", "missing")

#: A currency mark before or after the number, including the Indian trailing "/-".
CURRENCY = r"(?i)^(?:₹|rs\.?|inr|\$|us\$|usd|€|eur|£|gbp|¥)\s*|\s*(?:₹|rs\.?|inr|/-|\$|usd|€|eur|£|gbp)$"


def gap_mask(s: pl.Series) -> pl.Series:
    """True where a text value is an empty-value marker ("-", "NA", "N/A", "?", …)."""
    return s.str.strip_chars().str.to_lowercase().is_in(list(GAP_MARKERS))


def parse_number_text(s: pl.Series) -> pl.Series:
    """Text to Float64: currency marks and thousands separators (Indian grouping too) are dropped; anything that
    still isn't a number, and the empty-value markers, become null."""
    t = s.str.strip_chars()
    num = t.str.replace(CURRENCY, "").str.strip_chars().str.replace_all(",", "").cast(pl.Float64, strict=False)
    return pl.select(pl.when(gap_mask(s)).then(None).otherwise(num)).to_series().alias(s.name)
