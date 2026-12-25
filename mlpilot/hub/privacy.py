"""Personal data in Hub datasets (India's DPDP Act 2023, and GDPR-style duties).

Every dataset version is scanned when it is stored: values that look like Aadhaar numbers (checked with the
Verhoeff digit), PANs, Indian or international phone numbers, emails, card numbers (Luhn-checked), IP
addresses, and columns whose names say so (``name``, ``dob``, ``address``...). The result is kept on the
dataset as ``personal_data``; previews mask those columns for viewers; the dataset can record the ``purpose`` it
was collected for and a ``retention_days`` after which the privacy report flags it; and a masked copy can be made
in one call."""

from __future__ import annotations

import datetime as _dt
import hashlib
import os
import re

import polars as pl

from ..bigdata.governance import PII_PATTERNS

SAMPLE = 5000

# Verhoeff tables (Aadhaar's check digit)
_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
      [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
      [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
      [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
      [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
      [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def verhoeff_ok(digits: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _D[c][_P[i % 8][int(ch)]]
    return c == 0


def luhn_ok(digits: str) -> bool:
    total, alt = 0, False
    for ch in reversed(digits):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d > 4 else d * 2
        total, alt = total + d, not alt
    return total % 10 == 0


_AADHAAR = re.compile(r"(?<!\d)([2-9]\d{3})[\s-]?(\d{4})[\s-]?(\d{4})(?![\s-]?\d)")
_IN_PHONE = re.compile(r"(?<![\w+])(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\w)")
_CARD = re.compile(PII_PATTERNS["card"])
_SIMPLE = {k: re.compile(PII_PATTERNS[k]) for k in ("email", "pan", "ip", "iban")}
_PHONE = re.compile(PII_PATTERNS["phone"])

NAME_HINTS = {
    "aadhaar": ("aadhaar", "aadhar", "uidai", "uid_no"), "pan": ("pan", "pan_no", "pan_number", "pancard", "pan_card"),
    "phone": ("phone", "mobile", "contact_no", "whatsapp"), "email": ("email", "e_mail"),
    "name": ("first_name", "last_name", "full_name", "customer_name", "applicant_name", "patient_name"),
    "date_of_birth": ("dob", "date_of_birth", "birth_date", "birthdate"),
    "address": ("address", "street", "pincode", "pin_code"), "card": ("card_number", "card_no", "cc_number"),
    "account": ("account_number", "account_no", "acct_no", "ifsc"), "health": ("diagnosis", "medical", "disease"),
}
SENSITIVE = {"aadhaar", "card", "health", "account"}       # high risk: masked even for data scientists by default


def _kinds_in(text: str) -> list[str]:
    found = []
    for m in _AADHAAR.finditer(text):
        if verhoeff_ok("".join(m.groups())):
            found.append("aadhaar")
    for m in _CARD.finditer(text):
        d = re.sub(r"\D", "", m.group())
        if 13 <= len(d) <= 19 and luhn_ok(d) and "aadhaar" not in found:
            found.append("card")
    for k, rx in _SIMPLE.items():
        if rx.search(text):
            found.append(k)
    if _IN_PHONE.search(text) or ("aadhaar" not in found and "card" not in found and _PHONE.search(text)
                                  and len(re.sub(r"\D", "", text)) >= 10 and "ip" not in found):
        found.append("phone")
    return found


def _norm(col: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", col.lower()).strip("_")


def scan(df: pl.DataFrame, *, sample: int = SAMPLE) -> dict:
    """``{column: {"kinds": [...], "share": 0.93, "by": "values"|"name"}}`` for columns that hold personal data."""
    out: dict = {}
    head = df.head(sample)
    for col, dtype in head.schema.items():
        n = _norm(col)
        by_name = [k for k, hints in NAME_HINTS.items() if any(n == h or n.startswith(h + "_") or n.endswith("_" + h)
                                                               for h in hints)]
        kinds: dict = {}
        values = [str(v) for v in head[col].drop_nulls().to_list()] if dtype in (pl.String, pl.Int64, pl.Int32, pl.UInt64,
                                                                                  pl.Float64, pl.Categorical) else []
        values = [v for v in values if v][:sample]
        for v in values:
            for k in set(_kinds_in(v)):
                kinds[k] = kinds.get(k, 0) + 1
        share = max(kinds.values()) / len(values) if kinds and values else 0.0
        hits = sorted(k for k, c in kinds.items() if values and c / len(values) >= 0.2)
        if hits or by_name:
            out[col] = {"kinds": sorted(set(hits) | set(by_name)), "share": round(share, 3),
                        "by": "values" if hits else "name"}
    return out


def mask_value(v, kind_salt: str):
    if v is None:
        return None
    return "<masked:" + hashlib.sha256((kind_salt + str(v)).encode()).hexdigest()[:10] + ">"


def _salt(workspace_id: str) -> str:
    return (os.environ.get("AC_HUB_PII_SALT") or "mlpilot") + ":" + workspace_id


def mask_frame(df: pl.DataFrame, personal: dict, workspace_id: str, *, only=None) -> pl.DataFrame:
    """Replace each personal-data column by a salted hash (equal values stay equal, so joins still work)."""
    salt = _salt(workspace_id)
    cols = [c for c in personal if c in df.columns and (only is None or set(personal[c]["kinds"]) & set(only))]
    if not cols:
        return df
    return df.with_columns([pl.col(c).map_elements(lambda v, s=salt + c: mask_value(v, s), return_dtype=pl.String)
                            .alias(c) for c in cols])


def for_viewer(df: pl.DataFrame, personal: dict | None, workspace_id: str, role: str | None) -> pl.DataFrame:
    """What ``role`` may see of ``df``: viewers see every personal-data column masked; data scientists see
    sensitive ones (Aadhaar, card, account, health) masked; approvers and admins see everything."""
    if not personal or role in ("approver", "admin"):
        return df
    return mask_frame(df, personal, workspace_id, only=None if role in (None, "viewer") else SENSITIVE)


def overdue(created_at, retention_days: int | None) -> bool:
    if not retention_days or created_at is None:
        return False
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=_dt.timezone.utc)
    return created_at + _dt.timedelta(days=retention_days) < _dt.datetime.now(_dt.timezone.utc)
