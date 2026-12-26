"""Connectors for the accounting and business systems Indian companies run on.

* ``TallySource``      Tally Prime / Tally.ERP 9 through its XML-over-HTTP server (Gateway of Tally → F1 Help
  → Settings → Connectivity: "TallyPrime acts as Server", port 9000). Vouchers (day book) and ledgers.
* ``ZohoBooksSource``  Zoho Books REST API v3 with an OAuth refresh token (India data centre by default).
* ``SAPB1Source``      SAP Business One Service Layer (OData): log in, page through an entity, log out.
* ``BusySource``       Busy Accounting: no network API, so it reads Busy's Excel/CSV report exports (through
  ``read_indian_excel``) or, for Busy on SQL Server, a SQL query.
* ``GoogleSheetsSource``  a sheet shared "anyone with the link" (CSV export) or a private sheet through a
  service account (Sheets API v4, JWT signed locally - no Google client library needed).

Credentials are always secret references (``env://``, ``vault://``, ``aws-sm://``, ``file://``) resolved at
call time, never stored in connector settings. Every result goes through ``tidy_indian`` (amounts, dates,
total rows).
"""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
import time
import xml.etree.ElementTree as ET
from typing import Any

import polars as pl

from .india import read_indian_excel, tidy_indian

TIMEOUT = 60


def _secret(v):
    from ..secretstore import resolve
    return resolve(v) if isinstance(v, str) else v


def _requests():
    import requests
    return requests


class ConnectorError(RuntimeError):
    pass


def _check(resp, what: str):
    if resp.status_code >= 400:
        raise ConnectorError(f"{what} failed: HTTP {resp.status_code}: {resp.text[:300]}")
    return resp


# ── Tally ───────────────────────────────────────────────────────────────────
class TallySource:
    """``TallySource("http://tally-pc:9000", company="ABC Traders").vouchers("2024-04-01", "2025-03-31")``."""

    def __init__(self, url: str = "http://localhost:9000", company: str | None = None, timeout: float = TIMEOUT):
        self.url, self.company, self.timeout = url.rstrip("/"), company, timeout

    def _envelope(self, report: str, variables: dict[str, str], tdl: str = "") -> str:
        static = "".join(f"<{k}>{_xml(v)}</{k}>" for k, v in {"SVEXPORTFORMAT": "$$SysName:XML", **variables}.items())
        if self.company:
            static += f"<SVCURRENTCOMPANY>{_xml(self.company)}</SVCURRENTCOMPANY>"
        return ("<ENVELOPE><HEADER><VERSION>1</VERSION><TALLYREQUEST>Export</TALLYREQUEST><TYPE>Data</TYPE>"
                f"<ID>{_xml(report)}</ID></HEADER><BODY><DESC><STATICVARIABLES>{static}</STATICVARIABLES>{tdl}</DESC>"
                "</BODY></ENVELOPE>")

    def _post(self, xml: str) -> ET.Element:
        r = _check(_requests().post(self.url, data=xml.encode("utf-8"), headers={"Content-Type": "text/xml"},
                                    timeout=self.timeout), "Tally request")
        text = r.content.decode("utf-8", errors="replace").replace("&#4;", "")    # Tally's control character
        try:
            return ET.fromstring(text)
        except ET.ParseError as exc:
            raise ConnectorError(f"Tally sent something that isn't XML: {exc}") from None

    def ping(self) -> bool:
        r = _requests().get(self.url, timeout=self.timeout)
        return r.status_code == 200 and "tally" in r.text.lower()

    def vouchers(self, from_date: str, to_date: str) -> pl.DataFrame:
        """Every voucher (sales, purchase, receipt, payment, journal ...) between the dates (YYYY-MM-DD)."""
        f, t = (dt.date.fromisoformat(x).strftime("%Y%m%d") for x in (from_date, to_date))
        root = self._post(self._envelope("Day Book", {"SVFROMDATE": f, "SVTODATE": t}))
        rows = []
        for v in root.iter("VOUCHER"):
            entries = list(v.iter("ALLLEDGERENTRIES.LIST")) + list(v.iter("LEDGERENTRIES.LIST"))
            amount = next((_num(e.findtext("AMOUNT")) for e in entries if e.findtext("ISPARTYLEDGER") == "Yes"), None)
            if amount is None and entries:
                amount = _num(entries[0].findtext("AMOUNT"))
            rows.append({"date": _tally_date(v.findtext("DATE")), "voucher_type": v.findtext("VOUCHERTYPENAME") or v.get("VCHTYPE"),
                         "voucher_number": v.findtext("VOUCHERNUMBER"), "party": v.findtext("PARTYLEDGERNAME"),
                         "amount": amount, "narration": v.findtext("NARRATION"), "guid": v.findtext("GUID")})
        return pl.DataFrame(rows, schema={"date": pl.Date, "voucher_type": pl.String, "voucher_number": pl.String,
                                          "party": pl.String, "amount": pl.Float64, "narration": pl.String, "guid": pl.String})

    def ledgers(self) -> pl.DataFrame:
        """Every ledger with its group, opening and closing balance (Tally's sign: negative is debit)."""
        tdl = ("<TDL><TDLMESSAGE><COLLECTION NAME='MLPLedgers' ISMODIFY='No'><TYPE>Ledger</TYPE>"
               "<FETCH>NAME,PARENT,OPENINGBALANCE,CLOSINGBALANCE,GSTIN,LEDSTATENAME</FETCH></COLLECTION></TDLMESSAGE></TDL>")
        xml = ("<ENVELOPE><HEADER><VERSION>1</VERSION><TALLYREQUEST>Export</TALLYREQUEST><TYPE>Collection</TYPE>"
               "<ID>MLPLedgers</ID></HEADER><BODY><DESC><STATICVARIABLES><SVEXPORTFORMAT>$$SysName:XML</SVEXPORTFORMAT>"
               + (f"<SVCURRENTCOMPANY>{_xml(self.company)}</SVCURRENTCOMPANY>" if self.company else "")
               + f"</STATICVARIABLES>{tdl}</DESC></BODY></ENVELOPE>")
        root = self._post(xml)
        rows = [{"ledger": led.get("NAME") or led.findtext("NAME"), "group": led.findtext("PARENT"),
                 "opening_balance": _num(led.findtext("OPENINGBALANCE")), "closing_balance": _num(led.findtext("CLOSINGBALANCE")),
                 "gstin": led.findtext("GSTIN"), "state": led.findtext("LEDSTATENAME")} for led in root.iter("LEDGER")]
        return pl.DataFrame(rows, schema={"ledger": pl.String, "group": pl.String, "opening_balance": pl.Float64,
                                          "closing_balance": pl.Float64, "gstin": pl.String, "state": pl.String})


def _xml(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("'", "&apos;").replace('"', "&quot;")


def _num(s) -> float | None:
    if s is None or not str(s).strip():
        return None
    from .india import parse_amount
    return parse_amount(str(s).strip())


def _tally_date(s) -> dt.date | None:
    try:
        return dt.datetime.strptime(str(s).strip(), "%Y%m%d").date() if s else None
    except ValueError:
        return None


# ── Zoho Books ──────────────────────────────────────────────────────────────
class ZohoBooksSource:
    """``ZohoBooksSource("60012345", client_id="env://ZOHO_ID", client_secret="env://ZOHO_SECRET",
    refresh_token="vault://secret/zoho#refresh").read("invoices")``. ``dc``: in, com, eu, com.au, jp."""

    MODULES = ("invoices", "bills", "contacts", "items", "salesorders", "purchaseorders", "expenses",
               "creditnotes", "customerpayments", "vendorpayments", "journals", "chartofaccounts")

    def __init__(self, organization_id: str, *, client_id: str, client_secret: str, refresh_token: str, dc: str = "in",
                 timeout: float = TIMEOUT):
        self.org, self.client_id, self.client_secret, self.refresh_token = organization_id, client_id, client_secret, refresh_token
        self.accounts = f"https://accounts.zoho.{dc}"
        self.api = f"https://www.zohoapis.{dc}/books/v3"
        self.timeout = timeout
        self._token: tuple[str, float] | None = None

    def token(self) -> str:
        if self._token and self._token[1] > time.time() + 60:
            return self._token[0]
        r = _check(_requests().post(f"{self.accounts}/oauth/v2/token", data={
            "refresh_token": _secret(self.refresh_token), "client_id": _secret(self.client_id),
            "client_secret": _secret(self.client_secret), "grant_type": "refresh_token"}, timeout=self.timeout), "Zoho token refresh")
        body = r.json()
        if "access_token" not in body:
            raise ConnectorError(f"Zoho didn't return an access token: {body.get('error', body)}")
        self._token = (body["access_token"], time.time() + float(body.get("expires_in", 3600)))
        return self._token[0]

    def read(self, module: str = "invoices", *, params: dict | None = None, max_pages: int = 500) -> pl.DataFrame:
        if module not in self.MODULES:
            raise ConnectorError(f"module must be one of {', '.join(self.MODULES)}")
        rows: list[dict] = []
        for page in range(1, max_pages + 1):
            r = _check(_requests().get(f"{self.api}/{module}", params={"organization_id": self.org, "page": page,
                                                                         "per_page": 200, **(params or {})},
                                       headers={"Authorization": f"Zoho-oauthtoken {self.token()}"}, timeout=self.timeout),
                       f"Zoho Books {module}")
            body = r.json()
            rows.extend(body.get(module) or next((v for k, v in body.items() if isinstance(v, list)), []))
            if not (body.get("page_context") or {}).get("has_more_page"):
                break
        return tidy_indian(_frame(rows))


# ── SAP Business One ────────────────────────────────────────────────────────
class SAPB1Source:
    """``SAPB1Source("https://sap:50000/b1s/v1", "SBODEMOIN", "manager", password="vault://secret/sap#pw").read("Invoices")``.

    ``verify``: True, False (a self-signed test server only) or the path to your CA bundle."""

    def __init__(self, url: str, company_db: str, username: str, *, password: str, verify: Any = True, timeout: float = TIMEOUT):
        self.url, self.company_db, self.username, self.password = url.rstrip("/"), company_db, username, password
        self.verify, self.timeout = verify, timeout

    def read(self, entity: str = "Invoices", *, select: str | None = None, filter: str | None = None,
             max_rows: int = 1_000_000) -> pl.DataFrame:
        req = _requests()
        s = req.Session()
        s.verify = self.verify
        _check(s.post(f"{self.url}/Login", json={"CompanyDB": self.company_db, "UserName": self.username,
                                                  "Password": _secret(self.password)}, timeout=self.timeout), "SAP B1 login")
        rows: list[dict] = []
        try:
            params = {k: v for k, v in {"$select": select, "$filter": filter}.items() if v}
            url = f"{self.url}/{entity}"
            while url and len(rows) < max_rows:
                r = _check(s.get(url, params=params, headers={"Prefer": "odata.maxpagesize=500"}, timeout=self.timeout),
                           f"SAP B1 {entity}")
                body = r.json()
                rows.extend(body.get("value", []))
                nxt = body.get("odata.nextLink") or body.get("@odata.nextLink")
                url = (nxt if nxt.startswith("http") else f"{self.url}/{nxt.lstrip('/')}") if nxt else None
                params = {}
        finally:
            try:
                s.post(f"{self.url}/Logout", timeout=self.timeout)
            except Exception:  # noqa: BLE001
                pass
        return tidy_indian(_frame(rows[:max_rows]))


# ── Busy ────────────────────────────────────────────────────────────────────
class BusySource:
    """Busy has no network API: read its report exports, or its SQL Server database."""

    @staticmethod
    def from_export(path_or_bytes, sheet: str | int | None = None) -> pl.DataFrame:
        """An Excel (Busy: Display → report → Export to Excel) or CSV export."""
        name = str(path_or_bytes) if not isinstance(path_or_bytes, (bytes, bytearray)) else ""
        if name.lower().endswith(".csv"):
            return tidy_indian(pl.read_csv(name, infer_schema_length=0))
        return read_indian_excel(path_or_bytes, sheet)

    @staticmethod
    def from_sql(url: str, query: str) -> pl.DataFrame:
        """Busy on SQL Server: ``mssql+pyodbc://...`` (a secret reference is fine) and a SELECT."""
        from .sql import SQLSource
        return tidy_indian(SQLSource(_secret(url)).read(query))


# ── Google Sheets ───────────────────────────────────────────────────────────
class GoogleSheetsSource:
    """``GoogleSheetsSource("https://docs.google.com/spreadsheets/d/<id>/edit#gid=0").read()`` for a sheet shared
    with "anyone with the link"; pass ``service_account="vault://secret/gsa"`` (the JSON key) for a private one
    (share the sheet with the service account's email)."""

    def __init__(self, sheet: str, *, worksheet: str | None = None, gid: str | None = None,
                 service_account: str | None = None, timeout: float = TIMEOUT):
        import re
        m = re.search(r"/d/([A-Za-z0-9_-]{20,})", sheet)
        self.sheet_id = m.group(1) if m else sheet
        g = re.search(r"[#&?]gid=(\d+)", sheet)
        self.gid = gid or (g.group(1) if g else None)
        self.worksheet, self.service_account, self.timeout = worksheet, service_account, timeout

    def _access_token(self) -> str:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding
        info = _secret(self.service_account)
        info = json.loads(info) if isinstance(info, str) else info
        now = int(time.time())
        enc = lambda d: base64.urlsafe_b64encode(json.dumps(d, separators=(",", ":")).encode()).rstrip(b"=")  # noqa: E731
        head = enc({"alg": "RS256", "typ": "JWT"}) + b"." + enc({
            "iss": info["client_email"], "scope": "https://www.googleapis.com/auth/spreadsheets.readonly",
            "aud": info.get("token_uri", "https://oauth2.googleapis.com/token"), "iat": now, "exp": now + 3600})
        key = serialization.load_pem_private_key(info["private_key"].encode(), password=None)
        sig = base64.urlsafe_b64encode(key.sign(head, padding.PKCS1v15(), hashes.SHA256())).rstrip(b"=")
        r = _check(_requests().post(info.get("token_uri", "https://oauth2.googleapis.com/token"), data={
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer", "assertion": (head + b"." + sig).decode()},
            timeout=self.timeout), "Google token")
        return r.json()["access_token"]

    def read(self) -> pl.DataFrame:
        req = _requests()
        if self.service_account:
            rng = self.worksheet or "A:ZZ"
            r = _check(req.get(f"https://sheets.googleapis.com/v4/spreadsheets/{self.sheet_id}/values/{req.utils.quote(rng)}",
                               headers={"Authorization": f"Bearer {self._access_token()}"}, timeout=self.timeout), "Google Sheets")
            values = r.json().get("values") or []
            if not values:
                return pl.DataFrame()
            head, body = values[0], values[1:]
            width = len(head)
            return tidy_indian(pl.DataFrame([list(r_) + [None] * (width - len(r_)) for r_ in body],
                                            schema={str(h) or f"column_{i + 1}": pl.String for i, h in enumerate(head)}, orient="row"))
        params = {"format": "csv"}
        if self.gid:
            params["gid"] = self.gid
        r = _check(req.get(f"https://docs.google.com/spreadsheets/d/{self.sheet_id}/export", params=params,
                           timeout=self.timeout, allow_redirects=True), "Google Sheets export")
        if "text/html" in r.headers.get("content-type", ""):
            raise ConnectorError("The sheet isn't shared with 'anyone with the link': share it, or use a service account")
        return tidy_indian(pl.read_csv(io.BytesIO(r.content), infer_schema_length=0))


def _frame(rows: list[dict]) -> pl.DataFrame:
    """API records to a DataFrame: nested objects and lists kept as JSON text, everything else as text first
    (``tidy_indian`` then types amounts and dates)."""
    if not rows:
        return pl.DataFrame()
    cols: dict[str, list] = {}
    for i, r in enumerate(rows):
        for k, v in r.items():
            if k.startswith("odata.") or k.startswith("@"):
                continue
            cols.setdefault(k, [None] * i)
    for r in rows:
        for k in cols:
            v = r.get(k)
            cols[k].append(json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else (None if v is None else str(v)))
    out = pl.DataFrame({k: pl.Series(k, v, dtype=pl.String) for k, v in cols.items()})
    casts = []
    for c in out.columns:
        num = out[c].cast(pl.Float64, strict=False)
        if out[c].null_count() < out.height and num.null_count() == out[c].null_count():
            casts.append(num.cast(pl.Int64) if (num.drop_nulls() % 1 == 0).all() else num)
    return out.with_columns(casts) if casts else out


SOURCES = {"tally": TallySource, "zoho_books": ZohoBooksSource, "sap_b1": SAPB1Source, "busy": BusySource,
           "google_sheets": GoogleSheetsSource}

__all__ = ["TallySource", "ZohoBooksSource", "SAPB1Source", "BusySource", "GoogleSheetsSource", "ConnectorError", "SOURCES"]
