"""Indian spreadsheets and business-app connectors (Tally, Zoho Books, SAP B1, Busy, Google Sheets)."""

import datetime as dt
import io
import json

import polars as pl
import pytest

from mlpilot.ingestion import india
from mlpilot.ingestion import business_apps as b


def _register_xlsx() -> bytes:
    """A sales register as Tally/Busy users send it: title rows, a merged group header, Dr/Cr, totals."""
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.append(["ABC Traders Pvt Ltd"])
    ws.append(["Sales Register 1-Apr-2024 to 31-Mar-2025"])
    ws.append([])
    ws.append(["", "", "", "Amount", ""])
    ws.merge_cells("D4:E4")
    ws.append(["Date", "Party", "Voucher No", "Taxable", "Balance"])
    ws.append(["05-04-2024", "Sharma & Sons", "S/001", "₹1,20,000", "1,20,000.00 Dr"])
    ws.append(["12-04-2024", "Gupta Stores", "S/002", "2.5 L", "30,000.00 Cr"])
    ws.append(["", "", "", "", ""])
    ws.append(["03/05/2024", "Mehta Traders", "S/003", "(5,000)", "-"])
    ws.append(["Grand Total", "", "", "3,65,000", "85,000.00 Dr"])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def test_indian_amounts_and_units():
    assert india.parse_amount("₹ 5,00,000/-") == 500000
    assert india.parse_amount("12,34,567.50") == 1234567.5
    assert india.parse_amount("(1,200)") == -1200
    assert india.parse_amount("2.5 L") == 250000 and india.parse_amount("50 lakh") == 5_000_000
    assert india.parse_amount("1.2 Cr") == 12_000_000 and india.parse_amount("3 crore") == 30_000_000
    assert india.parse_amount("300.00 Cr", drcr=True) == -300            # a Dr/Cr column: credit, not crore
    assert india.parse_amount("Sharma") is None and india.parse_amount("-") is None


def test_a_messy_register_becomes_a_clean_table():
    df, rep = india.read_indian_excel(_register_xlsx(), return_report=True)
    assert rep["header_row"] == 5 and rep["title_rows_skipped"] == 4
    assert rep["total_rows_dropped"] == 1 and rep["blank_rows_dropped"] == 1
    assert df.columns == ["Date", "Party", "Voucher No", "Amount Taxable", "Amount Balance"]
    assert df["Date"].to_list() == [dt.date(2024, 4, 5), dt.date(2024, 4, 12), dt.date(2024, 5, 3)]
    assert df["Amount Taxable"].to_list() == [120000, 250000, -5000]
    assert df["Amount Balance"].to_list() == [120000, -30000, None]      # Dr positive, Cr negative, "-" missing


def test_the_hub_reads_indian_excel_uploads(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mlpilot.hub.app import bootstrap_admin, create_app
    url = f"sqlite:///{tmp_path / 'hub.db'}"
    app = create_app(database_url=url, artifact_root=str(tmp_path / "art"))
    c = TestClient(app)
    c.headers["Authorization"] = "Bearer " + bootstrap_admin(url)
    c.post("/api/workspaces", json={"name": "acct"})
    r = c.post("/api/workspaces/acct/datasets", files={"file": ("register.xlsx", _register_xlsx(),
                                                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")})
    assert r.status_code == 201, r.text
    assert r.json()["rows"] == 3 and r.json()["columns"] == 5


# ── fakes for the HTTP APIs ─────────────────────────────────────────────────
class _Resp:
    def __init__(self, status=200, body=None, text=None, content=None, headers=None):
        self.status_code = status
        self._body = body
        self.text = text if text is not None else (json.dumps(body) if body is not None else "")
        self.content = content if content is not None else self.text.encode()
        self.headers = headers or {"content-type": "application/json"}

    def json(self):
        return self._body


class _FakeRequests:
    def __init__(self, handler):
        self.handler, self.calls = handler, []
        self.utils = type("u", (), {"quote": staticmethod(lambda s: s)})

    def get(self, url, **kw):
        self.calls.append(("GET", url, kw))
        return self.handler("GET", url, kw)

    def post(self, url, **kw):
        self.calls.append(("POST", url, kw))
        return self.handler("POST", url, kw)

    def Session(self):
        outer = self

        class S:
            verify = True

            def get(self, url, **kw):
                return outer.get(url, **kw)

            def post(self, url, **kw):
                return outer.post(url, **kw)
        return S()


TALLY_DAYBOOK = """<ENVELOPE><BODY><DATA><TALLYMESSAGE>
<VOUCHER VCHTYPE="Sales"><DATE>20240405</DATE><VOUCHERTYPENAME>Sales</VOUCHERTYPENAME><VOUCHERNUMBER>S/001</VOUCHERNUMBER>
<PARTYLEDGERNAME>Sharma &amp; Sons</PARTYLEDGERNAME><NARRATION>April order</NARRATION><GUID>g1</GUID>
<ALLLEDGERENTRIES.LIST><LEDGERNAME>Sharma &amp; Sons</LEDGERNAME><ISPARTYLEDGER>Yes</ISPARTYLEDGER><AMOUNT>-118000.00</AMOUNT></ALLLEDGERENTRIES.LIST>
<ALLLEDGERENTRIES.LIST><LEDGERNAME>Sales</LEDGERNAME><ISPARTYLEDGER>No</ISPARTYLEDGER><AMOUNT>100000.00</AMOUNT></ALLLEDGERENTRIES.LIST>
</VOUCHER>
<VOUCHER VCHTYPE="Receipt"><DATE>20240420</DATE><VOUCHERTYPENAME>Receipt</VOUCHERTYPENAME><VOUCHERNUMBER>R/001</VOUCHERNUMBER>
<PARTYLEDGERNAME>Sharma &amp; Sons</PARTYLEDGERNAME><GUID>g2</GUID>
<ALLLEDGERENTRIES.LIST><ISPARTYLEDGER>Yes</ISPARTYLEDGER><AMOUNT>50000.00</AMOUNT></ALLLEDGERENTRIES.LIST>
</VOUCHER></TALLYMESSAGE></DATA></BODY></ENVELOPE>"""


def test_tally_day_book_and_ledgers(monkeypatch):
    def handler(method, url, kw):
        if method == "GET":
            return _Resp(text="<RESPONSE>TallyPrime Server is Running</RESPONSE>")
        req = kw["data"].decode()
        assert "<SVCURRENTCOMPANY>ABC Traders</SVCURRENTCOMPANY>" in req
        if "MLPLedgers" in req:
            return _Resp(text="<ENVELOPE><LEDGER NAME='Sharma &amp; Sons'><PARENT>Sundry Debtors</PARENT>"
                              "<OPENINGBALANCE>-10000.00</OPENINGBALANCE><CLOSINGBALANCE>-78000.00</CLOSINGBALANCE>"
                              "<GSTIN>27ABCDE1234F1Z5</GSTIN></LEDGER></ENVELOPE>")
        assert "<SVFROMDATE>20240401</SVFROMDATE>" in req and "Day Book" in req
        return _Resp(text=TALLY_DAYBOOK)
    monkeypatch.setattr(b, "_requests", lambda: _FakeRequests(handler))
    t = b.TallySource("http://tally:9000", company="ABC Traders")
    assert t.ping()
    v = t.vouchers("2024-04-01", "2024-04-30")
    assert v["voucher_type"].to_list() == ["Sales", "Receipt"] and v["amount"].to_list() == [-118000.0, 50000.0]
    assert v["party"][0] == "Sharma & Sons" and v["date"][0] == dt.date(2024, 4, 5)
    led = t.ledgers()
    assert led.row(0, named=True) == {"ledger": "Sharma & Sons", "group": "Sundry Debtors", "opening_balance": -10000.0,
                                      "closing_balance": -78000.0, "gstin": "27ABCDE1234F1Z5", "state": None}


def test_zoho_books_refreshes_its_token_and_pages(monkeypatch):
    monkeypatch.setenv("ZOHO_REFRESH", "r-123")
    pages = {1: {"invoices": [{"invoice_number": "INV-1", "total": "1180.0", "date": "2024-04-05"}], "page_context": {"has_more_page": True}},
             2: {"invoices": [{"invoice_number": "INV-2", "total": "590.5", "date": "2024-04-06"}], "page_context": {"has_more_page": False}}}

    def handler(method, url, kw):
        if url == "https://accounts.zoho.in/oauth/v2/token":
            assert kw["data"]["refresh_token"] == "r-123"           # resolved from env://, never stored
            return _Resp(body={"access_token": "at-1", "expires_in": 3600})
        assert url == "https://www.zohoapis.in/books/v3/invoices" and kw["headers"]["Authorization"] == "Zoho-oauthtoken at-1"
        return _Resp(body=pages[kw["params"]["page"]])
    fake = _FakeRequests(handler)
    monkeypatch.setattr(b, "_requests", lambda: fake)
    z = b.ZohoBooksSource("600123", client_id="cid", client_secret="sec", refresh_token="env://ZOHO_REFRESH")
    df = z.read("invoices")
    assert df["invoice_number"].to_list() == ["INV-1", "INV-2"] and df["total"].to_list() == [1180.0, 590.5]
    assert sum(1 for c in fake.calls if "oauth" in c[1]) == 1         # the token is reused across pages
    with pytest.raises(b.ConnectorError):
        z.read("passwords")


def test_sap_b1_logs_in_pages_and_logs_out(monkeypatch):
    def handler(method, url, kw):
        if url.endswith("/Login"):
            assert kw["json"]["CompanyDB"] == "SBODEMOIN"
            return _Resp(body={"SessionId": "s"})
        if url.endswith("/Logout"):
            return _Resp(status=204, body={})
        if "skip" in url:
            return _Resp(body={"value": [{"DocNum": 2, "DocTotal": 500.0}]})
        return _Resp(body={"value": [{"DocNum": 1, "DocTotal": 1200.0, "odata.etag": "x"}], "odata.nextLink": "Invoices?$skip=1"})
    fake = _FakeRequests(handler)
    monkeypatch.setattr(b, "_requests", lambda: fake)
    df = b.SAPB1Source("https://sap:50000/b1s/v1", "SBODEMOIN", "manager", password="pw").read("Invoices")
    assert df["DocNum"].to_list() == [1, 2] and df["DocTotal"].to_list() == [1200.0, 500.0]
    assert fake.calls[-1][1].endswith("/Logout")


def test_google_sheets_public_and_service_account(monkeypatch, tmp_path):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    monkeypatch.setenv("GSA_KEY", json.dumps({"client_email": "bot@p.iam.gserviceaccount.com", "private_key": pem}))

    def handler(method, url, kw):
        if "export" in url:
            assert kw["params"] == {"format": "csv", "gid": "42"}
            return _Resp(text="City,Sales\nPune,\"1,20,000\"\nNagpur,2.5 L\n", headers={"content-type": "text/csv"})
        if "oauth2" in url:
            assert kw["data"]["assertion"].count(".") == 2           # a signed JWT
            return _Resp(body={"access_token": "g-1"})
        assert kw["headers"]["Authorization"] == "Bearer g-1"
        return _Resp(body={"values": [["City", "Sales"], ["Pune", "₹50,000"], ["Surat"]]})
    monkeypatch.setattr(b, "_requests", lambda: _FakeRequests(handler))
    pub = b.GoogleSheetsSource("https://docs.google.com/spreadsheets/d/1AbCdEfGhIjKlMnOpQrStUvWxYz0123456/edit#gid=42").read()
    assert pub["Sales"].to_list() == [120000, 250000]
    priv = b.GoogleSheetsSource("1AbCdEfGhIjKlMnOpQrStUvWxYz0123456", service_account="env://GSA_KEY").read()
    assert priv["City"].to_list() == ["Pune", "Surat"] and priv["Sales"].to_list() == [50000, None]


def test_busy_reads_its_excel_exports():
    df = b.BusySource.from_export(_register_xlsx())
    assert df.height == 3 and "Amount Taxable" in df.columns


def test_hub_pulls_tally_into_a_dataset(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from mlpilot.hub.app import bootstrap_admin, create_app
    monkeypatch.setattr(b, "_requests", lambda: _FakeRequests(
        lambda m, u, kw: _Resp(text="<RESPONSE>TallyPrime Server is Running</RESPONSE>") if m == "GET" else _Resp(text=TALLY_DAYBOOK)))
    url = f"sqlite:///{tmp_path / 'hub.db'}"
    app = create_app(database_url=url, artifact_root=str(tmp_path / "art"))
    c = TestClient(app)
    c.headers["Authorization"] = "Bearer " + bootstrap_admin(url)
    c.post("/api/workspaces", json={"name": "acct"})
    r = c.post("/api/workspaces/acct/connectors", json={"name": "tally-ho", "kind": "tally", "config": {"url": "http://tally:9000"}})
    assert r.json()["status"] == "connected"
    assert c.post("/api/workspaces/acct/connectors", json={"name": "z", "kind": "zoho_books",
                                                           "config": {"refresh_token": "plain-secret"}}).status_code == 422
    p = c.post(f"/api/connectors/{r.json()['id']}/pull", json={"dataset": "daybook", "entity": "vouchers",
                                                               "from_date": "2024-04-01", "to_date": "2024-04-30"})
    assert p.status_code == 201, p.text
    assert p.json()["rows"] == 2
    assert c.post(f"/api/connectors/{r.json()['id']}/pull", json={"dataset": "daybook"}).status_code == 422
