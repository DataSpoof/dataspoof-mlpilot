"""Report delivery (email with PDF, WhatsApp), the Power BI / Excel OData feed and dataset exports."""

import base64
import io
import json

import polars as pl
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mlpilot.autobi.demo import sales_data  # noqa: E402
from mlpilot.hub import delivery  # noqa: E402
from mlpilot.hub.app import bootstrap_admin, create_app  # noqa: E402

REPORT = {"title": "Monthly sales", "generated_at": "2026-12-01T09:00:00", "kpis": [{"label": "Revenue", "display": "₹12.4 L"}, {"label": "Orders", "value": 310}],
          "summary": {"text": "Revenue **rose** 8% on Pune.", "source": "template"}, "sections": []}


class FakeSMTP:
    sent: list = []

    def __init__(self, host, port, **kw):
        self.host, self.port, self.tls, self.login_as = host, port, False, None

    def starttls(self, context=None):
        self.tls = True

    def login(self, u, p):
        self.login_as = (u, p)

    def send_message(self, msg):
        FakeSMTP.sent.append((self, msg))

    def quit(self):
        pass


def test_classify_recipients():
    assert delivery.classify("cfo@acme.in") == "email"
    assert delivery.classify("whatsapp:+919876543210") == "whatsapp"
    assert delivery.classify("+919876543210") is None and delivery.classify("whatsapp:12") is None


def test_email_delivery_uses_starttls_and_attaches_the_report(monkeypatch):
    FakeSMTP.sent = []
    monkeypatch.setattr(delivery.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setenv("AC_HUB_SMTP_URL", "smtp://reports%40acme.in:s3cret@smtp.acme.in:587")
    monkeypatch.setenv("AC_HUB_PUBLIC_URL", "https://mlpilot.acme.in")
    res = delivery.deliver(REPORT, ["cfo@acme.in", "nobody"], report_id="r1")
    assert res[0]["ok"] and not res[1]["ok"] and "not an email" in res[1]["error"]
    server, msg = FakeSMTP.sent[0]
    assert server.tls and server.login_as == ("reports@acme.in", "s3cret") and server.port == 587
    assert msg["To"] == "cfo@acme.in" and msg["From"] == "reports@acme.in" and msg["Subject"] == "Monthly sales"
    body = msg.get_body(("plain",)).get_content()
    assert "Revenue: ₹12.4 L" in body and "**" not in body and "https://mlpilot.acme.in/autobi/reports?report=r1" in body
    names = [p.get_filename() for p in msg.iter_attachments()]
    assert names and names[0].startswith("Monthly_sales.")


def test_email_without_settings_fails_softly(monkeypatch):
    monkeypatch.delenv("AC_HUB_SMTP_URL", raising=False)
    res = delivery.deliver(REPORT, ["cfo@acme.in"])
    assert not res[0]["ok"] and "AC_HUB_SMTP_URL" in res[0]["error"]


def test_whatsapp_template_and_text(monkeypatch):
    import requests
    calls = []

    class R:
        status_code = 200

        def json(self):
            return {"messages": [{"id": "wamid.1"}]}
    monkeypatch.setattr(requests, "post", lambda url, json=None, headers=None, timeout=None: calls.append((url, json, headers)) or R())
    monkeypatch.setenv("AC_HUB_WHATSAPP_TOKEN", "wa-token")
    monkeypatch.setenv("AC_HUB_WHATSAPP_PHONE_ID", "1055")
    monkeypatch.setenv("AC_HUB_WHATSAPP_TEMPLATE", "report_ready")
    assert delivery.deliver(REPORT, ["whatsapp:+91 98765 43210"])[0]["ok"] is False      # spaces aren't a number
    assert delivery.deliver(REPORT, ["whatsapp:+919876543210"])[0]["ok"]
    url, body, headers = calls[-1]
    assert url == "https://graph.facebook.com/v21.0/1055/messages" and headers["Authorization"] == "Bearer wa-token"
    assert body["to"] == "919876543210" and body["template"]["name"] == "report_ready"
    assert body["template"]["components"][0]["parameters"][0]["text"] == "Monthly sales"
    monkeypatch.delenv("AC_HUB_WHATSAPP_TEMPLATE")
    delivery.deliver(REPORT, ["whatsapp:+919876543210"])
    assert calls[-1][1]["type"] == "text" and "*Monthly sales*" in calls[-1][1]["text"]["body"]


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    d = tmp_path_factory.mktemp("out")
    url = f"sqlite:///{d}/hub.db"
    admin = bootstrap_admin(url)
    app = create_app(database_url=url, artifact_root=str(d / "art"))
    c = TestClient(app)
    H = lambda tok: {"Authorization": f"Bearer {tok}"}  # noqa: E731
    c.post("/api/workspaces", json={"name": "shop"}, headers=H(admin))
    viewer = c.post("/api/service-accounts", json={"name": "viewer"}, headers=H(admin)).json()
    c.put("/api/workspaces/shop/members", json={"user": viewer["id"], "role": "viewer"}, headers=H(admin))
    buf = io.BytesIO()
    sales_data(1200, seed=4).write_parquet(buf)
    ds = c.post("/api/workspaces/shop/datasets", files={"file": ("sales.parquet", buf.getvalue(), "application/octet-stream")},
                data={"name": "sales.2024"}, headers=H(admin)).json()
    return c, H, admin, viewer["token"], ds


def test_report_recipients_are_validated_and_delivered(hub, monkeypatch):
    c, H, admin, _, ds = hub
    W = "/api/workspaces/shop/autobi/reports"
    assert c.post(W, json={"dataset_id": ds["id"], "template": "sales", "recipients": ["not-an-address"]},
                  headers=H(admin)).status_code == 422
    r = c.post(W, json={"dataset_id": ds["id"], "template": "sales", "recipients": ["cfo@acme.in"]}, headers=H(admin)).json()
    FakeSMTP.sent = []
    monkeypatch.setattr(delivery.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setenv("AC_HUB_SMTP_URL", "smtp://bot:pw@smtp.acme.in:587")
    monkeypatch.setenv("AC_HUB_MAIL_FROM", "MLPilot <reports@acme.in>")
    out = c.post(f"/api/autobi/reports/{r['id']}/deliver", headers=H(admin))
    assert out.status_code == 200, out.text
    assert out.json()["deliveries"][0]["ok"] and len(FakeSMTP.sent) == 1
    assert c.get(f"/api/autobi/reports/{r['id']}", headers=H(admin)).json()["deliveries"][0]["to"] == "cfo@acme.in"


def test_odata_feed_for_power_bi(hub):
    c, H, admin, viewer, ds = hub
    basic = {"Authorization": "Basic " + base64.b64encode(f"powerbi:{admin}".encode()).decode()}
    svc = c.get("/odata/shop/", headers=basic)
    assert svc.status_code == 200 and svc.headers["odata-version"] == "4.0"
    assert svc.json()["value"] == [{"name": "sales_2024", "kind": "EntitySet", "url": "sales_2024", "title": "sales.2024"}]
    meta = c.get("/odata/shop/$metadata", headers=basic)
    assert meta.status_code == 200 and b'EntitySet Name="sales_2024"' in meta.content and b"Edm.Double" in meta.content
    page = c.get("/odata/shop/sales_2024?$top=7000", headers=basic).json()
    assert len(page["value"]) == 1200 and "@odata.nextLink" not in page
    small = c.get("/odata/shop/sales_2024?$top=10&$skip=5", headers=basic).json()
    assert [r["_row"] for r in small["value"]] == list(range(5, 15))
    col = next(k for k in small["value"][0] if k != "_row")
    sel = c.get(f"/odata/shop/sales_2024?$top=2&$select={col}", headers=basic).json()
    assert set(sel["value"][0]) == {"_row", col}
    assert c.get("/odata/shop/sales_2024?$select=nope", headers=basic).status_code == 400
    assert c.get("/odata/shop/", headers={"Authorization": "Basic " + base64.b64encode(b"x:wrong").decode()}).status_code == 401
    assert c.get("/odata/shop/").status_code == 401
    vb = {"Authorization": "Basic " + base64.b64encode(f"v:{viewer}".encode()).decode()}
    assert c.get("/odata/shop/", headers=vb).status_code == 403                # viewers can't pull raw rows
    pbids = c.get("/api/workspaces/shop/powerbi.pbids", headers=H(admin))
    assert json.loads(pbids.content)["connections"][0]["details"]["address"]["url"].endswith("/odata/shop/")


def test_dataset_export_to_excel_and_csv(hub):
    c, H, admin, viewer, ds = hub
    x = c.get(f"/api/datasets/{ds['id']}/export?format=xlsx", headers=H(admin))
    assert x.status_code == 200 and x.content[:2] == b"PK"
    back = pl.read_excel(io.BytesIO(x.content))
    assert back.height == 1200
    csv = c.get(f"/api/datasets/{ds['id']}/export?format=csv", headers=H(admin))
    assert csv.status_code == 200 and pl.read_csv(io.BytesIO(csv.content)).height == 1200
    assert c.get(f"/api/datasets/{ds['id']}/export?format=xlsx", headers=H(viewer)).status_code == 403
