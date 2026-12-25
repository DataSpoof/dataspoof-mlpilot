"""Security hardening: safe model loading, HTTPS, rate limits, lockout, scoped tokens and deployment keys."""

import io
import json
import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mlpilot.hub.app import bootstrap_admin, create_app  # noqa: E402

REMOTE = ("203.0.113.7", 50000)


class NotAModelClass:            # lives in the tests package: not on the pickle allowlist
    def __init__(self):
        self.x = 1


def _churn(n, seed):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, n)
    z = -0.5 - 0.08 * tenure + rng.normal(0, 0.4, n)
    return pl.DataFrame({"customer_id": [f"c{i}" for i in range(n)], "tenure": tenure, "amount": rng.lognormal(8, 0.5, n),
                         "plan": rng.choice(["a", "b"], n), "churn": (1 / (1 + np.exp(-z)) > rng.random(n)).astype(int)})


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    from mlpilot.automl import AutoML
    m = AutoML("churn", time_budget=3, include=["logistic_regression"], cv=3, ensemble=False, verbose=False)
    m.fit(_churn(600, 1).drop("customer_id"))
    return m.save(tmp_path_factory.mktemp("m") / "model")


# ── 1. models can't run code when loaded ────────────────────────────────────
def _swap_model_file(src: Path, obj, dst: Path) -> Path:
    import shutil

    import joblib

    from mlpilot.automl._persist import file_sha256
    shutil.copytree(src, dst)
    joblib.dump(obj, dst / "model.joblib")
    man = json.loads((dst / "manifest.json").read_text())
    man["model_sha256"] = file_sha256(dst / "model.joblib")       # an attacker can fix the checksum too
    (dst / "manifest.json").write_text(json.dumps(man))
    return dst


class _RunsACommand:
    def __reduce__(self):
        return (os.system, ("echo owned > owned.txt",))


class _Evals:
    def __reduce__(self):
        return (eval, ("__import__('os').system('echo owned > owned.txt')",))


def test_a_booby_trapped_model_is_refused_before_it_runs(model_dir, tmp_path, monkeypatch):
    from mlpilot.automl import load_model
    from mlpilot.safe_pickle import UnsafePickleError
    monkeypatch.chdir(tmp_path)
    assert load_model(model_dir).predict(_churn(5, 2).drop("customer_id", "churn")).len() == 5   # real models still load
    for i, payload in enumerate([_RunsACommand(), _Evals()]):
        bad = _swap_model_file(model_dir, payload, tmp_path / f"bad{i}")
        with pytest.raises(UnsafePickleError):
            load_model(bad)
    assert not (tmp_path / "owned.txt").exists()
    # your own classes: refused by default, loaded when trusted or allowed by module
    own = _swap_model_file(model_dir, NotAModelClass(), tmp_path / "own")
    with pytest.raises(UnsafePickleError, match="trusted=True"):
        load_model(own)
    assert type(load_model(own, trusted=True).model_).__name__ == "NotAModelClass"
    monkeypatch.setenv("AC_PICKLE_ALLOW", NotAModelClass.__module__.split(".")[0])
    assert type(load_model(own).model_).__name__ == "NotAModelClass"


def test_the_allowlist_refuses_known_gadgets():
    from mlpilot.safe_pickle import is_allowed
    for mod, name in [("builtins", "eval"), ("builtins", "getattr"), ("os", "system"), ("subprocess", "Popen"),
                      ("numpy", "load"), ("numpy", "fromfile"), ("pandas", "read_pickle"), ("pandas", "eval"),
                      ("polars", "read_csv"), ("polars", "sql"), ("importlib", "import_module"), ("pickle", "loads"),
                      ("mlpilot.hub.app", "create_app"), ("sklearn.datasets", "fetch_openml"), ("ctypes", "CDLL")]:
        assert not is_allowed(mod, name), (mod, name)
    for mod, name in [("numpy", "ndarray"), ("sklearn.linear_model._logistic", "LogisticRegression"),
                      ("lightgbm.sklearn", "LGBMClassifier"), ("copyreg", "_reconstructor")]:
        assert is_allowed(mod, name), (mod, name)


# ── a Hub with a deployed model ─────────────────────────────────────────────
@pytest.fixture(scope="module")
def hub(tmp_path_factory, model_dir):
    from mlpilot.hub.storage import tar_directory
    d = tmp_path_factory.mktemp("hub")
    url = f"sqlite:///{d}/hub.db"
    tok = bootstrap_admin(url)
    H = {"Authorization": f"Bearer {tok}"}
    c = TestClient(create_app(database_url=url, artifact_root=str(d / "art")))
    for ws in ("w", "other"):
        assert c.post("/api/workspaces", json={"name": ws}, headers=H).status_code == 201
    blob = tar_directory(model_dir)
    assert c.post("/api/workspaces/w/models/churn/versions", files={"artifact": ("m.tar.gz", blob, "application/gzip")},
                  data={"metrics": "{}"}, headers=H).status_code == 201
    r = c.post("/api/workspaces/w/console/deployments", json={"model_name": "churn", "version": 1, "name": "churn-api",
                                                               "environment": "dev"}, headers=H)
    assert r.status_code == 201, r.text
    rows = _churn(3, 5).drop("customer_id", "churn").to_dicts()
    return {"url": url, "art": str(d / "art"), "H": H, "c": c, "rows": rows}


def _app(hub, monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return create_app(database_url=hub["url"], artifact_root=hub["art"])


# ── 2. HTTPS ────────────────────────────────────────────────────────────────
def test_plain_http_is_refused_from_other_machines(hub, monkeypatch):
    app = _app(hub, monkeypatch)
    remote = TestClient(app, client=REMOTE)
    r = remote.get("/api/me", headers=hub["H"])
    assert r.status_code == 403 and "HTTPS" in r.json()["detail"]
    assert remote.get("/health").status_code == 200                        # load balancer probes still work
    secure = TestClient(app, base_url="https://hub.example", client=REMOTE)
    r = secure.get("/api/me", headers=hub["H"])
    assert r.status_code == 200 and "max-age=" in r.headers["strict-transport-security"]
    assert TestClient(app).get("/api/me", headers=hub["H"]).status_code == 200       # this machine: allowed
    assert TestClient(_app(hub, monkeypatch, AC_HUB_REQUIRE_HTTPS="1")).get("/api/me", headers=hub["H"]).status_code == 403


def test_hub_serve_refuses_plain_http_on_a_network_address(capsys):
    from mlpilot.deploy.cli import main
    assert main(["hub", "serve", "--host", "0.0.0.0"]) == 2
    assert "refusing to serve plain HTTP" in capsys.readouterr().err
    assert main(["hub", "serve", "--host", "0.0.0.0", "--ssl-certfile", "x.pem"]) == 2      # key missing


# ── 3. rate limits and lockout ──────────────────────────────────────────────
def test_rate_limit_and_lockout(hub, monkeypatch):
    c = TestClient(_app(hub, monkeypatch, AC_HUB_RATE_LIMIT="5/minute", AC_HUB_LOCKOUT="3/60/60"))
    codes = [c.get("/api/me", headers=hub["H"]).status_code for _ in range(7)]
    assert codes[:5] == [200] * 5 and codes[-1] == 429
    c = TestClient(_app(hub, monkeypatch, AC_HUB_RATE_LIMIT="600/minute", AC_HUB_LOCKOUT="3/60/60"), client=("198.51.100.9", 1))
    c.base_url = "https://hub.example"
    for _ in range(3):
        assert c.get("/api/me", headers={"Authorization": "Bearer ach_guess"}).status_code == 401
    r = c.get("/api/me", headers=hub["H"])                          # locked out, even with a good token
    assert r.status_code == 429 and int(r.headers["retry-after"]) > 0
    log = hub["c"].get("/api/audit", params={"action": "security.lockout"}, headers=hub["H"])
    assert log.status_code == 200 and "security.lockout" in log.text


# ── 5. scoped tokens ────────────────────────────────────────────────────────
def _token(hub, **body):
    r = hub["c"].post("/api/tokens", json={"name": "t", **body}, headers=hub["H"])
    assert r.status_code == 201, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def test_scoped_tokens(hub):
    c, rows = hub["c"], hub["rows"]
    ro = _token(hub, scopes=["read"])
    assert c.get("/api/workspaces/w/console/deployments", headers=ro).status_code == 200
    assert c.post("/api/workspaces", json={"name": "nope"}, headers=ro).status_code == 403
    assert c.post("/v1/predict/churn-api", json={"records": rows}, headers=ro).status_code == 403
    assert c.post("/api/tokens", json={"name": "escalate"}, headers=ro).status_code == 403    # can't mint a full token
    pred = _token(hub, scopes=["predict"])
    assert c.post("/v1/predict/churn-api", json={"records": rows}, headers=pred).status_code == 200
    assert c.get("/api/workspaces/w/console/deployments", headers=pred).status_code == 403
    confined = _token(hub, workspace="other")
    assert c.get("/api/workspaces/other/console/deployments", headers=confined).status_code == 200
    assert c.get("/api/workspaces/w/console/deployments", headers=confined).status_code == 404
    assert set(c.get("/api/me", headers=confined).json()["workspaces"]) == {"other"}
    assert c.post("/v1/predict/churn-api", json={"records": rows}, headers=confined).status_code == 404
    assert c.post("/api/tokens", json={"name": "x", "scopes": ["admin"]}, headers=hub["H"]).status_code == 422
    assert c.post("/api/tokens", json={"name": "x", "days": 3650}, headers=hub["H"]).status_code == 422   # max 365 days


# ── 4. deployment keys ──────────────────────────────────────────────────────
def test_deployment_keys_reach_one_endpoint_only(hub, monkeypatch):
    c, H, rows = hub["c"], hub["H"], hub["rows"]
    r = c.post("/api/workspaces/w/console/deployments/churn-api/keys", json={"name": "website", "daily_quota": 5}, headers=H)
    assert r.status_code == 201, r.text
    key, key_id = r.json()["key"], r.json()["id"]
    assert key.startswith("mlp_") and "key" not in c.get("/api/workspaces/w/console/deployments/churn-api/keys", headers=H).json()[0]
    out = c.post("/v1/predict/churn-api", json={"records": rows}, headers={"X-API-Key": key})
    assert out.status_code == 200 and len(out.json()["predictions"]) == 3
    assert c.post("/v1/predict/churn-api", json={"records": rows[:1]}, headers={"Authorization": f"Bearer {key}"}).status_code == 200
    # one more record would pass the quota of 5 records a day
    assert c.post("/v1/predict/churn-api", json={"records": rows[:2]}, headers={"X-API-Key": key}).status_code == 429
    for path in ("/api/me", "/api/workspaces/w/console/deployments"):
        assert c.get(path, headers={"Authorization": f"Bearer {key}"}).status_code == 401      # not a Hub token
    assert c.post("/v1/predict/other-deployment", json={"records": rows}, headers={"X-API-Key": key}).status_code == 403
    # an address allowlist
    r = c.post("/api/workspaces/w/console/deployments/churn-api/keys", json={"name": "office", "allowed_ips": ["203.0.113.0/24"]},
               headers=H)
    office = r.json()["key"]
    assert c.post("/v1/predict/churn-api", json={"records": rows}, headers={"X-API-Key": office}).status_code == 403
    remote = TestClient(_app(hub, monkeypatch, AC_HUB_REQUIRE_HTTPS="0"), client=REMOTE)
    assert remote.post("/v1/predict/churn-api", json={"records": rows}, headers={"X-API-Key": office}).status_code == 200
    assert c.post("/api/workspaces/w/console/deployments/churn-api/keys", json={"name": "x", "allowed_ips": ["not-an-ip"]},
                  headers=H).status_code == 422
    # revoked
    assert c.delete(f"/api/workspaces/w/console/deployments/churn-api/keys/{key_id}", headers=H).json()["revoked"] is True
    assert c.post("/v1/predict/churn-api", json={"records": rows[:1]}, headers={"X-API-Key": key}).status_code == 401
    assert "deployment_key.created" in c.get("/api/audit", params={"action": "deployment_key.created"}, headers=H).text


# ── 10. request limits ──────────────────────────────────────────────────────
def test_prediction_request_size_is_capped(hub, monkeypatch):
    c = TestClient(_app(hub, monkeypatch, AC_HUB_MAX_PREDICT_MB="0.001"))
    big = {"records": hub["rows"] * 40}
    assert c.post("/v1/predict/churn-api", json=big, headers=hub["H"]).status_code == 413
    assert c.post("/v1/predict/churn-api", json={"records": hub["rows"][:1]}, headers=hub["H"]).status_code == 200


# ── 6. encryption at rest ───────────────────────────────────────────────────
def test_artifacts_are_encrypted_at_rest(tmp_path, monkeypatch):
    from mlpilot.hub.storage import ArtifactStore, new_key
    old, new = new_key(), new_key()
    monkeypatch.setenv("AC_HUB_ENCRYPTION_KEY", old)
    store = ArtifactStore(str(tmp_path))
    secret = b"customer_id,income\nc1,123456\n"
    uri = store.put(secret, "ws", "datasets", "v1.parquet")
    on_disk = next(tmp_path.rglob("v1.parquet")).read_bytes()
    assert secret not in on_disk and on_disk.startswith(b"MLPENC1")
    assert store.get(uri) == secret
    monkeypatch.setenv("AC_HUB_ENCRYPTION_KEY", f"{new},{old}")          # rotation: new key first, old still opens
    rotated = ArtifactStore(str(tmp_path))
    assert rotated.get(uri) == secret
    uri2 = rotated.put(b"fresh", "ws", "datasets", "v2.parquet")
    monkeypatch.setenv("AC_HUB_ENCRYPTION_KEY", new)
    assert ArtifactStore(str(tmp_path)).get(uri2) == b"fresh"
    with pytest.raises(ValueError, match="key that isn't"):
        ArtifactStore(str(tmp_path)).get(uri)
    monkeypatch.delenv("AC_HUB_ENCRYPTION_KEY")
    with pytest.raises(ValueError, match="encrypted"):
        ArtifactStore(str(tmp_path)).get(uri2)
    p = next(tmp_path.rglob("v2.parquet"))
    data = bytearray(p.read_bytes()); data[-1] ^= 1; p.write_bytes(bytes(data))   # tampered
    monkeypatch.setenv("AC_HUB_ENCRYPTION_KEY", new)
    with pytest.raises(ValueError, match="integrity"):
        ArtifactStore(str(tmp_path)).get(uri2)
    with pytest.raises(ValueError, match="32 random bytes"):
        monkeypatch.setenv("AC_HUB_ENCRYPTION_KEY", "short")
        ArtifactStore(str(tmp_path))


# ── 7. browser sessions ─────────────────────────────────────────────────────
def _bearer(hub):
    return hub["H"]["Authorization"][7:]


def test_browser_sessions_use_an_httponly_cookie_with_csrf(hub, monkeypatch):
    c = TestClient(_app(hub, monkeypatch))
    r = c.post("/api/session", json={"token": _bearer(hub)})
    assert r.status_code == 200, r.text
    cookies = r.headers.get_list("set-cookie")
    sess = next(x for x in cookies if x.startswith("mlpilot_session="))
    assert "HttpOnly" in sess and "SameSite=strict" in sess.replace("Strict", "strict")
    assert _bearer(hub) not in r.text
    assert c.get("/api/me").status_code == 200                                         # the cookie signs in
    assert c.post("/api/workspaces", json={"name": "csrf-x"}).status_code == 403       # no CSRF header
    csrf = c.cookies.get("mlpilot_csrf")
    assert c.post("/api/workspaces", json={"name": "csrf-x"}, headers={"X-CSRF-Token": "wrong"}).status_code == 403
    assert c.post("/api/workspaces", json={"name": "csrf-x"},
                  headers={"X-CSRF-Token": csrf, "Origin": "https://evil.example"}).status_code == 403
    assert c.post("/api/workspaces", json={"name": "csrf-ok"}, headers={"X-CSRF-Token": csrf}).status_code == 201
    # the prediction endpoint works from the browser page with the cookie
    out = c.post("/v1/predict/churn-api", json={"records": hub["rows"]}, headers={"X-CSRF-Token": csrf})
    assert out.status_code == 200
    page = c.get("/v1/predict/churn-api", headers={"Accept": "text/html"})
    assert page.status_code == 200 and "_page.js" in page.text
    assert "sessionStorage" not in c.get("/v1/predict/_page.js").text
    assert c.delete("/api/session", headers={"X-CSRF-Token": csrf}).status_code == 200
    c.cookies.set("mlpilot_session", sess.split(";")[0].split("=", 1)[1])
    assert c.get("/api/me").status_code == 401                                         # signed out for good


def test_browser_sessions_time_out(hub, monkeypatch):
    import datetime as dt

    from mlpilot.hub import sessions
    c = TestClient(_app(hub, monkeypatch, AC_HUB_SESSION_IDLE_MINUTES="5"))
    assert c.post("/api/session", json={"token": _bearer(hub)}).status_code == 200
    assert c.get("/api/me").status_code == 200
    real = sessions.utcnow
    monkeypatch.setattr(sessions, "utcnow", lambda: real() + dt.timedelta(minutes=6))
    r = c.get("/api/me")
    assert r.status_code == 401 and "timed out" in r.json()["detail"]


# ── 12. second factor ───────────────────────────────────────────────────────
def test_totp_codes(monkeypatch):
    from mlpilot.hub.sessions import check_totp, new_totp_secret, totp
    secret = "GEZDGNBVGY3TQOJQGEZDGNBVGY3TQOJQ"          # RFC 6238 test key, SHA-1
    assert totp(secret, 59 // 30)[-6:] == "287082"
    s = new_totp_secret()
    now = 1_800_000_000
    code = totp(s, now // 30)
    step = check_totp(s, code, now=now)
    assert step == now // 30
    assert check_totp(s, code, last_step=step, now=now) is None            # no replays
    assert check_totp(s, "000000", now=now) is None or totp(s, now // 30) == "000000"


def test_approvals_need_a_second_factor_when_required(hub, monkeypatch):
    from types import SimpleNamespace

    from mlpilot.hub import sessions
    from mlpilot.hub.sessions import totp
    clock = {"t": 1_900_000_000.0}
    monkeypatch.setattr(sessions, "time", SimpleNamespace(time=lambda: clock["t"]))

    def tick():                                   # the next 30-second step, and its code
        clock["t"] += 30
        return totp(secret, int(clock["t"] // 30))
    c = TestClient(_app(hub, monkeypatch, AC_HUB_REQUIRE_MFA="1"))
    H = hub["H"]
    r = c.post("/api/workspaces/w/console/deployments", json={"model_name": "churn", "version": 1, "name": "churn-prod",
                                                               "environment": "production"}, headers=H)
    assert r.status_code == 403 and "second factor" in r.json()["detail"]
    setup = c.post("/api/me/mfa/setup", headers=H).json()
    secret = setup["secret"]
    assert setup["otpauth_uri"].startswith("otpauth://totp/")
    assert "totp_secret" not in c.get("/api/me", headers=H).json()
    code = totp(secret, int(clock["t"] // 30))
    assert c.post("/api/me/mfa/enable", json={"code": code}, headers=H).status_code == 200
    assert c.get("/api/me", headers=H).json()["mfa_enrolled"] is True
    r = c.post("/api/workspaces/w/console/deployments", json={"model_name": "churn", "version": 1, "name": "churn-prod",
                                                               "environment": "production"},
               headers={**H, "X-MFA-Code": code})                 # same code again: replay refused
    assert r.status_code == 401
    r = c.post("/api/workspaces/w/console/deployments", json={"model_name": "churn", "version": 1, "name": "churn-prod",
                                                               "environment": "production"},
               headers={**H, "X-MFA-Code": tick()})
    assert r.status_code != 403, r.text                                      # past the second-factor check
    # a browser session confirmed with a code carries the second factor
    b = TestClient(_app(hub, monkeypatch, AC_HUB_REQUIRE_MFA="1"))
    b.post("/api/session", json={"token": _bearer(hub)})
    csrf = b.cookies.get("mlpilot_csrf")
    assert b.get("/api/me").json()["mfa"] is False
    assert b.post("/api/session/mfa", json={"code": "123456"}, headers={"X-CSRF-Token": csrf}).status_code == 401
    assert b.post("/api/session/mfa", json={"code": tick()}, headers={"X-CSRF-Token": csrf}).status_code == 200
    assert b.get("/api/me").json()["mfa"] is True
    # remove it again so the other tests see a plain admin
    assert c.delete("/api/me/mfa", headers={**H, "X-MFA-Code": tick()}).status_code == 200


# ── 8. personal data ────────────────────────────────────────────────────────
def test_personal_data_is_found_masked_and_reported(hub, monkeypatch):
    from mlpilot.hub.privacy import scan, verhoeff_ok
    assert verhoeff_ok("234123412346") and not verhoeff_ok("234123412345")
    df = pl.DataFrame({"Application_ID": ["A1", "A2", "A3"], "aadhaar_no": ["2341 2341 2346", "2341-2341-2346", None],
                       "contact": ["+91 98765 43210", "9876543210", "09876543210"], "mail": ["a@b.in", "c@d.com", "e@f.org"],
                       "pan": ["ABCDE1234F", "PQRSX6789K", "LMNOP4321Z"], "income": [1.0, 2.0, 3.0],
                       "note": ["ok", "fine", "good"]})
    found = scan(df)
    assert set(found) == {"aadhaar_no", "contact", "mail", "pan"}, found
    assert found["aadhaar_no"]["kinds"] == ["aadhaar"] and "phone" in found["contact"]["kinds"]
    c, H = hub["c"], hub["H"]
    buf = io.BytesIO(); df.write_csv(buf)
    r = c.post("/api/workspaces/w/datasets", files={"file": ("kyc.csv", buf.getvalue(), "text/csv")}, data={"name": "kyc"}, headers=H)
    assert r.status_code == 201, r.text
    ds = r.json()["id"]
    # an admin sees everything; a viewer sees masked values
    full = c.get(f"/api/datasets/{ds}/preview", headers=H).json()
    assert full["rows"][0]["pan"] == "ABCDE1234F"
    sa = c.post("/api/service-accounts", json={"name": "viewer-bot"}, headers=H)
    assert sa.status_code == 201, sa.text
    assert c.put("/api/workspaces/w/members", json={"user": sa.json()["id"],
                                                    "role": "viewer"}, headers=H).status_code in (200, 201)
    VH = {"Authorization": f"Bearer {sa.json()['token']}"}
    masked = c.get(f"/api/datasets/{ds}/preview", headers=VH).json()
    assert masked["rows"][0]["pan"].startswith("<masked:") and masked["rows"][0]["income"] == 1.0
    assert set(masked["masked"]) == {"aadhaar_no", "contact", "mail", "pan"}
    rep = c.get("/api/workspaces/w/privacy", headers=H).json()
    assert "kyc" in rep["without_purpose"] and "kyc" in rep["without_retention"]
    r = c.put(f"/api/datasets/{ds}/privacy", json={"purpose": "Loan KYC checks", "lawful_basis": "consent", "retention_days": 365},
              headers=H)
    assert r.status_code == 200 and r.json()["retention_days"] == 365
    m = c.post(f"/api/datasets/{ds}/mask", headers=H)
    assert m.status_code == 201 and m.json()["personal_data"] == {} and m.json()["purpose"] == "Loan KYC checks"
    rows = c.get(f"/api/datasets/{m.json()['id']}/preview", headers=H).json()["rows"]
    assert rows[0]["pan"].startswith("<masked:") and rows[0]["pan"] == rows[0]["pan"]


# ── 11. audit sink and alerts ───────────────────────────────────────────────
def test_audit_entries_are_streamed_after_commit(hub, monkeypatch, tmp_path):
    from mlpilot.hub import audit_sink
    sink = tmp_path / "audit.jsonl"
    sent = []
    monkeypatch.setattr(audit_sink, "_post", lambda url, body, token=None: sent.append((url, body)))
    c = TestClient(_app(hub, monkeypatch, AC_HUB_AUDIT_SINK=sink.as_uri(), AC_HUB_ALERT_WEBHOOK="https://hooks.example/x"))
    assert c.post("/api/workspaces", json={"name": "audited"}, headers=hub["H"]).status_code == 201
    c.post("/api/workspaces/w/console/deployments/churn-api/keys", json={"name": "alerted"}, headers=hub["H"])
    audit_sink.SENDER.flush()
    lines = [json.loads(x) for x in sink.read_text().splitlines()]
    actions = [x["action"] for x in lines]
    assert "workspace.created" in actions and "deployment_key.created" in actions
    assert all(x["hash"] and x["prev_hash"] for x in lines)
    assert any("Deployment key created" in body["text"] for _, body in sent)
    assert not any("workspace.created" in body["text"] for _, body in sent)
    with pytest.raises(ValueError):
        _app(hub, monkeypatch, AC_HUB_AUDIT_SINK="http://insecure.example/x")
    monkeypatch.delenv("AC_HUB_AUDIT_SINK")
    monkeypatch.delenv("AC_HUB_ALERT_WEBHOOK")


# ── 15. secrets never leak into output ──────────────────────────────────────
def test_secrets_are_redacted():
    from mlpilot.hub.kernels import _redacted
    from mlpilot.redact import redact
    tok = "ach_" + "Z" * 43
    assert tok not in redact(f"token is {tok}") and "[redacted]" in redact("postgres://u:pw12345@h/db")
    assert redact("send 'Authorization: Bearer <token>'") == "send 'Authorization: Bearer <token>'"
    out = _redacted({"name": "stdout", "text": f"my token: {tok}\nother hunter2hunter2"}, ("hunter2hunter2",))
    assert tok not in out["text"] and "hunter2" not in out["text"]
    err = _redacted({"ename": "E", "evalue": "AKIAABCDEFGHIJKLMNOP", "traceback": [f"x = '{tok}'"]}, ())
    assert "AKIA" not in err["evalue"] and tok not in err["traceback"][0]


# ── 14. model-attack defences ───────────────────────────────────────────────
def test_predictions_give_away_little_and_flag_unusual_inputs(hub):
    from mlpilot.hub.console_api.serving import harden_output
    c, H, rows = hub["c"], hub["H"], hub["rows"]
    out = c.post("/v1/predict/churn-api", json={"records": rows}, headers=H).json()
    probs = out["probabilities"][0]
    assert all(len(str(v).split(".")[-1]) <= 3 for v in probs.values()), probs          # rounded by default
    odd = dict(rows[0], tenure=10_000, plan="platinum")
    out = c.post("/v1/predict/churn-api", json={"records": [odd]}, headers=H).json()
    reasons = {u["column"]: u["reason"] for u in out.get("unusual_inputs", [])}
    assert "plan" in reasons and "never saw" in reasons["plan"]
    p = {"probabilities": [{"0": 0.123456, "1": 0.876544}], "predictions": [1]}
    assert harden_output(dict(p), {"probabilities": "none"}).get("probabilities") is None
    assert harden_output(dict(p), {"probabilities": "full"})["probabilities"][0]["0"] == 0.123456
    assert harden_output(dict(p), {"decimals": 1})["probabilities"][0]["0"] == 0.1
