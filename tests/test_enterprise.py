"""Enterprise operations: schema upgrades, several Hub servers, production profile, backup/restore."""

import os
import sqlite3
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mlpilot.hub.app import bootstrap_admin, create_app  # noqa: E402


def _hub(tmp_path, name="hub"):
    url = f"sqlite:///{tmp_path / (name + '.db')}"
    app = create_app(database_url=url, artifact_root=str(tmp_path / f"{name}-art"))
    return app, url


def _client(app, token=None):
    c = TestClient(app)
    if token:
        c.headers["Authorization"] = f"Bearer {token}"
    return c


# ── schema upgrades ─────────────────────────────────────────────────────────
def test_schema_upgrades_are_recorded_backed_up_and_never_run_on_a_newer_database(tmp_path):
    from mlpilot.hub import migrations
    from mlpilot.hub.db import init_db, make_engine
    url = f"sqlite:///{tmp_path / 'hub.db'}"
    init_db(url)
    engine = make_engine(url)
    assert migrations.current(engine) == migrations.LATEST and not migrations.pending(engine)
    # an install from before versioned upgrades: no record, a column missing, a user in it
    c = sqlite3.connect(tmp_path / "hub.db")
    c.execute("DROP TABLE schema_migrations")
    c.execute("ALTER TABLE users DROP COLUMN active")
    c.execute("INSERT INTO users (id, subject, is_admin, is_service, created_at) VALUES ('u1', 'local:a', 0, 0, '2026-01-01')")
    c.commit()
    c.close()
    assert len(migrations.pending(make_engine(url))) == migrations.LATEST
    with pytest.raises(RuntimeError, match="mlpilot hub migrate"):
        init_db(url, migrate=False)                    # several servers: upgrade once, explicitly
    init_db(url)
    assert (tmp_path / "hub.db.pre-v1.bak").is_file()  # copied before upgrading
    c = sqlite3.connect(tmp_path / "hub.db")
    assert c.execute("SELECT active FROM users").fetchall() == [(1,)]
    c.execute("INSERT INTO schema_migrations VALUES (999, 'from the future', 'x')")
    c.commit()
    c.close()
    with pytest.raises(RuntimeError, match="newer MLPilot"):
        init_db(url)


def test_migrate_command_reports_status(tmp_path, monkeypatch, capsys):
    from mlpilot.deploy.cli import main
    monkeypatch.setenv("AC_HUB_DATABASE_URL", f"sqlite:///{tmp_path / 'hub.db'}")
    assert main(["hub", "migrate"]) == 0
    assert main(["hub", "migrate", "--status"]) == 0
    out = capsys.readouterr().out
    assert "applied: v1, v2" in out and "schema v2" in out


# ── several Hub servers ─────────────────────────────────────────────────────
def test_one_server_holds_the_scheduler_lease_and_another_takes_over(tmp_path):
    from mlpilot.hub.cluster import acquire_lease, lease_holder, release_lease
    from mlpilot.hub.db import init_db
    S = init_db(f"sqlite:///{tmp_path / 'hub.db'}")
    assert acquire_lease(S, "scheduler", "server-a", ttl=60)
    assert not acquire_lease(S, "scheduler", "server-b", ttl=60)      # a is alive: b stands by
    assert acquire_lease(S, "scheduler", "server-a", ttl=60)          # a renews
    assert lease_holder(S, "scheduler")["holder"] == "server-a"
    assert acquire_lease(S, "other-job", "server-b", ttl=60)          # leases are per job
    release_lease(S, "scheduler", "server-a")                         # a stops
    assert acquire_lease(S, "scheduler", "server-b", ttl=0.01)
    import time
    time.sleep(0.05)                                                  # b's lease runs out without renewal
    assert acquire_lease(S, "scheduler", "server-a", ttl=60)


def test_a_lockout_on_one_server_applies_on_all_of_them(tmp_path, monkeypatch):
    monkeypatch.setenv("AC_HUB_REPLICAS", "2")
    monkeypatch.setenv("AC_HUB_LOCKOUT", "3/300/900")
    url = f"sqlite:///{tmp_path / 'shared.db'}"
    a = create_app(database_url=url, artifact_root=str(tmp_path / "art"))
    b = create_app(database_url=url, artifact_root=str(tmp_path / "art"))
    ca, cb = TestClient(a), TestClient(b)
    for _ in range(3):
        assert ca.get("/api/me", headers={"Authorization": "Bearer ach_wrong"}).status_code == 401
    assert ca.get("/api/me").status_code == 429
    assert cb.get("/api/me").status_code == 429                       # the other server refuses the address too


def test_rate_limits_are_split_between_replicas(monkeypatch):
    from mlpilot.hub.cluster import per_server
    monkeypatch.setenv("AC_HUB_REPLICAS", "3")
    assert per_server("600/minute") == "200/minute"
    monkeypatch.setenv("AC_HUB_REPLICAS", "1")
    assert per_server("600/minute") == "600/minute"


def test_liveness_and_readiness_probes(tmp_path):
    app, _ = _hub(tmp_path)
    c = TestClient(app, base_url="http://10.0.0.9")                 # a load balancer probes over plain HTTP
    assert c.get("/livez").json()["status"] == "ok"
    r = c.get("/readyz")
    assert r.status_code == 200 and r.json()["checks"] == {"database": "ok", "artifacts": "ok"}


# ── production profile ──────────────────────────────────────────────────────
def test_production_profile_refuses_to_start_without_the_controls(tmp_path, monkeypatch):
    for k in ("AC_HUB_REQUIRE_MFA", "AC_HUB_REQUIRE_HTTPS", "AC_HUB_KERNEL_ISOLATION", "AC_HUB_ENCRYPTION_KEY", "AC_HUB_AUDIT_SINK"):
        monkeypatch.setenv(k, "x")          # recorded, so the profile's defaults are undone after the test
        monkeypatch.delenv(k)
    monkeypatch.setenv("AC_HUB_PROFILE", "production")
    with pytest.raises(RuntimeError) as e:
        create_app(database_url=f"sqlite:///{tmp_path / 'p.db'}", artifact_root=str(tmp_path / "art"))
    msg = str(e.value)
    assert "database" in msg and "encryption_at_rest" in msg and "audit_copy" in msg
    assert "second_factor" not in msg and "https" not in msg          # the profile turned these on itself
    assert os.environ["AC_HUB_REQUIRE_MFA"] == "1"


# ── backup and restore ──────────────────────────────────────────────────────
def test_hub_backup_and_restore_round_trip(tmp_path):
    from mlpilot.hub.ops import hub_backup, hub_restore
    app, url = _hub(tmp_path)
    token = bootstrap_admin(url)
    c = _client(app, token)
    assert c.post("/api/workspaces", json={"name": "finance"}).status_code in (200, 201)
    m = hub_backup(url, str(tmp_path / "hub-art"), tmp_path / "backups")
    # disaster recovery onto a new database and artifact folder
    dest_url = f"sqlite:///{tmp_path / 'restored.db'}"
    done = hub_restore(m.path, dest_url, str(tmp_path / "restored-art"))
    assert done["database"] >= 1
    app2 = create_app(database_url=dest_url, artifact_root=str(tmp_path / "restored-art"))
    names = [w["name"] for w in _client(app2, token).get("/api/workspaces").json()]
    assert "finance" in names
    # a tampered backup restores nothing
    archive = next(Path(m.path).glob("database*"))
    archive.write_bytes(archive.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="checksum"):
        hub_restore(m.path, f"sqlite:///{tmp_path / 'again.db'}", str(tmp_path / "again-art"))


# ── licences and usage metering ─────────────────────────────────────────────
@pytest.fixture
def signing_key(tmp_path, monkeypatch):
    from mlpilot.hub import licensing
    pub = licensing.keygen(tmp_path / "test-signing.pem")
    monkeypatch.setattr(licensing, "PUBLIC_KEYS", (pub,))
    return (tmp_path / "test-signing.pem").read_bytes()


def test_licences_are_signed_and_any_change_is_detected(signing_key):
    import datetime as dt

    from mlpilot.hub import licensing
    text = licensing.issue(signing_key, customer="Acme Finance", plan="business", users=25, models=15)
    p = licensing.verify(text)
    assert p["customer"] == "Acme Finance" and p["users"] == 25
    body, sig = text.split("\n")[1].split(".")
    import base64
    import json
    forged = json.loads(base64.urlsafe_b64decode(body + "=="))
    forged["users"] = 10_000
    fake = licensing._b64(json.dumps(forged, separators=(",", ":"), sort_keys=True).encode())
    with pytest.raises(licensing.LicenseError, match="signature"):
        licensing.verify(f"{licensing.BEGIN}\n{fake}.{sig}\n{licensing.END}")
    with pytest.raises(licensing.LicenseError):
        licensing.verify("not a licence")
    # expiry: active, then 30 days' grace, then expired (limits lapse)
    exp = dt.date.fromisoformat(p["expires"])
    assert licensing.state(p, exp)["status"] == "active"
    assert licensing.state(p, exp + dt.timedelta(days=10))["status"] == "grace"
    late = licensing.state(p, exp + dt.timedelta(days=31))
    assert late["status"] == "expired" and late["users"] is None


def test_hub_meters_usage_against_the_licence_and_can_enforce_it(tmp_path, signing_key, monkeypatch):
    from mlpilot.hub import licensing
    app, url = _hub(tmp_path)
    token = bootstrap_admin(url)
    c = _client(app, token)
    st = c.get("/api/admin/license").json()
    assert st["license"]["plan"] == "community" and st["usage"]["users"] == 1
    text = licensing.issue(signing_key, customer="Acme", plan="starter", users=2, models=3)
    r = c.put("/api/admin/license", json={"text": text})
    assert r.status_code == 200 and r.json()["plan"] == "starter"
    assert c.put("/api/admin/license", json={"text": text.replace("A", "B", 3)}).status_code == 422
    c.post("/api/workspaces", json={"name": "ops"})
    for who in ("a@x.in", "b@x.in"):                       # soft limit: a third named user is allowed, flagged
        assert c.put("/api/workspaces/ops/members", json={"user": who, "role": "viewer"}).status_code == 200
    st = c.get("/api/admin/license").json()
    assert st["over"] and st["over"][0]["metric"] == "users"
    rep = c.get("/api/admin/usage-report").json()
    assert rep["license"]["customer"] == "Acme" and rep["peaks"]["users"] == 3 and len(rep["sha256"]) == 64
    assert c.get("/api/admin/usage-report", params={"format": "csv"}).text.startswith("# MLPilot usage report")
    audit = c.get("/api/audit").json()
    assert any(e["action"] == "license.limit_exceeded" for e in audit)
    monkeypatch.setenv("AC_HUB_LICENSE_ENFORCE", "1")      # hard limit: refused
    r = c.put("/api/workspaces/ops/members", json={"user": "c@x.in", "role": "viewer"})
    assert r.status_code == 403 and "support@dataspoof.in" in r.json()["detail"]


# ── custom roles ────────────────────────────────────────────────────────────
def test_a_custom_role_takes_permissions_away_from_its_base_role(tmp_path):
    import io

    import polars as pl
    app, url = _hub(tmp_path)
    admin = _client(app, bootstrap_admin(url))
    admin.post("/api/workspaces", json={"name": "risk"})
    r = admin.put("/api/admin/roles/analyst", json={"name": "analyst", "base": "data_scientist",
                                                    "deny": ["data.export", "data.view_personal"]})
    assert r.status_code == 200 and "data.export" not in r.json()["permissions"] and "models.train" in r.json()["permissions"]
    assert admin.put("/api/admin/roles/bad", json={"name": "bad", "base": "viewer", "allow": ["fly"]}).status_code == 422
    assert admin.put("/api/workspaces/risk/members", json={"user": "ana@x.in", "role": "nope"}).status_code == 422
    sa = admin.post("/api/service-accounts", json={"name": "ana-bot"}).json()
    assert admin.put("/api/workspaces/risk/members", json={"user": sa["id"], "role": "analyst"}).status_code == 200
    ana = _client(app, sa["token"])
    df = pl.DataFrame({"id": [1, 2, 3], "phone": ["9876543210", "9123456780", "9988776655"], "amount": [10, 20, 30]})
    buf = io.BytesIO()
    df.write_csv(buf)
    up = ana.post("/api/workspaces/risk/datasets", files={"file": ("loans.csv", buf.getvalue(), "text/csv")})
    assert up.status_code == 201                                     # data scientists upload: still allowed
    assert ana.get(f"/api/datasets/{up.json()['id']}/download").status_code == 403    # export: taken away
    assert admin.get(f"/api/datasets/{up.json()['id']}/download").status_code == 200
    assert admin.delete("/api/admin/roles/analyst").status_code == 409                # still in use


# ── directory sync (SCIM 2.0) ───────────────────────────────────────────────
def test_scim_provisions_users_and_groups_into_workspace_roles(tmp_path):
    app, url = _hub(tmp_path)
    admin = _client(app, bootstrap_admin(url))
    admin.post("/api/workspaces", json={"name": "finance"})
    plain = admin.post("/api/tokens", json={"name": "not-scim"}).json()["token"]
    assert _client(app, plain).get("/scim/v2/Users").status_code == 403       # needs a scim-scoped token
    scim_tok = admin.post("/api/tokens", json={"name": "entra", "scopes": ["scim"]}).json()["token"]
    idp = _client(app, scim_tok)
    assert idp.get("/api/workspaces").status_code == 403                      # and it can do nothing else
    assert idp.get("/scim/v2/ServiceProviderConfig").json()["patch"]["supported"] is True
    r = idp.post("/scim/v2/Users", json={"schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"], "userName": "priya@acme.in",
                                        "name": {"givenName": "Priya", "familyName": "Rao"}, "externalId": "e-1", "active": True,
                                        "emails": [{"value": "priya@acme.in", "primary": True}]})
    assert r.status_code == 201 and r.headers["content-type"].startswith("application/scim+json")
    uid = r.json()["id"]
    assert idp.post("/scim/v2/Users", json={"userName": "priya@acme.in"}).json()["scimType"] == "uniqueness"
    found = idp.get("/scim/v2/Users", params={"filter": 'userName eq "priya@acme.in"'}).json()
    assert found["totalResults"] == 1 and found["Resources"][0]["name"]["givenName"] == "Priya"
    # group -> workspace role through a mapping
    assert admin.put("/api/admin/group-mappings", json={"group": "Finance Analysts", "workspace": "finance",
                                                        "role": "data_scientist"}).status_code == 200
    g = idp.post("/scim/v2/Groups", json={"displayName": "Finance Analysts", "members": [{"value": uid}]})
    assert g.status_code == 201
    members = admin.get("/api/workspaces/finance/members").json()
    assert [(m["user"], m["role"]) for m in members if m["user_id"] == uid] == [("priya@acme.in", "data_scientist")]
    # Azure-style removal from the group: the SCIM-granted role goes
    gid = g.json()["id"]
    idp.patch(f"/scim/v2/Groups/{gid}", json={"schemas": ["urn:ietf:params:scim:api:messages:2.0:PatchOp"],
                                              "Operations": [{"op": "Remove", "path": f'members[value eq "{uid}"]'}]})
    members = admin.get("/api/workspaces/finance/members").json()
    assert not any(m["user_id"] == uid for m in members)
    # Azure sends "False" as a string: deactivation blocks the account and revokes its tokens
    from mlpilot.hub.db import User
    from mlpilot.hub.security import create_token
    with app.state.Session() as s:
        me_tok = create_token(s, s.get(User, uid), "priya-laptop", 1)
        s.commit()
    assert _client(app, me_tok).get("/api/me").status_code == 200
    idp.patch(f"/scim/v2/Users/{uid}", json={"Operations": [{"op": "Replace", "path": "active", "value": "False"}]})
    assert _client(app, me_tok).get("/api/me").status_code == 401
    assert idp.get(f"/scim/v2/Users/{uid}").json()["active"] is False
    assert idp.get("/scim/v2/Users", params={"filter": 'title co "x"'}).status_code == 400


# ── on a real PostgreSQL (CI's "postgres" job; locally: AC_TEST_POSTGRES_URL=postgresql+psycopg://...) ─────────
PG = os.environ.get("AC_TEST_POSTGRES_URL")


@pytest.fixture()
def pg_url():
    if not PG:
        pytest.skip("set AC_TEST_POSTGRES_URL to run the PostgreSQL tests")
    from sqlalchemy import create_engine, text
    eng = create_engine(PG)
    with eng.begin() as c:                                            # a fresh database for each test
        c.execute(text("DROP SCHEMA public CASCADE"))
        c.execute(text("CREATE SCHEMA public"))
    eng.dispose()
    return PG


def test_postgres_migrations_run_once_even_when_servers_start_together(pg_url):
    import threading

    from mlpilot.hub import migrations
    from mlpilot.hub.db import init_db
    errors = []

    def start():
        try:
            init_db(pg_url)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    threads = [threading.Thread(target=start) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    from sqlalchemy import create_engine, text
    eng = create_engine(pg_url)
    assert migrations.current(eng) == migrations.LATEST and not migrations.pending(eng)
    with eng.connect() as c:
        rows = c.execute(text("SELECT version, count(*) FROM schema_migrations GROUP BY version")).all()
        assert all(n == 1 for _, n in rows)                           # the advisory lock serialised them
        typ = c.execute(text("SELECT character_maximum_length FROM information_schema.columns "
                             "WHERE table_name='memberships' AND column_name='role'")).scalar()
        assert typ == 40                                              # custom role names fit
    eng.dispose()


def test_postgres_leases_lockout_and_hub_across_two_servers(pg_url, monkeypatch, tmp_path):
    from mlpilot.hub.cluster import acquire_lease
    from mlpilot.hub.db import init_db
    S = init_db(pg_url)
    assert acquire_lease(S, "scheduler", "a", ttl=60) and not acquire_lease(S, "scheduler", "b", ttl=60)
    monkeypatch.setenv("AC_HUB_REPLICAS", "2")
    monkeypatch.setenv("AC_HUB_LOCKOUT", "3/300/900")
    a = TestClient(create_app(database_url=pg_url, artifact_root=str(tmp_path / "art")))
    b = TestClient(create_app(database_url=pg_url, artifact_root=str(tmp_path / "art")))
    assert b.get("/readyz").json()["status"] == "ok"
    for _ in range(3):
        a.get("/api/me", headers={"Authorization": "Bearer ach_wrong"})
    import time
    time.sleep(2.1)                       # each server re-reads lockouts at most every 2 s (b just answered /readyz)
    assert b.get("/api/me").status_code == 429


def test_postgres_backup_and_restore(pg_url, tmp_path):
    import shutil
    if not shutil.which("pg_dump") or not shutil.which("pg_restore"):
        pytest.skip("pg_dump / pg_restore aren't installed (postgresql-client)")
    from mlpilot.hub.ops import hub_backup, hub_restore
    app = create_app(database_url=pg_url, artifact_root=str(tmp_path / "art"))
    token = bootstrap_admin(pg_url)
    c = TestClient(app)
    c.headers["Authorization"] = f"Bearer {token}"
    assert c.post("/api/workspaces", json={"name": "finance"}).status_code in (200, 201)
    m = hub_backup(pg_url, str(tmp_path / "art"), tmp_path / "backups")
    assert c.post("/api/workspaces", json={"name": "after-backup"}).status_code in (200, 201)
    hub_restore(m.path, pg_url, str(tmp_path / "art2"), overwrite=True)          # back to the backup's state
    names = {w["name"] for w in TestClient(create_app(database_url=pg_url, artifact_root=str(tmp_path / "art2")),
                                           headers={"Authorization": f"Bearer {token}"}).get("/api/workspaces").json()}
    assert "finance" in names and "after-backup" not in names
