"""Fuzzing the Hub's parsers: malformed uploads and prediction bodies must get a 4xx answer, never a 500.

A 500 means an input reached code that didn't expect it; that's where crashes, hangs and leaks live. The cases
are random but seeded (``MLPILOT_FUZZ_SEED``), and ``MLPILOT_FUZZ_CASES`` sets how many (CI runs more)."""

import gzip
import io
import json
import os
import random
import tarfile

import numpy as np
import polars as pl
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mlpilot.hub.app import bootstrap_admin, create_app  # noqa: E402

CASES = int(os.environ.get("MLPILOT_FUZZ_CASES", "40"))
SEED = int(os.environ.get("MLPILOT_FUZZ_SEED", "20261225"))


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    from mlpilot.automl import AutoML
    from mlpilot.hub.storage import tar_directory
    d = tmp_path_factory.mktemp("fuzzhub")
    url = f"sqlite:///{d}/hub.db"
    H = {"Authorization": f"Bearer {bootstrap_admin(url)}"}
    c = TestClient(create_app(database_url=url, artifact_root=str(d / "art")), raise_server_exceptions=False)
    assert c.post("/api/workspaces", json={"name": "fz"}, headers=H).status_code == 201
    rng = np.random.default_rng(0)
    df = pl.DataFrame({"x": rng.normal(size=300), "k": rng.choice(["a", "b"], 300), "y": rng.integers(0, 2, 300)})
    m = AutoML("y", time_budget=2, include=["logistic_regression"], cv=3, ensemble=False, verbose=False).fit(df)
    blob = tar_directory(m.save(d / "model"))
    assert c.post("/api/workspaces/fz/models/m/versions", files={"artifact": ("m.tar.gz", blob, "application/gzip")},
                  data={"metrics": "{}"}, headers=H).status_code == 201
    assert c.post("/api/workspaces/fz/console/deployments", json={"model_name": "m", "version": 1, "name": "fz-api",
                                                                   "environment": "dev"}, headers=H).status_code == 201
    return c, H, blob


def _junk(r: random.Random) -> bytes:
    kind = r.randrange(9)
    n = r.choice([0, 1, 7, 100, 4000])
    if kind == 0:
        return bytes(r.randrange(256) for _ in range(n))
    if kind == 1:                                   # CSV-ish with broken quoting, odd separators and encodings
        rows = [",".join(r.choice(['"', '""', "a,b", "\x00", "é", "1e999", "-", "NaN", "", "\ufeff", ";", "\t"])
                         for _ in range(r.randrange(1, 8))) for _ in range(r.randrange(1, 30))]
        return "\n".join(rows).encode(r.choice(["utf-8", "latin-1", "utf-16"]), errors="ignore")
    if kind == 2:                                   # a parquet / zip / xlsx magic number and then garbage
        return r.choice([b"PAR1", b"PK\x03\x04", b"\x1f\x8b", b"{\"", b"\xd0\xcf\x11\xe0"]) + bytes(r.randrange(256) for _ in range(n))
    if kind == 3:                                   # deeply nested JSON
        depth = r.randrange(10, 3000)
        return ("[" * depth + "]" * depth).encode()
    if kind == 4:                                   # a gzip bomb-ish stream (small on the wire, large unpacked)
        return gzip.compress(b"0" * r.choice([10_000, 2_000_000]))
    if kind == 5:                                   # a header with thousands of columns
        return (",".join(f"c{i}" for i in range(r.choice([100, 5000]))) + "\n").encode()
    if kind == 6:
        return b"a,b\n" + b"1,2\n" * r.randrange(1, 50) + b"3\n"           # ragged rows
    if kind == 7:
        return json.dumps([{"a": r.random(), "b": [1, {"c": None}]} for _ in range(r.randrange(1, 20))]).encode()
    return "\n".join("x" * r.choice([1, 10_000]) for _ in range(3)).encode()


def test_dataset_uploads_never_crash(hub):
    c, H, _ = hub
    r = random.Random(SEED)
    for i in range(CASES):
        name = r.choice(["f.csv", "f.tsv", "f.parquet", "f.json", "f.xlsx", "f.zip", "f.txt", "f", "../../etc/passwd",
                         "f.csv.gz", "имя.csv"])
        resp = c.post("/api/workspaces/fz/datasets", files={"file": (name, _junk(r), "application/octet-stream")},
                      data={"name": r.choice(["d", "x" * 300, "../x", "", "ok-name"])}, headers=H)
        assert resp.status_code < 500, (i, name, resp.status_code, resp.text[:300])


def _tar(members: dict) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path, data in members.items():
            info = tarfile.TarInfo(path)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_model_uploads_never_crash(hub):
    c, H, good = hub
    r = random.Random(SEED + 1)
    evil = [_tar({"../../escape.txt": b"x"}), _tar({"/abs.txt": b"x"}), _tar({"manifest.json": b"{not json"}),
            _tar({"manifest.json": b'{"model_sha256": "00"}', "model.joblib": b"\x80\x04K\x01."}), good[: len(good) // 2]]
    for i, blob in enumerate(evil + [_junk(r) for _ in range(CASES // 2)]):
        resp = c.post("/api/workspaces/fz/models/fuzz/versions", files={"artifact": ("m.tar.gz", blob, "application/gzip")},
                      data={"metrics": r.choice(["{}", "[", "null", json.dumps({"auc": "x"})])}, headers=H)
        assert resp.status_code < 500, (i, resp.status_code, resp.text[:300])


def _value(r: random.Random, depth=0):
    choices = [None, True, 0, -1, 2**63, 1e308, float("inf"), "", "x" * r.choice([1, 50_000]), "NaN", "١٢٣", "\x00",
               "1,234", "₹5,000"]
    if depth < 3:
        choices += [[_value(r, depth + 1)], {"k": _value(r, depth + 1)}]
    return r.choice(choices)


def test_prediction_bodies_never_crash(hub):
    c, H, _ = hub
    r = random.Random(SEED + 2)
    bodies = [b"", b"null", b"[]", b"{}", b'{"records": null}', b'{"records": {}}', b'{"records": [1, "a", null]}',
              b'{"records": [' + b'{"x": 1},' * 20_000 + b'{"x": 1}]}', b"[" * 5000 + b"]" * 5000, b"\xff\xfe",
              b'{"records": [{"x": NaN}]}']
    for _ in range(CASES):
        rec = {r.choice(["x", "k", "y", "", "x" * 500, "__proto__"]): _value(r) for _ in range(r.randrange(0, 5))}
        try:
            bodies.append(json.dumps({"records": [rec] * r.randrange(0, 3)}, allow_nan=True).encode())
        except (TypeError, ValueError):
            continue
    for i, body in enumerate(bodies):
        resp = c.post("/v1/predict/fz-api", content=body, headers={**H, "Content-Type": "application/json"})
        assert resp.status_code < 500 or resp.status_code in (503, 504), (i, body[:80], resp.status_code, resp.text[:300])


def test_auth_inputs_never_crash(hub):
    c, H, _ = hub
    r = random.Random(SEED + 3)
    for _ in range(CASES):
        junk = "".join(r.choice("ab_\x00é/.:; \"'") for _ in range(r.choice([0, 5, 300])))
        for headers in ({"Authorization": "Bearer " + junk}, {"Authorization": junk}, {"X-API-Key": "mlp_" + junk},
                        {"X-MFA-Code": junk, **H}, {"Cookie": "mlpilot_session=" + junk}):
            try:
                resp = c.get("/api/me", headers=headers)
            except Exception as exc:  # noqa: BLE001 - the client itself refuses some header values
                assert "header" in str(exc).lower() or isinstance(exc, (ValueError, UnicodeError)), exc
                continue
            assert resp.status_code < 500, (headers, resp.status_code, resp.text[:200])
        resp = c.post("/api/session", json={"token": junk or "x" * 10})
        assert resp.status_code < 500
