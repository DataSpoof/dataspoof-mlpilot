"""Ready-made industry solutions and the model-risk dossier."""

import polars as pl
import pytest

from mlpilot import solutions
from mlpilot.hub.dossier import fairness_by_group

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from mlpilot.hub.app import bootstrap_admin, create_app  # noqa: E402

FAST = {"time_budget": 8, "include": ["logistic_regression"], "robustness": False, "explain": False}


def test_catalogue_covers_four_industries_and_samples_have_the_promised_shape():
    cat = solutions.catalog()
    assert {s["industry"] for s in cat} == {"Finance", "Retail", "Healthcare", "Manufacturing"} and len(cat) == 10
    for s in cat:
        df = solutions.sample(s["id"], rows=600, seed=1)
        assert df.height == 600 and s["target"] in df.columns, s["id"]
        assert set(s["columns"]) <= set(df.columns), s["id"]
        assert all(c in df.columns for c in s["id_columns"])
        if s["task"] == "classification":
            share = (df[s["target"]] == s["positive"]).mean()
            assert 0.003 < share < 0.7, (s["id"], share)          # rare but present, never everything
    assert solutions.sample("loan_default", 300, seed=3).equals(solutions.sample("loan_default", 300, seed=3))
    with pytest.raises(KeyError):
        solutions.get("astrology")


def test_fairness_by_group_four_fifths_screen():
    df = pl.DataFrame({"Gender": ["F"] * 100 + ["M"] * 100,
                       "Defaulted": ["Yes"] * 40 + ["No"] * 60 + ["Yes"] * 10 + ["No"] * 90})
    out = fairness_by_group(df, "Defaulted", ["Gender"])
    g = {x["group"]: x for x in out[0]["groups"]}
    assert out[0]["positive_outcome"] == "Yes" and g["F"]["outcome_rate"] == 0.4 and g["M"]["ratio_to_best"] == 1.0
    assert g["F"]["ratio_to_best"] == round(0.6 / 0.9, 3) and out[0]["flag"]
    assert fairness_by_group(df, "Defaulted", ["Missing"]) == []


@pytest.fixture(scope="module")
def hub(tmp_path_factory):
    d = tmp_path_factory.mktemp("sol")
    url = f"sqlite:///{d}/hub.db"
    admin = bootstrap_admin(url)
    c = TestClient(create_app(database_url=url, artifact_root=str(d / "art")))
    c.headers["Authorization"] = f"Bearer {admin}"
    c.post("/api/workspaces", json={"name": "bank"})
    viewer = c.post("/api/service-accounts", json={"name": "viewer"}).json()
    c.put("/api/workspaces/bank/members", json={"user": viewer["id"], "role": "viewer"})
    return c, viewer["token"]


def test_install_a_solution_and_get_a_risk_dossier(hub):
    c, viewer = hub
    assert len(c.get("/api/solutions").json()) == 10
    assert c.post("/api/workspaces/bank/solutions/loan_default/install", json={"rows": 1500},
                  headers={"Authorization": f"Bearer {viewer}"}).status_code == 403
    assert c.post("/api/workspaces/bank/solutions/astrology/install", json={}).status_code == 404
    r = c.post("/api/workspaces/bank/solutions/loan_default/install", json={"rows": 1500})
    assert r.status_code == 201, r.text
    inst = r.json()
    assert inst["target"] == "Defaulted" and inst["rows"] == 1500 and inst["id_columns"] == ["Application_ID"]
    ds = c.get(f"/api/datasets/{inst['dataset_id']}").json()
    assert ds["source"].startswith("solution:loan_default")
    plan = c.post("/api/workspaces/bank/autopilot/plan", json={"text": "predict Defaulted", "dataset_id": inst["dataset_id"],
                                                               "overrides": FAST}).json()
    run = c.post("/api/workspaces/bank/autopilot/runs", json={"goal": plan["goal"], "dataset_id": inst["dataset_id"]}).json()
    import time
    for _ in range(240):
        done = c.get(f"/api/autopilot/runs/{run['id']}").json()
        if done["status"] in ("succeeded", "failed", "cancelled", "waiting_approval"):
            break
        time.sleep(0.5)
    assert done["status"] == "succeeded", done.get("error") or done["steps"]
    name, v = done["model_name"], done["model_version"]
    D = f"/api/workspaces/bank/models/{name}/versions/{v}/risk-dossier"
    j = c.get(f"{D}?format=json").json()
    assert j["model"]["target"] == "Defaulted" and j["data"]["name"] == "loan_default_sample"
    assert j["performance"]["test"] and j["performance"]["headline"]
    cols = {f["column"] for f in j["fairness"]}
    assert {"City", "State", "Age"} & cols                             # proxies found by name
    assert any("independent approval" in g for g in j["gaps"]) and "not a certification" in j["disclaimer"]
    picked = c.get(f"{D}?format=json&sensitive=Employment_Type").json()
    assert [f["column"] for f in picked["fairness"]] == ["Employment_Type"]
    h = c.get(D, headers={"Authorization": f"Bearer {viewer}"})
    assert h.status_code == 200 and b"Model-risk dossier" in h.content and b"<script" not in h.content
    assert "default-src 'none'" in h.headers["content-security-policy"]
    p = c.get(f"{D}?format=pdf")
    assert p.status_code == 200 and p.content[:5] == b"%PDF-"
    assert c.get(f"/api/workspaces/bank/models/{name}/versions/99/risk-dossier").status_code == 404
