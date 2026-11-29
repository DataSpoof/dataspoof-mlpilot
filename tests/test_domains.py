"""Domain intelligence: the 25 industry packs, detection, column mapping, KPIs, business rules,
feature recipes, use cases, glossary, the safe formula language, pack layering and the
orchestration integration."""

import datetime as dt
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mlpilot import domains as D
from mlpilot.domains.expr import FormulaError, evaluate, names_in, row_mask

ROOT = Path(__file__).resolve().parent.parent
DOMAINS = D.list_domains()["domain"].to_list()


def _frame(pack, n=60, seed=1, names="canonical"):
    rng = np.random.default_rng(seed)
    cols = {}
    for c, s in pack.concepts.items():
        s = s or {}
        if names == "synonym" and not s.get("key"):
            continue
        name = c if names == "canonical" else (s.get("synonyms") or [c])[min(1, len(s.get("synonyms") or [c]) - 1)]
        t = s.get("type", "numeric")
        cols[name] = (rng.uniform(1, 100, n) if t == "numeric" else [f"{c}{i % 6}" for i in range(n)]
                      if t in ("id", "category", "text") else
                      [dt.datetime(2025, 1, 1) + dt.timedelta(days=int(d)) for d in rng.integers(0, 300, n)]
                      if t == "date" else rng.integers(0, 2, n).astype(bool))
    return pl.DataFrame(cols)


def test_there_are_25_valid_packs_and_a_shared_glossary():
    assert len(DOMAINS) == 25
    for name in DOMAINS + ["general"]:
        assert D.validate_pack(D.load_domain(name)) == [], name
    general = D.load_domain("general")
    assert not general.detectable and len(general.glossary) >= 100
    totals = D.list_domains()
    assert int(totals["terms"].sum()) >= 600 and int(totals["kpis"].sum()) >= 200
    deep = totals.filter(pl.col("domain").is_in(["retail", "banking", "manufacturing", "transportation", "healthcare"]))
    assert deep["terms"].min() >= 40 and deep["kpis"].min() >= 10      # the phase-1 domains are deep
    assert set(D.SECTIONS) >= {"fundamentals", "kpis", "risk_compliance", "advanced"}


@pytest.mark.parametrize("name", DOMAINS)
def test_every_kpi_rule_and_recipe_executes(name):
    pack = D.load_domain(name)
    df = _frame(pack)
    kpis = D.compute_kpis(df, pack)
    assert kpis.filter(pl.col("status") != "ok").height == 0, kpis.filter(pl.col("status") != "ok").to_dicts()
    rules = D.check_rules(df, pack)
    assert rules.filter(pl.col("status") != "ok").height == 0, rules.filter(pl.col("status") != "ok").to_dicts()
    report = []
    D.add_domain_features(df, pack, report=report)
    assert all(r["status"] == "ok" for r in report), report


@pytest.mark.parametrize("name", DOMAINS)
def test_detection_from_synonym_column_names(name):
    top = D.detect_domain(_frame(D.load_domain(name), names="synonym"))
    assert top and top[0].domain == name, [(t.domain, t.confidence) for t in top[:3]]


def test_retail_end_to_end_mapping_kpis_rules_features_report():
    rng = np.random.default_rng(0)
    n = 300
    df = pl.DataFrame({"InvoiceNo": [f"I{i // 3}" for i in range(n)], "StockCode": rng.choice(["A", "B", "C"], n).tolist(),
                       "Qty": [-1, -1, -1] + rng.integers(1, 5, n - 3).tolist(),
                       "UnitPrice": rng.uniform(2, 20, n).round(2).tolist(), "CustomerID": [f"C{i % 40}" for i in range(n)],
                       "InvoiceDate": [dt.datetime(2026, 1, 1) + dt.timedelta(days=i % 90) for i in range(n)],
                       "Sales": [f"${v:,.2f}" for v in rng.uniform(5, 50, n)]})       # currency stored as text
    m = D.map_columns(df, "ecommerce")                                                    # alias
    assert m.columns["order_id"] == "InvoiceNo" and m.columns["revenue"] == "Sales" and m.columns["quantity"] == "Qty"
    assert not m.needs_confirmation
    rep = D.analyze(df)
    assert rep.domain == "retail" and rep.confidence > 0.6
    k = {r["kpi"]: r for r in rep.kpis.to_dicts()}
    assert k["orders"]["value"] == 100 and k["customers"]["value"] == 40 and k["average_order_value"]["status"] == "ok"
    assert k["gross_margin_pct"]["status"].startswith("needs cost")                       # honest about what's missing
    assert k["repeat_customer_rate"]["value"] == pytest.approx(1.0)
    assert rep.violations.filter(pl.col("rule") == "quantity_not_negative")["violations"].to_list() == [3]
    assert rep.use_cases.filter(pl.col("use_case") == "demand_forecasting")["feasible"].to_list() == [True]
    md = rep.to_markdown()
    assert md.startswith("# Retail and E-commerce analysis") and "| Average order value (AOV) |" in md
    assert "Retail and E-commerce" in rep.summary()
    feats = D.add_domain_features(df, "retail")
    assert {"rfm_recency_days", "rfm_frequency", "sku_rolling_demand_mean_7", "order_date_year"} <= set(feats.columns)
    # rolling features use past values only: the first row of each SKU has no history
    first = feats.with_row_index().sort("StockCode", "InvoiceDate").group_by("StockCode", maintain_order=True).first()
    assert first["sku_rolling_demand_mean_7"].null_count() == first.height


def test_low_confidence_matches_ask_for_confirmation():
    df = pl.DataFrame({"order_ref": ["a", "b"], "amount_txt": ["x", "y"], "qty": [1, 2]})
    m = D.map_columns(df, "retail")
    assert "revenue" in m.needs_confirmation                     # "amount" matched but the column isn't numeric
    fixed = m.confirm({"order_id": "order_ref"}, drop=["revenue"])
    assert fixed.columns["order_id"] == "order_ref" and "revenue" not in fixed.columns and not fixed.needs_confirmation


def test_formula_language_is_safe_and_correct():
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 2.0, 2.0], "c": ["x", "y", "x"]})
    cols = {"x": "a", "y": "b", "k": "c"}
    assert evaluate("sum(x) / sum(y)", df, cols) == pytest.approx(1.0)
    assert evaluate("share(per(k, n_unique(x)) > 1)", df, cols) == pytest.approx(0.5)
    assert evaluate("quantile(x, 0.5)", df, cols) == 2.0
    assert row_mask("x >= 2 and y == 2", df, cols).to_list() == [False, True, True]
    assert names_in("sum(revenue * quantity) / n_unique(order_id)") == {"revenue", "quantity", "order_id"}
    for evil in ("__import__('os').system('echo hi')", "x.__class__", "[x for x in y]", "lambda: 1", "open('f')",
                 "sum(x, y, z)", "x if y else 1"):
        with pytest.raises(FormulaError):
            evaluate(evil, df, cols)
    with pytest.raises(FormulaError, match="not mapped"):
        evaluate("sum(missing)", df, cols)
    with pytest.raises(FormulaError, match="not an aggregate"):
        evaluate("x + 1", df, cols)


def test_company_packs_extend_and_override(tmp_path, monkeypatch):
    (tmp_path / "acme_retail.yaml").write_text("""
name: acme_retail
title: ACME retail
extends: retail
version: "2.0"
kpis:
  - {name: average_order_value, title: "AOV (ACME: net of discount)", formula: "(sum(revenue) - sum(discount)) / n_unique(order_id)"}
  - {name: big_baskets, title: Share of big orders, formula: "share(per(order_id, sum(quantity)) >= 10)", unit: ratio}
""", encoding="utf-8")
    monkeypatch.setenv("MLPILOT_DOMAIN_PATH", str(tmp_path))
    acme = D.load_domain("acme_retail")
    assert acme.version == "2.0" and acme.concepts == D.load_domain("retail").concepts
    assert acme.kpi("average_order_value")["title"].startswith("AOV (ACME") and acme.kpi("big_baskets")
    assert len(acme.kpis) == len(D.load_domain("retail").kpis) + 1 and D.validate_pack(acme) == []
    reg = D.register_domain({"name": "lab", "title": "Lab", "concepts": {"sample": {"key": True, "type": "id"}},
                             "kpis": [{"name": "samples", "formula": "n_unique(sample)"}]})
    assert reg.name == "lab" and "lab" in D.list_domains()["domain"].to_list()
    bad = D.DomainPack.from_dict({"name": "bad", "title": "Bad", "kpis": [{"name": "k", "formula": "sum(nope)"}],
                                  "glossary": [{"term": "T", "section": "nowhere", "definition": "d", "oops": 1}]})
    problems = " ".join(D.validate_pack(bad))
    assert "unknown concepts ['nope']" in problems and "section must be" in problems and "unknown keys" in problems


def test_glossary_define_and_search():
    hit = D.define("RevPAR")
    assert hit and hit[0]["domain"] == "hospitality" and "available room" in hit[0]["full_form"].lower()
    assert D.define("Overall equipment effectiveness")[0]["term"] == "OEE"           # by full form
    assert D.define("ROC-AUC")[0]["domain"] == "general"
    g = D.glossary("banking", section="risk_compliance")
    assert g.height >= 5 and set(g["section"]) == {"risk_compliance"}
    assert D.search_terms("stock", "retail")["term"].to_list()[0].lower().startswith("stock")
    assert D.glossary().height >= 700


def test_orchestration_domain_step_and_gate(tmp_path):
    from mlpilot import orchestration as orc
    rng = np.random.default_rng(0)
    n = 200
    df = pl.DataFrame({"customerID": [f"C{i}" for i in range(n)], "tenure": rng.integers(0, 72, n),
                       "MonthlyCharges": rng.uniform(20, 110, n), "TotalCharges": rng.uniform(10, 50, n),
                       "Churn": rng.integers(0, 2, n)})
    g = orc.goal_from_text("Predict Churn for our telecom subscribers; don't deploy", use_llm=False, time_budget=5,
                           include=["logistic_regression"], robustness=False, explain=False, monitor=False)
    assert g.domain == "telecom" and "domain_analysis" in orc.plan(g).describe()
    res = orc.run(g, tmp_path / "ok", data=df)
    out = res.step("domain_analysis")["summary"]
    assert res.status == "succeeded" and out["domain"] == "telecom" and "churn_rate" in out["kpis"]
    assert (tmp_path / "ok" / "artifacts" / "domain_report.md").exists()
    # a high-severity rule broken on too many rows stops the run before training
    bad = df.with_columns(pl.lit(-5.0).alias("MonthlyCharges"))
    gated = orc.run(orc.Goal.from_dict({**g.to_dict(), "max_rule_violations": 0.1}), tmp_path / "gated", data=bad)
    assert gated.status == "failed" and gated.failed_step == "domain_analysis"
    assert gated.step("automl")["status"] != "done"
    with pytest.raises(orc.GoalError, match="unknown domain"):
        orc.Goal.from_dict({**g.to_dict(), "domain": "smell"}).validate()


def test_cli_domain_commands(tmp_path):
    rng = np.random.default_rng(0)
    pl.DataFrame({"customerID": [f"C{i}" for i in range(50)], "tenure": rng.integers(0, 72, 50),
                  "MonthlyCharges": rng.uniform(20, 110, 50), "Churn": rng.integers(0, 2, 50)}).write_csv(tmp_path / "t.csv")
    run = lambda *a: subprocess.run([sys.executable, "-m", "mlpilot.deploy", *a], capture_output=True, text=True,  # noqa: E731
                                    encoding="utf-8", cwd=ROOT)
    out = run("domain-report", str(tmp_path / "t.csv"), "--out", str(tmp_path / "r.md"))
    assert out.returncode == 0 and "Telecommunications" in out.stdout and (tmp_path / "r.md").exists()
    out = run("define", "NPA")
    assert out.returncode == 0 and "Non-performing asset" in out.stdout
    assert run("define", "zzzz-no-such-term").returncode == 1
    assert "retail" in run("domains").stdout
    assert subprocess.run([sys.executable, str(ROOT / "scripts" / "normalize_domain_packs.py"), "--check"],
                          capture_output=True, text=True).returncode == 0
