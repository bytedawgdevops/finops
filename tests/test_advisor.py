"""Step 14: model and budget advice. Offline tests on the seeded synthetic store."""

import duckdb
import pytest

from finops import tools as t
from finops.agent import TOOL_NAMES

TODAY = "2026-12-18"  # catalog prices are as of this date in the synthetic data


def rec(app, **kw):
    return t.recommend_model(app, today=TODAY, **kw)


# A cheaper model that passes the app's eval is recommended, with the saving it brings
def test_cheaper_passing_model_is_recommended():
    d = rec("triage-assistant")["data"]
    assert d["status"] == "recommended"
    r = d["recommendation"]
    assert r["model"] == "gpt-6.1-terra" and r["pass_rate"] >= d["quality_bar"]
    assert r["est_monthly_saving"] == pytest.approx(d["current"]["monthly_cost"] - r["monthly_cost"], abs=0.01)


# A cheaper model with no eval for this app is never recommended: it is listed as needing an eval
def test_untested_model_needs_eval_not_recommended():
    d = rec("intake-classifier")["data"]
    assert d["status"] == "candidate_needs_eval" and d["recommendation"] is None
    assert "gpt-6-luna" in d["needs_eval"]


# A cheaper model that fails the quality bar keeps the current model
def test_failing_model_keeps_current():
    d = rec("doc-summariser")["data"]
    assert d["status"] == "keep_current" and d["recommendation"] is None


# Unapproved and retiring models are excluded, with the reason
def test_unapproved_and_retiring_models_are_excluded():
    d = rec("triage-assistant")["data"]
    excluded = {x["model"]: x["reasons"] for x in d["excluded"]}
    assert "not on the approved-models list" in excluded["gpt-6-astra"]
    assert "gpt-6-astra" not in {c["model"] for c in d["candidates"]}
    # gpt-6.1-terra retires 2027-10-26 (Microsoft Learn schedule): inside the 90-day window from 2027-08-01
    later = t.recommend_model("triage-assistant", today="2027-08-01")["data"]
    gone = {x["model"]: x["reasons"] for x in later["excluded"]}
    assert any("retires 2027-10-26" in r for r in gone["gpt-6.1-terra"])
    assert "gpt-6.1-terra" not in {c["model"] for c in later["candidates"]}


# Tool calling on a Chat Completions app rules out Responses-only models
def test_api_constraint_excludes_responses_only_models(monkeypatch):
    real = t._con

    def con_with_chat_api(db=None):
        c = duckdb.connect(":memory:")
        c.execute(f"ATTACH '{t.DB}' AS s (READ_ONLY)")
        c.execute("USE s")
        c.execute(
            "CREATE TEMP VIEW dim_app_requirements AS SELECT application, needs_tools, "
            "CASE WHEN application='triage-assistant' THEN 'chat' ELSE api END AS api, "
            "min_context_tokens, quality_bar FROM s.dim_app_requirements"
        )
        return c

    monkeypatch.setattr(t, "_con", con_with_chat_api)
    d = rec("triage-assistant")["data"]
    monkeypatch.setattr(t, "_con", real)
    reasons = {x["model"]: x["reasons"] for x in d["excluded"]}
    assert any("Responses API" in r for r in reasons["gpt-6.2-sol"])


# Provisioned deployments are sent to capacity_check, not priced per token
def test_provisioned_app_is_not_applicable():
    assert rec("search-assist")["data"]["status"] == "not_applicable"
    assert t.what_if("search-assist", model="gpt-6-luna", today=TODAY)["status"] == "error"


# Old prices make the result stale
def test_stale_prices_are_flagged():
    r = t.recommend_model("triage-assistant", today="2027-02-01")
    assert r["status"] == "stale" and "refresh" in r["note"]


# what_if with no change reproduces the pipeline's token-priced cost within 0.5%
def test_what_if_reconciles_with_pipeline():
    d = t.what_if("doc-summariser", start="2026-11-01", end="2026-11-30", today=TODAY)["data"]
    con = t._con()
    token_cost = con.execute(
        "SELECT SUM(token_cost) FROM recon_daily WHERE resource_id='aoai-prod/summarise' "
        "AND charge_date BETWEEN '2026-11-01' AND '2026-11-30'"
    ).fetchone()[0]
    assert d["change"] == 0
    assert d["current"]["monthly_cost"] == pytest.approx(token_cost, rel=0.005)


# what_if warns about a model without an eval, and validates its inputs
def test_what_if_warnings_and_validation():
    d = t.what_if("intake-classifier", model="gpt-6-luna", today=TODAY)["data"]
    assert any("no eval" in w for w in d["warnings"]) and d["change"] < 0
    assert t.what_if("triage-assistant", cache_rate=1.5)["status"] == "error"
    assert t.what_if("triage-assistant", model="not-a-model", today=TODAY)["status"] == "error"


# Budget overrun is flagged with the date each alert threshold was crossed
def test_budget_overrun_and_alert_dates():
    d = t.budget_status("team", "records", "2026-11")["data"]
    assert d["state"] == "over" and d["actual"] > d["budget"]
    assert [a["threshold_pct"] for a in d["alerts_crossed"]] == [80, 100]
    assert t.budget_status("team", "intake", "2026-11")["data"]["state"] == "ok"


# Mid-month, the projection gives the date the budget is forecast to run out
def test_budget_projection_mid_month():
    d = t.budget_status("team", "records", "2026-11", as_of="2026-11-20")["data"]
    assert not d["month_complete"] and d["projected_month_end"] > d["budget"]
    assert d["projected_overrun_date"].startswith("2026-11-")


# Suggested budget: P90 above P50, and applying recommendations lowers it by their saving
def test_budget_plan():
    base = t.budget_plan("team", "clinical-ops", "2026-12")["data"]
    after = t.budget_plan("team", "clinical-ops", "2026-12", apply_recommendations=True)["data"]
    assert base["p90"] > base["p50"] > 0 and base["suggested_budget"] == base["p90"]
    saving = after["recommendations_applied"][0]["saving"]
    assert base["p50"] - after["p50"] == pytest.approx(saving, abs=0.02)


# Inputs that reach SQL are allow-listed or bound
def test_budget_inputs_are_validated():
    assert t.budget_status("team; DROP TABLE dim_budget", "x", "2026-11")["status"] == "error"
    assert t.budget_status("team", "records", "Nov-2026")["status"] == "error"
    assert t.budget_status("team", "x'; DROP TABLE dim_budget; --", "2026-11")["status"] == "error"
    assert t.budget_plan("everything", "x", "2026-12")["status"] == "error"


def test_agent_can_call_the_advice_tools():
    assert {"recommend_model", "what_if", "budget_status", "budget_plan"} <= set(TOOL_NAMES)
