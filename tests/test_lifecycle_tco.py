"""Model lifecycle (Deprecated = blocked for new customers), gpt-4o Regional, and the infrastructure lines of
rag_cost (the South Australian clinical RAG brief)."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from finops import mcp_server, synth
from finops import tools as t

T = "2026-12-24"
AU = {"region": "australiaeast", "deployment": "regional", "today": T}
CLINICAL = {"input_tokens_month": 37.5e6, "output_tokens_month": 8.75e6, "model": "gpt-5.6-sol",
            "search_sku": "basic", "search_replicas": 2, "embedding_tokens_month": 1.6e6, "log_gb_month": 3,
            "conversations_month": 25_000, "hosting_replicas": 2, "hosting_vcpu": 0.5, "hosting_memory_gib": 1,
            "hosting_active_hours": 220, "private_endpoints": 4, "private_dns_zones": 4, "parsed_pages_month": 1500,
            "blob_gb": 5, **AU}  # fmt: skip


def lines(r):
    return {x["component"]: x["monthly_cost"] for x in r["data"]["lines"]}


def test_deprecated_model_is_blocked_for_new_customers():
    r = t.rag_cost(37.5e6, 8.75e6, "gpt-4.1-mini", **AU)
    assert r["status"] == "not_deployable"
    assert "Deprecated" in r["note"] and "regional replacement is gpt-5-mini" in r["note"]
    g = t.rag_cost(37.5e6, 8.75e6, "gpt-4.1-mini", today=T)
    assert "global/data zone replacement is gpt-6-luna" in g["note"]
    ok = t.rag_cost(37.5e6, 8.75e6, "gpt-4.1-mini", existing_customer=True, **AU)
    assert ok["status"] == "ok" and ok["data"]["lifecycle"]["lifecycle"] == "Deprecated"


def test_gpt4o_regional_is_legacy_and_priced():
    r = t.rag_cost(37.5e6, 8.75e6, "gpt-4o", **AU)
    assert r["status"] == "ok" and lines(r)["model tokens"] == 199.38  # 37.5 x 2.75 + 8.75 x 11
    assert r["data"]["lifecycle"] == {
        "version": "2024-11-20", "lifecycle": "Legacy", "retirement_date": "2027-04-14",
        "regional_replacement": "gpt-5.1", "global_replacement": "gpt-6-luna",
        "source": synth.SCHEDULE,
    }  # fmt: skip
    assert "retires 2027-04-14" in r["note"]


def test_clinical_brief_in_one_call():
    r = t.rag_cost(**CLINICAL, output_tokens_per_request=350, latency_target_s=3.0, to_currency="AUD", gst_rate=0.10)
    d = r["data"]
    assert r["status"] == "ok" and d["total_complete"]
    assert lines(r) == {
        "model tokens": 406.25, "embeddings": 0.04, "AI Search (basic)": 194.18, "Log Analytics (analytics)": 0.0,
        "app hosting (Container Apps)": 55.3, "private endpoints": 29.2, "private DNS zones": 2.0,
        "document parsing (Document Intelligence)": 15.0, "blob storage": 0.1,
    }  # fmt: skip
    assert d["total_monthly"] == 702.07 and d["cost_per_conversation"] == 0.0281
    assert d["converted"]["total_ex_tax"] == 1057.88 and d["converted"]["total_inc_tax"] == 1163.67
    assert d["latency_check"]["generation_seconds"] == 4.38 and d["latency_check"]["fits_target"] is False
    assert d["lifecycle"]["lifecycle"] == "GA"


def test_log_analytics_free_allowance_and_region():
    assert (
        lines(t.rag_cost(1e6, 1e5, "gpt-6-luna", log_gb_month=8, region="australiaeast", today=T))[
            "Log Analytics (analytics)"
        ]
        == 10.02
    )  # (8 - 5 free) x $3.34
    us = t.rag_cost(1e6, 1e5, "gpt-6-luna", log_gb_month=8, today=T)
    assert lines(us)["Log Analytics (analytics)"] is None and us["status"] == "partial"


def test_infrastructure_lines_and_checks():
    r = t.rag_cost(1e6, 1e5, "gpt-6-luna", private_link_gb_month=50, parse_model="read", parsed_pages_month=2000,
                   region="australiaeast", today=T)  # fmt: skip
    assert lines(r)["private endpoints"] == 0.5 and lines(r)["document parsing (Document Intelligence)"] == 3.0
    for bad in ({"hosting_replicas": -1}, {"hosting_vcpu": 0}, {"hosting_active_hours": 800},
                {"parse_model": "ocr"}, {"blob_gb": -1}):  # fmt: skip
        assert t.rag_cost(1e6, 1e5, "gpt-6-luna", today=T, **bad)["status"] == "error"


def test_recommend_model_excludes_deprecated_candidates_for_new_customers():
    new = t.recommend_model("triage-assistant", today=T)["data"]
    reasons = {x["model"]: x["reasons"] for x in new["excluded"]}
    assert any("Deprecated" in r for r in reasons["gpt-4.1-mini"])
    old = t.recommend_model("triage-assistant", today=T, existing_customer=True)["data"]
    reasons = {x["model"]: x["reasons"] for x in old["excluded"]}
    assert not any("Deprecated" in r for r in reasons["gpt-4.1-mini"])


def test_retirement_warning_carries_lifecycle():
    catalog = {"old": {"retirement_date": date(2027, 4, 14)}}
    lc = {"old": {"lifecycle": "Deprecated", "regional_replacement": "gpt-5-mini"}}
    w = t._retirement_warnings(["old"], catalog, [], date(2026, 12, 24), lc)
    assert w[0]["lifecycle"]["regional_replacement"] == "gpt-5-mini"


@pytest.mark.parametrize("name", ["model_lifecycle.csv", "model_deployments.csv", "ptu_specs.csv"])
def test_shipped_reference_data_matches_synth(name):
    """data-ref/finops/*.csv ships in the image; it must equal what synth writes."""
    shipped = pd.read_csv(Path(__file__).resolve().parent.parent / "data-ref" / "finops" / name)
    built = pd.read_csv(t.DB.parent / name)
    pd.testing.assert_frame_equal(shipped, built)


def test_over_mcp():
    d = mcp_server.rag_cost(37.5e6, 8.75e6, "gpt-4.1-mini", region="australiaeast", deployment="regional")
    assert d["status"] == "not_deployable"
    r = mcp_server.recommend_model("triage-assistant", existing_customer=True)
    assert r["status"] != "error"
