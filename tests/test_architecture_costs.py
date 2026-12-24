"""Step 16: PTU vs pay-as-you-go and full RAG cost. Offline tests on the synthetic store."""

import pytest

from finops import tools as t

T = "2026-12-18"
SUPPORT = {"input_tokens_month": 32e6, "output_tokens_month": 8e6, "model": "gpt-6.2-sol", "today": T}


# 40M tokens a month: the smallest PTU deployment costs far more than pay-as-you-go
def test_small_workload_stays_on_paygo():
    d = t.ptu_vs_paygo(**SUPPORT)["data"]
    assert d["paygo_monthly"] == 144.0  # 32M x $2 + 8M x $10
    assert d["ptus"] == 15 and d["ptu_hourly_monthly"] == 10950.0  # 15 x 730 h x $1
    assert d["ptu_reserved_1y_monthly"] == pytest.approx(3315.0)  # 15 x $2,652 / 12 (verified one-year price)
    assert d["ptu_reserved_1m_monthly"] == 3900.0  # 15 x $260
    assert d["cheapest_ptu_monthly"] == pytest.approx(3315.0) and d["ptu_minus_paygo_monthly"] == pytest.approx(3171.0)
    assert d["verdict"] == "pay-as-you-go is cheaper" and d["ptu_to_paygo_ratio"] == 23.0
    assert "list prices" in d["price_basis"]


# A large enough workload flips the verdict
def test_large_workload_can_favour_ptu():
    d = t.ptu_vs_paygo(**{**SUPPORT, "input_tokens_month": 2e9, "output_tokens_month": 4e8})["data"]
    assert d["paygo_monthly"] > d["cheapest_ptu_monthly"] and d["verdict"].startswith("PTU may be cheaper")
    assert "utilisation stays above 86%" in d["verdict"]  # $221 / 129.2M capacity vs $2.00 per weighted 1M


# PTU prices are verified Australia East list prices; old prices make the result stale
def test_ptu_prices_verified_and_stale_flagged():
    r = t.ptu_vs_paygo(**SUPPORT)
    assert r["status"] == "ok" and all(p["verified"] is True for p in r["data"]["prices_used"])
    assert {p["region"] for p in r["data"]["prices_used"]} == {"australiaeast"}
    assert t.ptu_vs_paygo(**{**SUPPORT, "today": "2027-02-01"})["status"] == "stale"


# A price the user supplies is used and labelled as theirs
def test_overrides_are_used_and_labelled():
    d = t.ptu_vs_paygo(**SUPPORT, overrides={"aoai_ptu/global/hourly": 0.5})["data"]
    assert d["ptu_hourly_monthly"] == 5475.0
    assert any(p["source"] == "supplied with the question" for p in d["prices_used"])
    assert t.ptu_vs_paygo(**SUPPORT, overrides={"x": -1})["status"] == "error"


# An existing application uses its own token mix; Batch saving uses the batch discount
def test_existing_application_and_batch():
    d = t.ptu_vs_paygo(application="triage-assistant", async_share=0.3, today=T)["data"]
    assert d["paygo_monthly"] == 621.74 and d["batch_saving_monthly"] == pytest.approx(621.74 * 0.3 * 0.5, abs=0.01)
    assert t.ptu_vs_paygo(application="search-assist", today=T)["status"] == "error"  # already provisioned


def test_ptu_input_validation():
    assert t.ptu_vs_paygo(**SUPPORT, deployment="moon")["status"] == "error"
    assert t.ptu_vs_paygo(**SUPPORT, ptus=12)["status"] == "error"  # below the minimum
    assert t.ptu_vs_paygo(**SUPPORT, ptus=17)["status"] == "error"  # not a step of 5
    assert t.ptu_vs_paygo(**SUPPORT, deployment="regional")["data"]["ptus"] == 25  # gpt-6.2-sol regional minimum
    assert t.ptu_vs_paygo(**SUPPORT, deployment="regional", ptus=30)["status"] == "error"  # steps of 25
    assert t.ptu_vs_paygo(model="gpt-6.1-terra", today=T)["status"] == "error"


RAG = {"input_tokens_month": 32e6, "output_tokens_month": 8e6, "model": "gpt-6.1-terra", "today": T}


# Missing prices are listed and left out of the total, never filled in
def test_rag_missing_prices_left_out():
    r = t.rag_cost(**RAG, embedding_tokens_month=5e6, search_cu_hours_month=200, search_storage_gb=2, redis_nodes=2)
    d = r["data"]
    lines = {x["component"]: x["monthly_cost"] for x in d["lines"]}
    assert lines["model tokens"] == 72.0 and lines["AI Search (serverless)"] == pytest.approx(
        200 * 0.2712 + 2 * 0.246, abs=0.01
    )
    assert lines["embeddings"] == pytest.approx(0.11)  # 5M x $0.022 (verified Australia East regional meter)
    assert lines["semantic cache (Redis)"] is None
    assert not d["total_complete"] and d["total_monthly"] == pytest.approx(72.0 + 54.73 + 0.11, abs=0.01)
    assert r["status"] == "partial" and "redis/managed/node" in r["note"]


# The semantic cache check compares model saving with hosting cost
def test_semantic_cache_pays_for_itself_check():
    over = {"redis/managed/node": 0.2}
    d = t.rag_cost(**RAG, semantic_cache_hit_rate=0.3, redis_nodes=2, search_sku="none", overrides=over)["data"]
    c = d["semantic_cache"]
    assert c["model_saving_monthly"] == pytest.approx(21.6) and c["hosting_monthly"] == 292.0
    assert c["pays_for_itself"] is False and d["largest_component"] == "semantic cache (Redis)"
    big = t.rag_cost(**{**RAG, "input_tokens_month": 3e9, "output_tokens_month": 6e8}, semantic_cache_hit_rate=0.3,
                     redis_nodes=2, search_sku="none", overrides=over)["data"]  # fmt: skip
    assert big["semantic_cache"]["pays_for_itself"] is True


# Dedicated search is a fixed monthly cost per search unit; serverless needs measured CU-hours
def test_rag_search_tiers_and_missing_inputs():
    d = t.rag_cost(**RAG, search_sku="s1", search_replicas=2, conversations_month=10_000)["data"]
    assert {x["component"]: x["monthly_cost"] for x in d["lines"]}["AI Search (s1)"] == pytest.approx(490.56)
    assert d["cost_per_conversation"] == pytest.approx((72.0 + 490.56) / 10_000, abs=1e-4)
    d = t.rag_cost(**RAG)["data"]
    assert d["missing_inputs"] and not d["total_complete"]


def test_rag_input_validation():
    assert t.rag_cost(**RAG, search_sku="huge")["status"] == "error"
    assert t.rag_cost(**RAG, semantic_cache_hit_rate=1.0)["status"] == "error"
    assert t.rag_cost(**{**RAG, "model": "nope"})["status"] == "error"
    assert t.rag_cost(**RAG, redis_nodes=-1)["status"] == "error"


# Dedicated search is billed per replica x partition, with the SLA that replica count gives
def test_dedicated_search_replicas_and_sla():
    def detail(replicas):
        lines = t.rag_cost(**RAG, search_sku="s1", search_replicas=replicas)["data"]["lines"]
        return next(x for x in lines if x["component"] == "AI Search (s1)")

    assert "no SLA" in detail(1)["detail"] and "read SLA only" in detail(2)["detail"]
    three = detail(3)
    assert "read-write SLA" in three["detail"] and three["monthly_cost"] == pytest.approx(3 * 245.28)
    assert t.rag_cost(**RAG, search_sku="s1", search_partitions=0)["status"] == "error"


# The Batch discount is the one price confirmed in Microsoft's docs
def test_batch_price_is_verified():
    d = t.ptu_vs_paygo(application="triage-assistant", async_share=0.5, today=T)["data"]
    batch = next(p for p in d["prices_used"] if p["price"] == "aoai_batch/global/discount")
    assert batch["verified"] is True and d["batch_saving_monthly"] == pytest.approx(621.74 * 0.25, abs=0.01)


LOOP = {"requests_month": 10_000, "turns": 8, "model": "gpt-6.2-astra", "base_tokens": 3000,
        "tokens_added_per_turn": 1500, "output_tokens_per_turn": 400, "reasoning_tokens_per_turn": 1500}  # fmt: skip


# Multi-turn loop: history re-sent every turn, reasoning billed as output
def test_agent_loop_cost_matches_hand_calculation():
    d = t.agent_loop_cost(**LOOP)["data"]
    assert d["input_tokens_per_request"] == 78_000  # sum of 3,000 + 1,500k for k = 1..8
    assert d["output_tokens_per_request"] == 15_200  # 8 x (400 + 1,500)
    assert d["cost_per_request"] == pytest.approx(1.232) and d["monthly_cost"] == 12_320.0


def test_agent_loop_routed_design():
    routed = {**LOOP, "requests_month": 20_000, "turns": 6, "turn_models": ["gpt-6.1-terra"] * 5 + ["gpt-6.2-astra"],
              "turn_reasoning_tokens": [300] * 5 + [1500]}  # fmt: skip
    d = t.agent_loop_cost(**routed)["data"]
    assert d["cost_per_request"] == pytest.approx(0.227, abs=0.001) and d["monthly_cost"] == pytest.approx(4540.0)
    assert set(d["cost_by_model_per_request"]) == {"gpt-6.1-terra", "gpt-6.2-astra"}


# Turns over the threshold use long-context prices; an unknown threshold is flagged
def test_long_context_turns():
    r = t.agent_loop_cost(**LOOP)
    assert r["status"] == "partial" and "threshold not known" in r["note"]
    d = t.agent_loop_cost(**LOOP, long_context_threshold=12_000)["data"]
    assert d["long_context_turns"] == [7, 8]  # inputs 13,500 and 15,000
    assert d["cost_per_request"] == pytest.approx(1.536)  # +2x input and +1.5x output on two turns


def test_long_context_missing_prices_left_out():
    r = t.agent_loop_cost(**{**LOOP, "model": "gpt-6.1-terra"}, long_context_threshold=12_000)
    assert r["status"] == "partial" and "long-context prices missing" in r["note"]
    assert not r["data"]["complete"] and [x["cost"] for x in r["data"]["turns"]][-2:] == [None, None]
    d = t.rag_cost(**{**RAG, "model": "gpt-6.2-sol"}, long_context_share=0.25)["data"]
    assert d["lines"][0]["monthly_cost"] == 170.0  # 75% short at $2/$10 + 25% long at $4/$15
    assert t.rag_cost(**RAG, long_context_share=0.25)["data"]["lines"][0]["monthly_cost"] is None


def test_agent_loop_validation():
    assert t.agent_loop_cost(**{**LOOP, "turns": 0})["status"] == "error"
    assert t.agent_loop_cost(**LOOP, turn_models=["gpt-6.2-astra"])["status"] == "error"
    assert t.agent_loop_cost(**LOOP, turn_models=["nope"] * 8)["status"] == "error"


# GPT-6 Sol prices come from Microsoft's own documentation
def test_gpt6_sol_catalog_row():
    m = t._catalog(t._con())["gpt-6-sol"]
    assert (m["pi"], m["pc"], m["po"], m["pli"], m["plo"]) == (2.0, 0.2, 10.0, 4.0, 15.0)
    assert "verified" in m["source"]
