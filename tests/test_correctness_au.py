"""Region-aware search prices, retirement warnings, currency and GST, image tokens, Vision embeddings and
the latency check (the Australian apparel concierge review)."""

from datetime import date

import pytest

from finops import mcp_server
from finops import tools as t

T = "2026-12-24"
PREFIX, INPUT, OUTPUT = 4.32e9, 4.536e9, 504e6  # 1.8M turns: 2,400 fixed + 120 user tokens in, 280 out
APPAREL = {"model": "gpt-4.1-mini", "region": "australiaeast", "deployment": "regional", "search_sku": "s1",
           "search_replicas": 2, "embedding_tokens_month": 162_500 * 300 + 1_800_000 * 120,
           "image_embeddings_month": 162_500 + 112_500, "conversations_month": 450_000, "today": T,
           "existing_customer": True}  # gpt-4.1-mini is Deprecated: priced as an existing customer  # fmt: skip


def lines(r):
    return {x["component"]: x for x in r["data"]["lines"]}


def test_apparel_recommended_design_in_aud_with_gst():
    r = t.rag_cost(INPUT, OUTPUT, cached_share=PREFIX * 0.9 / INPUT, to_currency="AUD", gst_rate=0.10, **APPAREL)
    d = r["data"]
    assert r["status"] == "ok" and d["total_monthly"] == 2281.4
    c = d["converted"]
    assert c["currency"] == "AUD" and c["fx_rate"] == 1.5068
    assert c["total_ex_tax"] == 3437.61 and c["total_inc_tax"] == 3781.37 and c["tax"] == 343.76
    assert "regional_standard price in australiaeast" in lines(r)["model tokens"]["detail"]
    assert lines(r)["AI Search (s1)"]["monthly_cost"] == 648.24  # 2 x $0.444/h x 730
    assert lines(r)["image embeddings (Azure Vision)"]["monthly_cost"] == 27.5
    assert "retires 2027-04-14 (111 days)" in r["note"]


def test_apparel_as_specified_prices_photos():
    r = t.rag_cost(INPUT, OUTPUT, images_month=112_500, image_width=1080, image_height=1080, to_currency="AUD",
                   gst_rate=0.10, **APPAREL)  # fmt: skip
    img = lines(r)["image input tokens"]
    assert img["monthly_cost"] == 92.71 and "1,873 tokens each" in img["detail"]
    assert r["data"]["total_monthly"] == 3657.15 and r["data"]["converted"]["total_ex_tax"] == 5510.59


def test_search_prices_follow_the_region():
    au = t.rag_cost(1e6, 1e5, "gpt-6-luna", search_sku="basic", region="australiaeast", today=T)
    assert lines(au)["AI Search (basic)"]["monthly_cost"] == 97.09 and au["status"] == "ok"
    us = t.rag_cost(1e6, 1e5, "gpt-6-luna", search_sku="basic", today=T)
    assert lines(us)["AI Search (basic)"]["monthly_cost"] == 73.73
    assert us["status"] == "partial" and "ai_search/basic/search_unit" in us["note"]  # unverified US row


def test_latency_check():
    base = {"region": "australiaeast", "deployment": "regional", "today": T}
    slow = t.rag_cost(1e6, 1e5, "gpt-4.1-mini", output_tokens_per_request=280, latency_target_s=1.8, **base)
    lc = slow["data"]["latency_check"]
    assert lc["generation_seconds"] == 3.11 and lc["generation_speed_tps"] == 90 and lc["fits_target"] is False
    fast = t.rag_cost(1e6, 1e5, "gpt-4.1-mini", output_tokens_per_request=120, latency_target_s=1.8, **base)
    assert fast["data"]["latency_check"]["fits_target"] is True
    none = t.rag_cost(1e6, 1e5, "gpt-6.1-terra", output_tokens_per_request=100, today=T)
    assert "no generation-speed figure" in none["data"]["latency_check"]["note"]
    assert t.rag_cost(1e6, 1e5, "gpt-4.1-mini", today=T)["data"]["latency_check"] is None


def test_image_tokens():
    assert t.image_tokens("gpt-4.1-mini", 1080, 1080) == (1873, "1156 patches x 1.62")
    tokens, how = t.image_tokens("gpt-5.6-sol", 4000, 3000)
    assert tokens == 2993 and "scaled to" in how and int(how.split()[0]) <= 2500
    assert t.image_tokens("gpt-5-mini", 1080, 1080)[0] == 1388
    assert t.image_tokens("gpt-5-mini", 8000, 8000)[0] is None  # 62,500 patches: rejected
    assert t.image_tokens("gpt-6-luna", 512, 512) == (None, "image token rule not recorded for gpt-6-luna")
    r = t.rag_cost(1e6, 1e5, "gpt-6-luna", images_month=10, today=T)
    assert lines(r)["image input tokens"]["monthly_cost"] is None and not r["data"]["total_complete"]


def test_currency_rules():
    r = t.rag_cost(1e6, 1e5, "gpt-4.1-mini", to_currency="AUD", fx_rate=1.6, today=T)
    assert r["data"]["converted"]["fx_rate"] == 1.6 and r["data"]["converted"]["fx_basis"].startswith("rate supplied")
    eur = t.rag_cost(1e6, 1e5, "gpt-4.1-mini", to_currency="EUR", today=T)
    assert eur["status"] == "partial" and "no USD->EUR rate" in eur["note"] and "converted" not in eur["data"]
    tax_only = t.rag_cost(1e6, 1e5, "gpt-4.1-mini", gst_rate=0.10, today=T)["data"]["converted"]
    assert tax_only["currency"] == "USD" and tax_only["fx_rate"] == 1.0
    assert "converted" not in t.rag_cost(1e6, 1e5, "gpt-4.1-mini", today=T)["data"]


def test_other_tools_convert_and_warn():
    loop = t.agent_loop_cost(1000, 3, "gpt-4.1-mini", 2000, 200, 100, today=T, to_currency="AUD", gst_rate=0.1)
    assert loop["data"]["converted"]["currency"] == "AUD" and "retires 2027-04-14" in loop["note"]
    assert loop["data"]["prices_used"][0]["price"] == "fx/usd/aud"
    v = t.voice_call_cost(1000, 3, country="au", today=T, to_currency="AUD", gst_rate=0.1)
    assert v["data"]["converted"]["total_ex_tax"] == round(v["data"]["total_monthly"] * 1.5068, 2)


def test_retirement_warnings_name_a_lasting_replacement():
    catalog = {
        "old": {"retirement_date": date(2027, 4, 14)},
        "new": {"retirement_date": date(2028, 1, 11)},
        "soon": {"retirement_date": date(2027, 2, 1)},
    }
    cands = [
        {"model": "soon", "deployment": "regional_standard", "monthly_cost": 1, "meets_quality_bar": True},
        {"model": "new", "deployment": "regional_standard", "monthly_cost": 9, "meets_quality_bar": True},
    ]
    w = t._retirement_warnings(["old"], catalog, cands, date(2026, 12, 24))
    assert w[0]["days_left"] == 111 and w[0]["replacement"]["model"] == "new"
    none = t._retirement_warnings(["old"], catalog, cands[:1], date(2026, 12, 24))
    assert none[0]["replacement"] is None and "provisioned" in none[0]["replacement_note"]
    assert t._retirement_warnings(["new"], catalog, cands, date(2026, 12, 24)) == []


def test_recommend_model_reports_retirement_warnings():
    r = t.recommend_model("triage-assistant", today=T)
    assert isinstance(r["data"].get("retirement_warnings"), list)


@pytest.mark.parametrize(
    "bad",
    [{"deployment": "moon"}, {"images_month": -1}, {"image_width": 5}, {"latency_target_s": 2},
     {"latency_target_s": 0, "output_tokens_per_request": 100}, {"fx_rate": 0}, {"gst_rate": 1},
     {"deployment": "regional", "region": "australiaeast", "model": "gpt-6-luna"}],
)  # fmt: skip
def test_new_input_checks(bad):
    args = {"input_tokens_month": 1e6, "output_tokens_month": 1e5, "model": "gpt-4.1-mini", "today": T, **bad}
    assert t.rag_cost(**args)["status"] == "error"


def test_over_mcp():
    d = mcp_server.rag_cost(INPUT, OUTPUT, "gpt-4.1-mini", cached_share=PREFIX * 0.9 / INPUT, search_sku="s1",
                            search_replicas=2, region="australiaeast", deployment="regional",
                            to_currency="AUD", gst_rate=0.10)  # fmt: skip
    assert d["data"]["converted"]["currency"] == "AUD"
