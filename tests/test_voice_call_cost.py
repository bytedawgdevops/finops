"""voice_call_cost: phone, speech and model cost per call for an inbound AI phone agent."""

import shutil

import duckdb
import pytest

from finops import mcp_server
from finops import tools as t

T = "2026-12-24"
TRADES = {"calls_month": 60_000, "avg_call_minutes": 3.5, "phone_numbers": 250, "fixed_monthly": 87.76,
          "customers": 250, "price_per_customer": 99, "today": T}  # fmt: skip


def run(**kw):
    return t.voice_call_cost(**{**TRADES, **kw})


def test_voice_live_standard_matches_the_trades_review():
    r = run()
    d, u = r["data"], r["data"]["unit_economics"]
    assert r["status"] == "ok" and d["total_complete"]
    per = {x["component"]: x["per_call"] for x in d["lines"]}
    assert per["phone minutes (inbound)"] == 0.0298 and per["audio streaming (Media Streams)"] == 0.0154
    assert per["speech-to-text (audio in)"] == 0.0315 and per["text-to-speech (audio out)"] == 0.0491
    assert per["model tokens (text)"] == 0.0138
    assert d["cost_per_call"] == 0.1458 and d["total_monthly"] == 8749.22
    assert d["largest_component"] == "text-to-speech (audio out)" and d["audio_and_phone_share"] > 0.85
    assert u["gross_margin"] == 0.6465 and not u["meets_target"] and u["max_monthly_cost_for_target"] == 7425
    assert u["price_per_customer_for_target"] == 116.66
    assert u["included_calls_per_customer_at_price"] == 202 and u["overage_price_per_call_for_target"] == 0.4652
    q = d["voice_live_quota"]
    assert q["tokens_per_minute_per_call"] == 9969 and q["concurrent_calls_per_resource_at_default"] == 10


@pytest.mark.parametrize(
    ("kw", "per_call", "margin"),
    [
        ({"pipeline": "voice_live_lite"}, 0.1328, 0.6781),
        ({"pipeline": "speech_plus_model", "model": "gpt-4.1-mini"}, 0.1399, 0.6608),
        ({"pipeline": "speech_plus_model", "model": "gpt-4.1-mini", "stt_commitment": "2k"}, 0.1283, 0.689),
        ({"number_type": "toll_free"}, 0.1972, 0.5218),
        ({"country": "au"}, 0.1588, 0.6151),
        ({"country": "au", "number_type": "toll_free"}, 0.3696, 0.104),
    ],
)  # fmt: skip
def test_designs_and_countries(kw, per_call, margin):
    d = run(**kw)["data"]
    assert d["cost_per_call"] == per_call and d["unit_economics"]["gross_margin"] == margin


def test_speech_pipeline_details():
    r = run(pipeline="speech_plus_model", model="gpt-4.1-mini", stt_commitment="2k")
    lines = {x["component"]: x for x in r["data"]["lines"]}
    assert lines["speech-to-text"]["monthly_cost"] == 2800.0  # 1,600 + 1,500 h x 0.80
    assert "2,000-hour commitment" in lines["speech-to-text"]["detail"]
    assert "voice_live_quota" not in r["data"] and "retires 2027-04-14" in r["note"]
    small = run(calls_month=1000, pipeline="speech_plus_model", model="gpt-4.1-mini", stt_commitment="10k")
    stt = {x["component"]: x for x in small["data"]["lines"]}["speech-to-text"]
    assert "more than pay-as-you-go" in stt["detail"]


def test_prices_come_from_the_country_region():
    def regions(r):
        return {u["price"]: u["region"] for u in r["data"]["prices_used"]}

    au = run(country="au")
    assert "processes every model globally" in au["note"]
    assert {v for k, v in regions(au).items() if k.startswith(("voice_live", "speech"))} == {"australiaeast"}
    assert regions(au)["phone/twilio_au_local/inbound"] == "au"
    us = run()
    assert {v for k, v in regions(us).items() if k.startswith("voice_live")} == {"eastus2"} and us.get("note") is None
    sp = run(country="au", pipeline="speech_plus_model", model="gpt-4.1-mini", stt_commitment="2k")
    assert {v for k, v in regions(sp).items() if k.startswith("speech")} == {"australiaeast"}
    assert "globally" not in sp["note"]
    assert regions(run(pipeline="speech_plus_model", model="gpt-4.1-mini"))["speech/s1/speech_to_text"] == "eastus"


def test_no_customers():
    d = t.voice_call_cost(1000, 2, today=T)["data"]
    assert "unit_economics" not in d and d["minutes_month"] == 2000


def test_missing_price_is_reported_not_filled(tmp_path):
    copy = tmp_path / "finops.duckdb"
    shutil.copy(t.DB, copy)
    con = duckdb.connect(str(copy))
    con.execute("UPDATE dim_service_prices SET price = NULL WHERE service = 'voice_live' AND meter = 'text_output'")
    con.close()
    r = t.voice_call_cost(**TRADES, db=copy)
    assert r["status"] == "partial" and not r["data"]["total_complete"]
    assert "voice_live/standard/text_output" in r["note"]
    assert {x["component"]: x for x in r["data"]["lines"]}["model tokens (text)"]["monthly_cost"] is None


def test_override_replaces_a_price():
    r = run(overrides={"phone/twilio_us_local/inbound": 0.0})
    assert {x["component"]: x for x in r["data"]["lines"]}["phone minutes (inbound)"]["monthly_cost"] == 0.0


@pytest.mark.parametrize(
    "bad",
    [{"calls_month": 0}, {"avg_call_minutes": 90}, {"pipeline": "pigeon"}, {"country": "nz"},
     {"number_type": "mobile"}, {"phone_numbers": -1}, {"agent_talk_share": 0}, {"turns_per_call": 0},
     {"cached_share": 1}, {"stt_commitment": "2k"}, {"stt_commitment": "5k"}, {"model": "gpt-4.1-mini"},
     {"pipeline": "speech_plus_model"}, {"pipeline": "speech_plus_model", "model": "made-up"},
     {"target_margin": 1}, {"customers": None}, {"price_per_customer": 0}, {"overrides": {"x": -1}}],
)  # fmt: skip
def test_input_checks(bad):
    assert run(**bad)["status"] == "error"


def test_over_mcp():
    d = mcp_server.voice_call_cost(60_000, 3.5, phone_numbers=250, customers=250, price_per_customer=99)
    assert d["data"]["unit_economics"]["price_per_customer_for_target"] == 115.49
