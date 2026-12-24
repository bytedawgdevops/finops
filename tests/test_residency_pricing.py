"""Step 20: data residency, deployment-type pricing, PTU sizing and the Retail Prices API sync. Offline."""

import io
import json
import shutil
from datetime import date

import duckdb
import pytest

from finops import mcp_server
from finops import tools as t
from finops.sources import azure_prices as ap

T = "2026-12-24"
HOSPITAL = {"input_tokens_month": 324e6, "output_tokens_month": 81e6, "model": "gpt-5.6-sol", "today": T,
            "region": "australiaeast"}  # fmt: skip
PEAK = {"input_tokens_per_request": 1800, "output_tokens_per_request": 450}


@pytest.fixture
def db(tmp_path):
    """A private copy of the store, so a test can change its rows."""
    copy = tmp_path / "finops.duckdb"
    shutil.copy(t.DB, copy)
    return copy


# --- recommend_model and data boundaries --------------------------------------------------------------
def test_no_boundary_keeps_previous_behaviour():
    d = t.recommend_model("triage-assistant", today=T)["data"]
    assert d["status"] == "recommended" and d["recommendation"]["model"] == "gpt-6.1-terra"
    assert d["data_boundary"] == "none" and d["boundary_note"] is None


# The bug this step fixes: a single-region rule must never get a Data Zone or Global model
def test_region_boundary_excludes_models_not_offered_regionally():
    d = t.recommend_model("triage-assistant", region="australiaeast", data_boundary="region", today=T)["data"]
    assert d["status"] == "candidate_needs_eval" and d["recommendation"] is None
    assert [c["model"] for c in d["candidates"]] == ["gpt-5.6-sol"]
    assert d["candidates"][0]["deployment"] == "regional_standard"
    assert d["candidates"][0]["monthly_cost"] > d["current"]["monthly_cost"]  # regional rates, not Global
    assert d["current"]["inside_boundary"] is False
    terra = next(x for x in d["excluded"] if x["model"] == "gpt-6.1-terra")
    assert "offered there only as data_zone_standard" in terra["reasons"][0]
    assert "gpt-5.6-sol" in d["provisioned_options_in_boundary"]
    assert "only in australiaeast" in d["boundary_note"]


def test_data_zone_boundary_warns_that_apac_spans_countries():
    d = t.recommend_model("triage-assistant", region="australiaeast", data_boundary="data_zone", today=T)["data"]
    assert d["current"]["inside_boundary"] is True and d["current"]["deployment"] == "data_zone_standard"
    assert "deployment price missing" in d["current"]["priced_at"]
    assert "several countries" in d["boundary_note"]
    assert d["candidates"][0]["deployment"].startswith("data_zone_standard")


def test_move_for_residency_and_no_compliant_model(db):
    con = duckdb.connect(str(db))
    con.execute("INSERT INTO dim_model_eval VALUES ('triage-assistant', 'gpt-5.6-sol', 'triage-golden-v3', 200, "
                "0.95, DATE '2026-12-20')")  # fmt: skip
    con.close()
    d = t.recommend_model("triage-assistant", data_boundary="region", home_region="australiaeast", today=T, db=db)
    assert d["data"]["status"] == "move_for_residency" and d["data"]["recommendation"]["model"] == "gpt-5.6-sol"
    con = duckdb.connect(str(db))
    con.execute("UPDATE dim_model_catalog SET approved = FALSE WHERE model = 'gpt-5.6-sol'")
    con.close()
    d = t.recommend_model("triage-assistant", data_boundary="region", home_region="australiaeast", today=T, db=db)
    assert d["data"]["status"] == "no_compliant_model" and "ptu_vs_paygo" in d["data"]["next_step"]


def test_boundary_inputs_are_checked_and_old_files_still_work(db):
    assert t.recommend_model("triage-assistant", data_boundary="planet", today=T)["status"] == "error"
    assert "home_region" in t.recommend_model("triage-assistant", data_boundary="region", today=T)["reason"]
    con = duckdb.connect(str(db))
    con.execute("ALTER TABLE dim_app_requirements DROP COLUMN data_boundary")
    con.execute("ALTER TABLE dim_app_requirements DROP COLUMN home_region")
    con.close()
    assert t.recommend_model("triage-assistant", today=T, db=db)["data"]["data_boundary"] == "none"


def test_app_requirements_can_set_the_boundary(db):
    con = duckdb.connect(str(db))
    con.execute("UPDATE dim_app_requirements SET data_boundary = 'region', home_region = 'australiaeast' "
                "WHERE application = 'triage-assistant'")  # fmt: skip
    con.close()
    d = t.recommend_model("triage-assistant", today=T, db=db)["data"]
    assert d["data_boundary"] == "region" and d["home_region"] == "australiaeast"


# --- ptu_vs_paygo: the regional hospital workload -----------------------------------------------------
def test_hospital_workload_regional_numbers():
    d = t.ptu_vs_paygo(**HOSPITAL, deployment="regional", peak_rpm=19, **PEAK)["data"]
    assert d["paygo_monthly"] == 3645.0 and "regional_standard price in australiaeast" in d["paygo_basis"]
    assert d["ptus"] == 75 and d["ptus_needed_for_peak"] == pytest.approx(71.2)
    assert d["ptu_reserved_1m_monthly"] == 24450.0 and d["ptu_reserved_1y_monthly"] == pytest.approx(20775.0)
    be = d["break_even"]
    assert be["paygo_cost_per_1m_weighted"] == 4.5 and be["ptu_cost_per_1m_weighted_at_full_use"] == 5.27
    assert be["utilisation_needed"] > 1 and d["verdict"].startswith("pay-as-you-go is cheaper at any utilisation")
    assert "not time to first token" in d["latency_target"]
    surge = t.ptu_vs_paygo(**HOSPITAL, deployment="regional", peak_rpm=95, **PEAK)["data"]
    assert surge["ptus"] == 360


def test_paygo_uses_each_deployment_types_own_price():
    dz = t.ptu_vs_paygo(**HOSPITAL, deployment="data_zone")["data"]
    assert dz["paygo_monthly"] == pytest.approx(324 * 4.8 + 81 * 24)
    gl = t.ptu_vs_paygo(**HOSPITAL)["data"]
    assert gl["paygo_monthly"] == pytest.approx(324 * 4 + 81 * 20)
    no_region = t.ptu_vs_paygo(**{**HOSPITAL, "region": None}, deployment="regional")["data"]
    assert "give region for its own price" in no_region["paygo_basis"]


def test_missing_regional_price_is_never_borrowed():
    r = t.ptu_vs_paygo(**{**HOSPITAL, "model": "gpt-6.2-sol"}, deployment="regional")
    assert r["data"]["paygo_monthly"] is None and r["data"]["verdict"].startswith("cannot compare")


def test_sizing_inputs_must_come_together():
    assert t.ptu_vs_paygo(**HOSPITAL, peak_rpm=19)["status"] == "error"
    assert t.ptu_vs_paygo(**HOSPITAL, peak_rpm=-1, **PEAK)["status"] == "error"


def test_region_picks_the_right_price_row():
    over = t.ptu_vs_paygo(**HOSPITAL, deployment="regional", overrides={"aoai_ptu/regional/hourly": 1.0})["data"]
    assert over["ptu_hourly_monthly"] == 15 * 730.0
    elsewhere = t.ptu_vs_paygo(**{**HOSPITAL, "region": "eastus2"}, deployment="global")["data"]
    assert elsewhere["paygo_basis"] == "Global Standard catalog price"
    assert {p["region"] for p in elsewhere["prices_used"]} == {"australiaeast"}  # only row there is, named


def test_mcp_wrappers_pass_the_new_arguments():
    d = mcp_server.ptu_vs_paygo(input_tokens_month=324e6, output_tokens_month=81e6, model="gpt-5.6-sol",
                                deployment="regional", region="australiaeast", peak_rpm=19, **PEAK)  # fmt: skip
    assert d["data"]["ptus"] == 75
    r = mcp_server.recommend_model("triage-assistant", data_boundary="region", home_region="australiaeast")
    assert r["data"]["data_boundary"] == "region"


# --- Retail Prices API sync ---------------------------------------------------------------------------
def item(meter, price, unit="1M", product="Azure OpenAI GPT5", sku="x", start="2026-11-01", **kw):
    return {"meterName": meter, "retailPrice": price, "unitOfMeasure": unit, "productName": product,
            "skuName": sku, "armRegionName": "australiaeast", "type": "Consumption", "effectiveStartDate": start,
            **kw}  # fmt: skip


@pytest.mark.parametrize(
    ("meter", "unit", "expected"),
    [
        ("56 sol ShortCo Inp Std Rg 1M Tokens", "1M", ("gpt-5.6-sol", "regional_standard", "input", 5.0)),
        ("5.6 sol ShortCo Cd Wr Std DZ 1M Tokens", "1M", ("gpt-5.6-sol", "data_zone_standard", "cache_write", 6.0)),
        ("61 terra ShortCo Opt Std Gl 1M Tokens", "1M", ("gpt-6.1-terra", "global_standard", "output", 5.0)),
        ("gpt 4.1 mini cached Inp regnl Tokens", "1K", ("gpt-4.1-mini", "regional_standard", "cached", 0.11)),
        ("gpt 4.1 mini Batch Outp glbl Tokens", "1K", ("gpt-4.1-mini", "global_batch", "output", 0.8)),
    ],
)
def test_meter_names_are_read(meter, unit, expected):
    price = expected[3] / (1000 if unit == "1K" else 1)
    p = ap.parse(item(meter, price, unit))
    assert (p["model"], p["deployment_type"], p["token_kind"]) == expected[:3]
    assert p["price"] == pytest.approx(expected[3])


@pytest.mark.parametrize(
    "meter",
    ["5.6 sol ShortCo Inp PP Gl 1M Tokens", "5.6 sol LongCo Inp Std Gl 1M Tokens",
     "6-luna ShortCo Inp Flex Gl 1M Tokens", "4.1 mini pp Opt Gl Tokens", "gpt 4.1 mini dev ft training glbl Tokens",
     "Something else entirely"],
)  # fmt: skip
def test_meters_we_dont_price_are_skipped_not_guessed(meter):
    assert ap.parse(item(meter, 1.0)) is None


def test_ptu_rows_only_for_openai_and_reservations():
    sku = "Provisioned Managed Regional"
    hourly = ap.parse(item("Provisioned Managed Regional Unit", 2.28, "1/Hour", "Azure OpenAI", sku))
    assert (hourly["deployment"], hourly["meter"], hourly["price"]) == ("regional", "hourly", 2.28)
    year = ap.parse(item("Provisioned Managed Regional Unit", 3324, "1/Hour",
                         "Azure AI Foundry Provisioned Throughput Reservation", sku, type="Reservation",
                         reservationTerm="1 Year"))  # fmt: skip
    assert year["meter"] == "reservation_1y" and year["unit"] == "PTU-year"
    assert ap.parse(item("Provisioned Managed Regional Unit", 2.28, "1/Hour", "Azure Kimi", sku)) is None
    assert ap.zone_of("australiaeast") == "apac" and ap.zone_of("swedencentral") == "eu" and ap.zone_of("x") == ""


def test_apply_updates_both_files(tmp_path):
    shutil.copy(t.DB.parent / "model_deployments.csv", tmp_path)
    shutil.copy(t.DB.parent / "service_prices.csv", tmp_path)
    items = [
        item("56 sol ShortCo Inp Std Rg 1M Tokens", 4.9, start="2026-10-01"),
        item("56 sol ShortCo Inp Std Rg 1M Tokens", 5.1, start="2026-12-01"),  # newest wins
        item("56 sol ShortCo Inp Std Rg 1M Tokens", 9.9, start="2027-06-01"),  # not in effect yet
        item("6.3 astra ShortCo Inp Std DZ 1M Tokens", 9.6),  # new model: added, tagged with its zone
        item("Provisioned Managed Regional Unit", 2.5, "1/Hour", "Azure OpenAI", "Provisioned Managed Regional"),
        item("text-embedding-3-small-regional Tokens", 0.000025, "1K", "Azure OpenAI"),
        item("Mystery meter", 1.0),
    ]
    r = ap.apply(items, tmp_path, date(2026, 12, 24))
    assert r["items"] == 6 and r["unread_meters"] == ["Mystery meter"] and r["service_prices_updated"] == 2
    rows = list(__import__("csv").DictReader((tmp_path / "model_deployments.csv").open()))
    sol = next(x for x in rows if x["model"] == "gpt-5.6-sol" and x["deployment_type"] == "regional_standard")
    assert float(sol["price_input_per_1m"]) == 5.1 and sol["price_as_of"] == "2026-12-24"
    assert float(sol["price_output_per_1m"]) == 25.0  # untouched fields kept
    astra = next(x for x in rows if x["model"] == "gpt-6.3-astra")
    assert astra["data_zone"] == "apac" and astra["verified"] == "True"
    svc = (tmp_path / "service_prices.csv").read_text()
    assert "aoai_ptu,regional,hourly,PTU-hour,2.5,australiaeast,Azure Retail Prices API,True,2026-12-24" in svc
    assert (tmp_path / "retail_prices_raw.csv").exists()


class _Page(io.StringIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_fetch_follows_pages_only_on_the_api_host(monkeypatch, tmp_path):
    seen = []

    def opener(url, timeout):
        seen.append(url)
        if "page2" in url:
            return _Page(json.dumps({"Items": [item("56 sol ShortCo Opt Std Rg 1M Tokens", 25.0)], "NextPageLink":
                                     "https://evil.example/steal"}))  # fmt: skip
        return _Page(json.dumps({"Items": [item("56 sol ShortCo Inp Std Rg 1M Tokens", 5.0)],
                                 "NextPageLink": ap.API + "?page2"}))  # fmt: skip

    items = ap.fetch("australiaeast", opener)
    assert len(items) == 4 and not any("evil" in u for u in seen)  # 2 filters x 2 pages
    monkeypatch.setattr(ap, "DATA", tmp_path)
    assert ap.main(["--region", "Australia East!"], opener) == 2
    monkeypatch.setattr(ap, "apply", lambda items: {"items": len(items), "unread_meters": []})
    assert ap.main(["--region", "australiaeast"], opener) == 0


def test_pipeline_falls_back_to_shipped_reference_data(tmp_path, monkeypatch):
    from finops import pipeline

    for name in ("rate_card.csv", "allocation_map.csv", "capacity.csv", "llm_requests.csv", "focus_billing.csv"):
        shutil.copy(t.DB.parent / name, tmp_path)
    monkeypatch.setattr(pipeline, "DATA", tmp_path)
    pipeline.build(tmp_path / "f.duckdb")
    con = duckdb.connect(str(tmp_path / "f.duckdb"))
    assert con.execute("SELECT input_tpm_per_ptu FROM dim_ptu_specs WHERE model = 'gpt-5.6-sol'").fetchone() == (1200,)
    assert con.execute("SELECT COUNT(*) FROM dim_model_deployments").fetchone()[0] > 10
    con.close()


# --- traffic_profile: requests per minute and surge costs from monthly volume -------------------------
TRAFFIC = {"queries_month": 180_000, "surge_multiplier": 5, **PEAK, "model": "gpt-5.6-sol", "deployment": "regional",
           "region": "australiaeast"}  # fmt: skip


def test_traffic_profile_matches_the_hospital_review():
    d = t.traffic_profile(**TRAFFIC, surge_weeks=2)["data"]
    assert d["business_hours_queries"] == 126_000 and d["business_minutes_month"] == 13_200
    assert d["avg_rpm_business_hours"] == 9.55  # not 13.64: only 70% of queries fall in business hours
    assert d["peak_rpm"] == {"1.5x": 14.3, "2x": 19.1, "3x": 28.6}
    assert d["surge_peak_rpm"]["2x"] == 95.5 and d["surge_peak_rpm"]["3x"] == 143.2
    assert d["quota_tpm_at_highest_surge"] == {"input": 257_727, "output": 64_432, "peak_factor": "3x"}
    c = d["costs"]
    assert c["normal_month"] == 3645.0 and c["whole_month_at_surge"] == 18225.0
    assert c["extra_per_surge_week"] == {"30_day_month": 3402.0, "4.33_weeks_a_month": 3364.62}
    assert c["month_with_surge_weeks"] == 3645.0 + 2 * 3402.0
    assert "regional_standard price in australiaeast" in c["price_basis"]


def test_traffic_profile_feeds_ptu_sizing():
    peak = t.traffic_profile(**TRAFFIC)["data"]["surge_peak_rpm"]["2x"]
    d = t.ptu_vs_paygo(**HOSPITAL, deployment="regional", peak_rpm=peak, **PEAK)["data"]
    assert d["ptus"] == 360


def test_traffic_profile_volume_only_and_missing_price():
    d = t.traffic_profile(180_000, peak_factors=[2])["data"]
    assert d["peak_rpm"] == {"2x": 19.1} and "costs" not in d and "quota_tpm_at_highest_surge" not in d
    r = t.traffic_profile(**{**TRAFFIC, "model": "gpt-6.2-sol"})
    assert r["status"] == "partial" and r["data"]["costs"] is None and "no regional_standard price" in r["note"]


@pytest.mark.parametrize(
    "bad",
    [{"queries_month": 0}, {"business_hours_share": 1.5}, {"working_days": 40}, {"hours_per_day": 0},
     {"peak_factors": [0.5]}, {"surge_multiplier": 0.5}, {"surge_weeks": 6}, {"deployment": "moon"},
     {"input_tokens_per_request": None}, {"model": "made-up"}],
)  # fmt: skip
def test_traffic_profile_input_checks(bad):
    assert t.traffic_profile(**{**TRAFFIC, **bad})["status"] == "error"


def test_traffic_profile_over_mcp():
    d = mcp_server.traffic_profile(180_000, surge_multiplier=5, **PEAK, model="gpt-5.6-sol", deployment="regional",
                                   region="australiaeast")  # fmt: skip
    assert d["data"]["costs"]["normal_month"] == 3645.0
