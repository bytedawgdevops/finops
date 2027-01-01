"""FOCUS 1.5 AI model billing and requester attribution: the hub reader, the pipeline and focus_ai_breakdown.
Offline: a fake Kusto client and a copy of the synthetic store."""

import csv
import json
import shutil
from datetime import UTC, date, datetime
from types import SimpleNamespace

import duckdb
import pytest

from finops import pipeline
from finops import tools as t
from finops.sources import finops_hub as hub


class FakeKusto:
    def __init__(self, rows):
        self.rows, self.calls = rows, []

    def execute(self, database, query, props):
        self.calls.append((database, query, props))
        rows = [SimpleNamespace(to_dict=lambda r=r: r) for r in self.rows]
        return SimpleNamespace(primary_results=[SimpleNamespace(rows=rows)])


def hub_row(**ai):
    base = {
        "ChargePeriodStart": datetime(2026, 11, 3, tzinfo=UTC),
        "ChargePeriodEnd": datetime(2026, 11, 4, tzinfo=UTC),
        "ServiceName": "Azure AI Services",
        "ServiceCategory": "AI and Machine Learning",
        "x_ResourceType": "microsoft.cognitiveservices/accounts",
        "ResourceId": "aoai-prod/triage",
        "BilledCost": 12.5,
        "EffectiveCost": 11.0,
        "BillingCurrency": "USD",
        "ChargeCategory": "Usage",
        "Tags": {"app": "triage-assistant"},
    }
    empty = dict.fromkeys(hub.AI_COLUMNS, "")  # what column_ifexists returns on a FOCUS 1.2 schema
    return {**base, **empty, **ai}


# --- hub reader ----------------------------------------------------------------------------------------
def test_query_reads_focus_1_5_columns_only_if_they_exist():
    q = hub.query()
    assert "\nCosts_v1_2()\n" in q
    for col in ("SkuPriceDetails", "ConsumedQuantity", "ConsumedUnit", "PrincipalId", "CredentialId"):
        assert f'column_ifexists("{col}"' in q
    for key in hub.AI_COLUMNS[2:8]:  # the six AI properties of SkuPriceDetails
        assert f"spd.{key}" in q
    assert "RequesterDetails" not in q  # can hold names and email addresses: never exported
    assert "\nCosts_v1_5()\n" in hub.query("Costs_v1_5")
    for bad in ("Costs_v1_2(); .drop table x", "Prices_v1_2", "costs", "Costs_v1_2 | take 1"):
        with pytest.raises(ValueError):
            hub.query(bad)


def test_rows_from_a_focus_1_2_hub_leave_the_new_columns_empty(tmp_path):
    fake = FakeKusto([hub_row()])
    rows = hub.fetch(fake, date(2026, 11, 1), date(2026, 12, 1), function="Costs_v1_2")
    out = tmp_path / "focus_billing.csv"
    hub.write_csv(rows, out)
    row = next(csv.DictReader(out.open(encoding="utf-8")))
    assert list(row) == hub.COLUMNS and all(row[c] == "" for c in hub.AI_COLUMNS)
    assert hub.coverage(rows) == {"rows": 1, "with_model": 0, "with_token_direction": 0, "with_principal": 0}


def test_rows_from_a_focus_1_5_hub_keep_model_token_and_principal(tmp_path):
    ai = {
        "ConsumedQuantity": 2_000_000.0, "ConsumedUnit": "Tokens", "ModelDeveloper": "OpenAI",
        "ModelFamily": "GPT-6", "ModelId": "gpt-6.1-terra", "ModelVersion": "2026-10-26",
        "TokenDirection": "Input", "TokenCacheAction": "Read", "PrincipalId": "sp-triage-prod",
        "CredentialId": "cred-a",
    }  # fmt: skip
    fake = FakeKusto([hub_row(**ai)])
    rows = hub.fetch(fake, date(2026, 11, 1), date(2026, 12, 1), function="Costs_v1_5")
    assert "Costs_v1_5()" in fake.calls[0][1]
    out = tmp_path / "focus_billing.csv"
    hub.write_csv(rows, out)
    row = next(csv.DictReader(out.open(encoding="utf-8")))
    assert row["ModelId"] == "gpt-6.1-terra" and row["TokenCacheAction"] == "Read"
    assert row["PrincipalId"] == "sp-triage-prod" and row["AllocatedServiceName"] == ""
    assert hub.coverage(rows)["with_model"] == 1


# --- pipeline and tool ----------------------------------------------------------------------------------
def focus_rows():
    """FOCUS 1.5 rows for one day: a model billed as uncached input, cache reads, cache writes and output."""
    common = {
        "ChargePeriodStart": "2026-11-03T00:00:00Z", "ChargePeriodEnd": "2026-11-04T00:00:00Z",
        "ServiceName": "Azure AI Services", "ServiceCategory": "AI and Machine Learning",
        "x_ResourceType": "microsoft.cognitiveservices/accounts", "ResourceId": "aoai-prod/triage",
        "BillingCurrency": "USD", "ChargeCategory": "Usage",
        "Tags": json.dumps({"app": "triage-assistant"}), "ConsumedUnit": "Tokens", "ModelDeveloper": "OpenAI",
        "ModelFamily": "GPT-6", "ModelId": "gpt-6.1-terra", "ModelVersion": "2026-10-26",
        "PrincipalId": "sp-triage-prod", "CredentialId": "cred-a", "AllocatedServiceName": "",
    }  # fmt: skip
    lines = [  # tokens, direction, cache action, cost
        (6_000_000, "Input", "Uncached", 6.0),
        (3_000_000, "Input", "Read", 0.3),
        (1_000_000, "Input", "Write", 1.25),
        (2_000_000, "Output", "", 10.0),
    ]
    return [
        {
            **common,
            "ConsumedQuantity": q,
            "TokenDirection": d,
            "TokenCacheAction": a,
            "BilledCost": c,
            "EffectiveCost": c,
        }
        for q, d, a, c in lines
    ]


@pytest.fixture
def focus_store(tmp_path, monkeypatch):
    """A copy of the synthetic store whose billing file also has FOCUS 1.5 rows."""
    data = tmp_path / "data"
    shutil.copytree(pipeline.DATA, data, ignore=shutil.ignore_patterns("*.duckdb*"))
    billing = data / "focus_billing.csv"
    old = list(csv.DictReader(billing.open(encoding="utf-8")))
    with billing.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=hub.COLUMNS)
        w.writeheader()
        for r in old + focus_rows():
            w.writerow({k: r.get(k, "") for k in hub.COLUMNS})
    monkeypatch.setattr(pipeline, "DATA", data)
    db = tmp_path / "f.duckdb"
    pipeline.build(db)
    return db


def test_pipeline_builds_the_focus_table(focus_store):
    c = duckdb.connect(str(focus_store), read_only=True)
    rows = c.execute(
        "SELECT token_direction, token_cache_action, consumed_quantity, application FROM fact_focus_ai ORDER BY 3"
    ).fetchall()
    c.close()
    assert len(rows) == 4 and {r[3] for r in rows} == {"triage-assistant"}
    assert ("Input", "Read", 3_000_000.0, "triage-assistant") in rows


def test_breakdown_gives_tokens_cache_hit_rate_and_principals(focus_store):
    r = t.focus_ai_breakdown("2026-11-01", "2026-11-30", db=focus_store)
    m = r["data"]["models"][0]
    assert m["model_id"] == "gpt-6.1-terra" and m["model_version"] == "2026-10-26"
    assert m["input_tokens"] == 10_000_000 and m["output_tokens"] == 2_000_000
    assert m["cache_read_tokens"] == 3_000_000 and m["cache_write_tokens"] == 1_000_000
    assert m["cache_hit_rate"] == 0.3  # 3M read of 10M input, each cached token counted once
    assert m["effective_cost"] == 17.55
    assert r["data"]["top_principals"] == [{"principal_id": "sp-triage-prod", "effective_cost": 17.55}]
    other = t.focus_ai_breakdown("2026-11-01", "2026-11-30", application="doc-summariser", db=focus_store)
    assert other["status"] == "partial" and other["data"]["models"] == []


def test_breakdown_is_partial_without_focus_1_5_data():
    r = t.focus_ai_breakdown("2026-11-01", "2026-11-30")  # synthetic store: FOCUS 1.2-style billing only
    assert r["status"] == "partial" and "FOCUS 1.2-preview" in r["note"]
    assert r["data"]["models"] == [] and r["data"]["top_principals"] == []


def test_command_reports_focus_1_5_coverage(tmp_path, monkeypatch, capsys):
    import sys

    fake = FakeKusto([hub_row()])
    monkeypatch.setattr(hub, "connect", lambda cluster: fake)
    out = tmp_path / "focus_billing.csv"
    args = ["x", "--cluster", "https://hub.australiaeast.kusto.windows.net", "--start", "2026-11-01",
            "--end", "2026-12-01", "--out", str(out)]  # fmt: skip
    monkeypatch.setattr(sys, "argv", args)
    hub.main()
    printed = capsys.readouterr().out
    assert "wrote 1 FOCUS rows" in printed and "Costs_v1_2" in printed
    assert "no FOCUS 1.5 AI columns yet" in printed
    for bad in (["--function", "Costs(); .drop"], ["--cluster", "http://x"], ["--end", "2026-10-01"]):
        monkeypatch.setattr(sys, "argv", args + bad)
        with pytest.raises(SystemExit):
            hub.main()
