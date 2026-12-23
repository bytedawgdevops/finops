"""Step 18: the daily watch and its findings memory. Offline tests use a fake agent; the two live tests
run the real agent (they need a model provider)."""

import asyncio
import json
import uuid

import pytest

from finops import agent, findings, pipeline, proposals, provider, tools, watch

ANOMALY = {"kind": "anomaly", "scope_type": "application", "scope": "intake-classifier", "topic": "2026-11-20"}
UNALLOC = {"kind": "allocation", "scope_type": "team", "scope": "Unallocated", "topic": "unallocated"}


@pytest.fixture(autouse=True)
def fresh_memory():
    findings.path().unlink(missing_ok=True)
    proposals.path().unlink(missing_ok=True)
    yield
    findings.path().unlink(missing_ok=True)
    proposals.path().unlink(missing_ok=True)


def rec(base, **kw):
    return findings.record_finding(
        **base, title="t", cause="c", recommendation="r", **{k: v for k, v in kw.items() if k != "run_id"},
        run_id=kw.get("run_id"),
    )  # fmt: skip


# --- memory -------------------------------------------------------------------------------------------
def test_same_problem_is_updated_not_duplicated():
    assert rec(ANOMALY)["data"]["outcome"] == "new"
    assert rec({**ANOMALY, "scope": " Intake-Classifier "})["data"]["outcome"] == "already_open"  # key normalised
    f = findings.list_findings()["data"]["findings"]
    assert len(f) == 1 and f[0]["times_seen"] == 2 and f[0]["first_seen"] == "2026-11-30"  # dated by the data


def test_resolve_then_recur_reopens():
    fid = rec(ANOMALY)["data"]["finding_id"]
    assert findings.resolve_finding(fid, "volume back to normal")["data"]["outcome"] == "resolved"
    assert findings.list_findings("open")["data"]["count"] == 0
    assert findings.resolve_finding(fid, "again")["data"]["outcome"] == "already_resolved"
    assert rec(ANOMALY)["data"]["outcome"] == "reopened"
    assert findings.list_findings("open")["data"]["findings"][0]["resolution"] is None


def test_finding_validation():
    assert rec({**ANOMALY, "kind": "gossip"})["status"] == "error"
    assert rec({**ANOMALY, "scope_type": "galaxy"})["status"] == "error"
    assert findings.record_finding(**ANOMALY, title=" ", cause="c", recommendation="r")["status"] == "error"
    assert findings.record_finding(**ANOMALY, title="x" * 700, cause="c", recommendation="r")["status"] == "error"
    assert findings.resolve_finding("nope", "gone")["status"] == "error"
    assert findings.list_findings("maybe")["status"] == "error"


# Memory is a separate file: the nightly rebuild leaves it alone, and the curated store stays read-only
def test_memory_survives_rebuild_and_is_separate():
    rec(ANOMALY)
    assert findings.path().name == "findings.duckdb" and findings.path() != tools.DB
    pipeline.build()
    assert findings.list_findings()["data"]["count"] == 1


# --- agent wiring ------------------------------------------------------------------------------------
def test_only_watch_mode_can_write(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_FOUNDRY_API_KEY", "dummy")
    qa = agent._options(agent.Run("r1", "qa"))
    assert "findings" not in qa.mcp_servers and not any("findings" in t for t in qa.allowed_tools)
    w = agent._options(agent.Run("r2", "watch"))
    assert set(w.mcp_servers) == {"finops", "findings", "actions"}
    assert {f"mcp__findings__{t}" for t in agent.FINDINGS_TOOLS} <= set(w.allowed_tools)
    env = w.mcp_servers["findings"]["env"]
    assert env["FINOPS_RUN_ID"] == "r2" and not any("ANTHROPIC" in k or "FOUNDRY" in k for k in env)
    assert "Standing goal" in w.system_prompt and "Standing goal" not in qa.system_prompt
    assert w.max_budget_usd == agent.BUDGETS["watch"]["usd"]


# --- the runner, with a fake agent that does what the real one is instructed to do -------------------
def fake_agent(record=(), resolve=(), bad_figure=False):
    async def ask(prompt, mode="qa", event_file=None):
        assert mode == "watch" and "latest data date" in prompt
        run = agent.Run(str(uuid.uuid4()), mode, ending="success", answer="1 new, 0 still open, 0 resolved")
        run.provider = {"provider": "fake"}

        def call(name, args, result):
            run.tool_calls.append({"tool": name, "input": args})
            run.tool_texts.append(json.dumps(result, default=str))
            return result

        call("mcp__findings__list_findings", {}, findings.list_findings())
        anomalies = call("mcp__finops__detect_anomalies", {}, tools.detect_anomalies("2026-11-17", "2026-11-30"))
        a = next(x for x in anomalies["data"]["anomalies"] if x["dimension"] == "intake-classifier")
        for base in record:
            cause = f"Requests rose to drive cost to {a['actual']} against an expected {a['expected']}."
            if bad_figure:
                cause += " Roughly 9,999.99 a month at risk."
            args = {**base, "title": "Intake classifier cost spike", "cause": cause,
                    "recommendation": "Check the caller that sent the extra requests.", "currency": "USD"}  # fmt: skip
            call(watch.RECORD, args, findings.record_finding(**args, run_id=run.run_id))
        for fid in resolve:
            call("mcp__findings__resolve_finding", {}, findings.resolve_finding(fid, "no longer shows", run.run_id))
        return run

    return ask


def test_first_run_records_second_run_has_no_duplicates():
    s1, md1 = asyncio.run(watch.run_watch(ask=fake_agent(record=[ANOMALY, UNALLOC])))
    assert len(s1["new"]) == 2 and not s1["still_open"] and md1.exists()
    assert "## New" in md1.read_text() and "Intake classifier cost spike" in md1.read_text()
    s2, md2 = asyncio.run(watch.run_watch(ask=fake_agent(record=[ANOMALY, UNALLOC])))
    assert s2["new"] == [] and len(s2["still_open"]) == 2
    assert all(f["times_seen"] == 2 for f in s2["still_open"])


def test_follow_up_resolves():
    asyncio.run(watch.run_watch(ask=fake_agent(record=[ANOMALY, UNALLOC])))
    unalloc = findings.key(**UNALLOC)
    s, md = asyncio.run(watch.run_watch(ask=fake_agent(record=[ANOMALY], resolve=[unalloc])))
    assert [f["finding_id"] for f in s["resolved"]] == [unalloc] and len(s["still_open"]) == 1
    assert "## Resolved" in md.read_text()


# A figure no tool returned is flagged for review, never published as checked
def test_untraceable_figure_is_flagged():
    s, md = asyncio.run(watch.run_watch(ask=fake_agent(record=[ANOMALY], bad_figure=True)))
    assert len(s["needs_review"]) == 1 and "9999.99" in s["needs_review"][0]["review_note"]
    assert "Needs review" in md.read_text()
    clean, _ = asyncio.run(watch.run_watch(ask=fake_agent(record=[UNALLOC])))
    assert all(f["finding_id"] != findings.key(**UNALLOC) for f in clean["needs_review"])


def test_cli_exit_codes(monkeypatch, capsys):
    assert watch.main(["--days", "0"]) == 2
    assert watch.main([], ask=fake_agent(record=[ANOMALY])) == 0
    for v in ("CLAUDE_CODE_USE_FOUNDRY", "ANTHROPIC_FOUNDRY_RESOURCE", "ANTHROPIC_API_KEY", *provider.AUTH_ORDER):
        monkeypatch.delenv(v, raising=False)
    assert watch.main([]) == 1 and "not set up" in capsys.readouterr().err  # stops before any model call


# --- live: the real agent ----------------------------------------------------------------------------
live = pytest.mark.skipif(not provider.configured(), reason="needs a model provider (Foundry or Anthropic)")


@pytest.mark.live
@live
def test_live_watch_finds_planted_spike_and_does_not_repeat():
    s1, _ = asyncio.run(watch.run_watch())
    assert s1["ending"] == "success"
    spike = [f for f in s1["new"] if f["kind"] == "anomaly" and f["scope"].lower() == "intake-classifier"]
    assert spike and spike[0]["topic"] == "2026-11-20"
    assert any(w in spike[0]["cause"].lower() for w in ("request", "volume"))
    assert not s1["needs_review"]
    s2, _ = asyncio.run(watch.run_watch())
    assert s2["new"] == [] and len(s2["still_open"]) >= len(s1["new"])
