"""Advisory-only restrictions: the agent reports and recommends; people approve, select, deploy and budget.
All offline."""

import re
from pathlib import Path
from urllib.parse import urlparse

import pytest

from finops import actions, actions_server, agent, executor, goals, guidance, proposals

ROOT = Path(__file__).resolve().parent.parent
APPROVER = "bytedawgdevops"
NOTE = {"rationale": "Spend is up 40% on last week.", "risk": "Low.", "rollback": "Restore the old setting."}


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for v in ("ACTIONS_ENABLED", "NOTIFY_ENABLED", "TEAMS_WEBHOOK_URL", "FINOPS_GOALS"):
        monkeypatch.delenv(v, raising=False)
    proposals.path().unlink(missing_ok=True)
    yield
    proposals.path().unlink(missing_ok=True)


def budget_proposal():
    params = {"scope_type": "application", "scope": "triage-assistant", "amount": 1500.0, "thresholds": [80, 100]}
    return proposals.propose_change("set_budget_alert", "triage-assistant", params, **NOTE)["data"]["proposal_id"]


def approve(pid, by=APPROVER):
    return proposals.decide(pid, "approve", by, proposals.get(pid)["payload_hash"][:12])


# --- no automatic approval ------------------------------------------------------------------------------
def test_no_automatic_tier():
    assert actions.TIERS == ("approval", "recommend", "human")
    assert {a["tier"] for a in actions.ACTIONS.values()} <= set(actions.TIERS)
    assert actions.APPLIED_BY_PEOPLE == {"set_budget_alert", "change_deployment_tier", "purchase_reservation"}
    assert actions.tier("switch_model") == "approval"  # runs only after a named approver approves


def test_every_proposal_waits_for_an_approver():
    for action, params in (("notify", {"message": "m"}), ("open_ticket", {"title": "t", "body": "b"})):
        r = proposals.propose_change(action, "doc-summariser", params, **NOTE)
        assert r["data"]["proposal_status"] == "proposed"
    budget_proposal()
    c = proposals.con()
    assert c.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0  # nothing decided for anyone
    assert {s for (s,) in c.execute("SELECT status FROM proposals").fetchall()} == {"proposed"}
    c.close()


def test_only_named_approvers_can_approve(tmp_path, monkeypatch):
    pid = budget_proposal()
    assert approve(pid, "Someone Else")["status"] == "error"
    assert approve(pid, "policy:auto")["status"] == "error"
    assert approve(pid)["data"]["proposal_status"] == "approved"
    assert goals.get_goals()["data"]["approvers"] == [APPROVER]
    empty = tmp_path / "goals.toml"
    empty.write_text("[defaults]\nowner = 'x'\n")  # no [policy]: nobody can approve
    monkeypatch.setenv("FINOPS_GOALS", str(empty))
    other = proposals.propose_change("notify", "x", {"message": "m"}, **NOTE)["data"]["proposal_id"]
    assert approve(other)["status"] == "error"


def test_goals_policy_is_checked(tmp_path, monkeypatch):
    bad = tmp_path / "goals.toml"
    bad.write_text('[policy]\napprovers = ["policy:auto"]\nauto_approve = true\n')
    monkeypatch.setenv("FINOPS_GOALS", str(bad))
    g = goals.load()
    assert len(g["problems"]) == 2 and g["approvers"] == []  # a bad edit never adds approvers
    bad.write_text('[policy]\napprovers = "everyone"\n')
    assert goals.load()["problems"] == ["policy: approvers must be a list of names"]


def test_executor_ignores_policy_approvals(monkeypatch):
    """An approval written by a policy (for example a row left from the old automatic tier) is never run."""
    monkeypatch.setenv("ACTIONS_ENABLED", "true")
    sent = []
    pid = proposals.propose_change("notify", "doc-summariser", {"message": "m"}, **NOTE)["data"]["proposal_id"]
    c = proposals.con()
    h = proposals.get(pid, c)["payload_hash"]
    c.execute("UPDATE proposals SET status = 'approved' WHERE proposal_id = ?", [pid])
    c.execute("INSERT INTO decisions VALUES (?, 'approve', 'policy:auto', ?, 'auto tier', now())", [pid, h])
    c.close()
    r = executor.run(lambda *a, **k: sent.append(a) or {"status": "ok"})
    assert r["held"] == [pid] and sent == [] and proposals.get(pid)["status"] == "needs_review"


# --- no automatic budgets or Azure changes ---------------------------------------------
def test_recommendations_are_never_applied(monkeypatch):
    monkeypatch.setenv("ACTIONS_ENABLED", "true")
    sent = []
    pid = budget_proposal()
    approve(pid)
    r = executor.run(lambda *a, **k: sent.append(a) or {"status": "ok"})
    assert r["applied"] == [] and sent == [] and "by hand" in r["skipped"][0]["reason"]
    assert proposals.get(pid)["status"] == "approved"  # waits for a person to apply and mark it
    for action in actions.APPLIED_BY_PEOPLE:
        status, detail = executor._apply({"action": action, "application": "x", "params": {}}, send=None)
        assert status == "skipped" and "by hand" in detail["reason"]
    assert not executor.LIVE_HANDLERS & actions.APPLIED_BY_PEOPLE


def test_agent_has_no_tool_that_approves_or_changes_azure():
    tools = set(agent.TOOL_NAMES) | set(agent.ACTIONS_TOOLS) | set(agent.FINDINGS_TOOLS)
    assert not {t for t in tools if re.search(r"approve|decide|apply|deploy|switch|set_budget|purchase", t)}
    assert not any(hasattr(actions_server, n) for n in ("decide", "approve", "mark_applied"))


def test_prompt_states_scope_and_limits():
    p = agent.SYSTEM_PROMPT
    for phrase in (
        "advisory only",
        "model recommendations",
        "budgeting",
        "project planning",
        "documentation",
        "FinOps Foundation",
        "outside what you do",
        "approve anything",
        "select or switch a model on your own",
        "Only after a named approver approves",
        "deploy to staging or production",
        "set or approve a budget",
    ):
        assert phrase in p, phrase
    assert "approved automatically" in agent.ACT_PROMPT


# --- no automatic deployment ----------------------------------------------------------------------------
def job(name: str) -> str:
    wf = (ROOT / ".github/workflows/pipeline.yml").read_text()
    m = re.search(rf"^  {name}:\n(.*?)(?=^  [a-z-]+:\n|\Z)", wf, re.S | re.M)
    assert m, name
    return m.group(1)


def test_deploys_are_manual_only():
    wf = (ROOT / ".github/workflows/pipeline.yml").read_text()
    assert "options: [none, staging, production]" in wf and "default: none" in wf
    for name, target in (("deploy-staging", "inputs.target == 'staging'"), ("deploy-production", None)):
        cond = job(name).split("runs-on:")[0]
        assert "github.event_name == 'workflow_dispatch'" in cond and "refs/heads/main" in cond
        assert "'push'" not in cond
        if target:
            assert target in cond
    assert "inputs.target == 'production'" in job("deploy-production").split("runs-on:")[0]
    assert "environment: staging" in job("deploy-staging") and "environment: production" in job("deploy-production")


# --- framework guidance -----------------------------------------------------------------------------------
def test_guidance_topics_and_sources():
    listing = guidance.framework_guidance()
    assert listing["status"] == "ok" and "infrastructure" in listing["data"]["topics"]
    for topic in listing["data"]["topics"]:
        for p in guidance.framework_guidance(topic)["data"]["practices"]:
            assert urlparse(p["source"]).hostname in ("www.finops.org", "learn.microsoft.com")
            assert p["framework"] in ("FinOps Foundation", "Microsoft") and p["source_title"]
            assert set(p["tools"]) <= set(agent.TOOL_NAMES), p["tools"]
            assert len(p["practice"]) < 400
    assert guidance.framework_guidance("crypto")["status"] == "error"
    assert "framework_guidance" in agent.TOOL_NAMES
