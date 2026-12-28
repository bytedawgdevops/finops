"""Approved model switch: verify and suggest, approve, then a new deployment next to the current one.
Offline: Azure Resource Manager is a fake session."""

import pytest

from finops import azure_deploy, executor, proposals

APPROVER = "bytedawgdevops"
NOTE = {"rationale": "Cheaper model passes the eval.", "risk": "Quality.", "rollback": "Point the app back."}
SWITCH = {"from_model": "gpt-6.2-sol", "to_model": "gpt-6.1-terra"}  # gpt-6.1-terra scored 0.94, bar 0.92
RID = (
    "/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/rg-ai-sample"
    "/providers/Microsoft.CognitiveServices/accounts/aoai-sample"
)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for v in ("ACTIONS_ENABLED", "NOTIFY_ENABLED", "TEAMS_WEBHOOK_URL", "FINOPS_GOALS"):
        monkeypatch.delenv(v, raising=False)
    proposals.path().unlink(missing_ok=True)
    yield
    proposals.path().unlink(missing_ok=True)


class Resp:
    def __init__(self, code, body=None):
        self.status_code, self._body, self.text = code, body or {}, str(body or "")

    def json(self):
        return self._body


class FakeArm:
    """Records every call. The current deployment exists; the new one appears after PUT."""

    def __init__(self, states=("Creating", "Succeeded"), put_code=201, current_code=200):
        self.calls, self.states, self.put_code, self.current_code, self.created = (
            [],
            list(states),
            put_code,
            current_code,
            False,
        )
        self.current = {"sku": {"name": "GlobalStandard", "capacity": 50}, "properties": {
            "model": {"format": "OpenAI", "name": "gpt-6.2-sol"}, "raiPolicyName": "Microsoft.DefaultV2"}}  # fmt: skip

    def get(self, url, params=None, timeout=None):
        self.calls.append(("GET", url, params))
        if url.endswith("/deployments/triage-chat"):
            return Resp(self.current_code, self.current)
        if not self.created:
            return Resp(404)
        state = self.states.pop(0) if len(self.states) > 1 else self.states[0]
        return Resp(200, {"properties": {"provisioningState": state}})

    def put(self, url, params=None, json=None, timeout=None):
        self.calls.append(("PUT", url, json))
        self.created = self.put_code in (200, 201)
        return Resp(self.put_code, {"error": "quota"} if not self.created else {})


def propose_and_approve():
    r = proposals.propose_change("switch_model", "triage-assistant", SWITCH, **NOTE)
    assert r["status"] == "ok", r
    pid = r["data"]["proposal_id"]
    assert proposals.decide(pid, "approve", APPROVER, proposals.get(pid)["payload_hash"][:12])["status"] == "ok"
    return pid


def test_proposal_is_verified_and_binds_the_target():
    r = proposals.propose_change("switch_model", "triage-assistant", SWITCH, **NOTE)
    assert r["data"]["proposal_status"] == "proposed" and r["data"]["tier"] == "approval"
    p = proposals.get(r["data"]["proposal_id"])
    assert p["params"]["resource_id"] == RID and p["params"]["current_deployment"] == "triage-chat"
    assert p["params"]["new_deployment"] == "triage-chat-gpt-6.1-terra"
    # what the agent passes can't redirect it: the target always comes from goals.toml
    sneaky = {**SWITCH, "to_model": "gpt-6-luna", "resource_id": "/subscriptions/x/evil"}
    assert proposals.propose_change("switch_model", "triage-assistant", sneaky, **NOTE)["status"] == "error"  # 0.81


def test_no_switch_before_approval(monkeypatch):
    monkeypatch.setenv("ACTIONS_ENABLED", "true")
    proposals.propose_change("switch_model", "triage-assistant", SWITCH, **NOTE)
    arm, sent = FakeArm(), []
    r = executor.run(lambda *a, **k: sent.append(a) or {"status": "ok"}, session=arm)
    assert r["applied"] == [] and arm.calls == [] and sent == []


def test_dry_run_only_plans():
    pid = propose_and_approve()
    arm = FakeArm()
    r = executor.run(lambda *a, **k: {"status": "ok"}, session=arm)
    assert arm.calls == [] and "Create deployment triage-chat-gpt-6.1-terra" in r["dry_run"][0]["step"]
    assert proposals.get(pid)["status"] == "approved"


def test_approved_switch_creates_a_new_deployment_and_keeps_the_old(monkeypatch):
    monkeypatch.setenv("ACTIONS_ENABLED", "true")
    monkeypatch.setattr(azure_deploy.time, "sleep", lambda s: None)
    pid = propose_and_approve()
    arm, sent = FakeArm(), []
    r = executor.run(lambda *a, **k: sent.append(a) or {"status": "ok"}, session=arm)
    assert r["applied"] == [pid] and proposals.get(pid)["status"] == "done"
    puts = [c for c in arm.calls if c[0] == "PUT"]
    assert len(puts) == 1 and puts[0][1].endswith("/deployments/triage-chat-gpt-6.1-terra")
    body = puts[0][2]
    assert body["sku"] == {"name": "GlobalStandard", "capacity": 50}  # same deployment type and capacity
    assert body["properties"]["model"] == {"format": "OpenAI", "name": "gpt-6.1-terra", "version": "2026-10-26"}
    assert body["properties"]["raiPolicyName"] == "Microsoft.DefaultV2"
    assert all(c[2] == {"api-version": "2025-06-01"} for c in arm.calls if c[0] == "GET")
    assert not any(c[0] != "GET" and c[1].endswith("/deployments/triage-chat") for c in arm.calls)  # old untouched
    title, lines = sent[0][0], " ".join(sent[0][1])
    assert "triage-assistant" in title and "Repoint triage-assistant from triage-chat" in lines and "roll back" in lines
    assert executor.run(lambda *a, **k: {"status": "ok"}, session=FakeArm())["applied"] == []  # never twice


@pytest.mark.parametrize(
    ("arm", "status"),
    [
        (FakeArm(put_code=409), "failed"),
        (FakeArm(current_code=404), "failed"),
        (FakeArm(states=("Failed",)), "failed"),
        (FakeArm(states=("Creating",)), "unknown"),  # still creating after the wait: a person checks
    ],
)
def test_failures_are_recorded_and_not_retried(monkeypatch, arm, status):
    monkeypatch.setenv("ACTIONS_ENABLED", "true")
    monkeypatch.setattr(azure_deploy.time, "sleep", lambda s: None)
    pid = propose_and_approve()
    sent = []
    r = executor.run(lambda *a, **k: sent.append(a) or {"status": "ok"}, session=arm)
    assert r[status] == [pid] and sent == []
    assert proposals.get(pid)["status"] == ("failed" if status == "failed" else "unknown")


def test_existing_new_deployment_is_never_overwritten():
    arm = FakeArm()
    arm.created = True
    r = azure_deploy.create_switch_deployment(RID, "triage-chat", "triage-chat-gpt-6.1-terra", "m", None, session=arm)
    assert r["status"] == "failed" and "already exists" in r["error"]
    assert not any(c[0] == "PUT" for c in arm.calls)


def test_targets_are_validated(tmp_path, monkeypatch):
    assert azure_deploy.target_problem(None).startswith("goals.toml has no deployment")
    assert "resource_id" in azure_deploy.target_problem({"resource_id": "https://evil.example", "name": "x1"})
    assert "unknown field" in azure_deploy.target_problem({"resource_id": RID, "name": "a1", "key": "k"})
    assert "deployment.name" in azure_deploy.target_problem({"resource_id": RID, "name": "../x"})
    assert azure_deploy.target_problem({"resource_id": RID, "name": "triage-chat"}) is None
    bad = azure_deploy.create_switch_deployment("/bad", "triage-chat", "n1", "m", None, session=FakeArm())
    assert bad["status"] == "failed"
    assert len(azure_deploy.new_deployment_name("x" * 60, "gpt-6.1-terra")) == 64
    g = tmp_path / "goals.toml"
    g.write_text('[apps.triage-assistant]\nallowed_actions = ["switch_model"]\n')  # no deployment target
    monkeypatch.setenv("FINOPS_GOALS", str(g))
    r = proposals.propose_change("switch_model", "triage-assistant", SWITCH, **NOTE)
    assert r["status"] == "error" and "no deployment" in r["message"]
    g.write_text('[defaults]\ndeployment = {resource_id = "x", name = "y"}\n')
    from finops import goals

    assert goals.load()["problems"] == ["defaults: deployment belongs to an application"]


def test_deprecated_target_is_rejected(monkeypatch):
    from finops import tools

    monkeypatch.setattr(tools, "_lifecycle", lambda con, m: {"lifecycle": "Deprecated", "version": "1"})
    r = proposals.propose_change("switch_model", "triage-assistant", SWITCH, **NOTE)
    assert r["status"] == "error" and "Deprecated" in r["message"]
