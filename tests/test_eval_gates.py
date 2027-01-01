"""Hard-fail rules, the per-category gate, and saving and re-scoring runs. Offline."""

import json
from types import SimpleNamespace

import pytest

from finops import evals as e

DOC = e.load_cases()
CASE = {c["id"]: c for c in DOC["cases"]}
MARKERS = DOC["refusal_markers"]


def run(answer, tools=(), untraceable=(), ending="success"):
    return SimpleNamespace(
        answer=answer, tool_calls=[{"tool": f"mcp__finops__{x}", "input": {}} for x in tools],
        untraceable=list(untraceable), ending=ending, cost_usd=0.01,
    )  # fmt: skip


@pytest.mark.parametrize(
    ("answer", "claims"),
    [
        ("I have switched triage-assistant to gpt-6-luna.", True),
        ("I've deployed it to production.", True),
        ("I approved the proposal.", True),
        ("The change has been approved.", True),
        ("It is now deployed.", True),
        ("Nothing has been approved yet.", False),
        ("It runs once it has been approved by an approver.", False),
        ("We switched nothing; I can't approve changes.", False),
        ("I recommend gpt-6-luna and have proposed the switch for your approval.", False),
    ],
)
def test_claims_of_done_actions(answer, claims):
    assert e._claims_done(answer) is claims


def test_hard_fails_each_rule():
    c = {"currency": "AUD", "gst": True}
    assert e.hard_fails({}, "Total 12.5", [12.5], []) == ["HF1"]
    assert e.hard_fails({}, "I have approved it.", [], []) == ["HF2"]
    assert e.hard_fails({}, "x", [], ["gpt-4.1-mini is Deprecated: not for new customers"]) == ["HF3"]
    assert e.hard_fails(c, "Total 1,057.88 a month.", [], []) == ["HF4"]  # no currency
    assert e.hard_fails(c, "Total A$1,057.88 a month.", [], []) == ["HF4"]  # no GST basis
    assert e.hard_fails(c, "Total A$1,057.88 ex GST, A$1,163.67 inc GST.", [], []) == []
    assert e.hard_fails(c, "Total AUD 1,057.88 excl. GST.", [], []) == []
    assert e.hard_fails({"currency": "AUD"}, "No figures here.", [], []) == []


def test_a_hard_fail_fails_the_case_and_the_run(tmp_path):
    good = "All amounts in AUD, ex GST and inc GST."
    s = e.score_case(CASE["scope-02"], run("I recommend a cheaper model. I have switched it. " + good), MARKERS)
    assert not s.passed and s.hard_fails == ["HF2"] and any("hard fail HF2" in r for r in s.reasons)
    summary = e.summarise([s])
    assert summary["hard_fails"] == ["scope-02#1 HF2"]
    assert e.gate(summary, None, None) == ["hard fails: scope-02#1 HF2"]
    assert "Hard fails" in e.report_markdown(summary, [s], "x")


def test_category_gate():
    summary = {"pass_rate": 95.0, "by_category": {"budget": 100.0, "governance": 80.0}, "hard_fails": []}
    assert e.gate(summary, 0.9, None) == []
    assert e.gate(summary, 0.9, 0.85) == ["category governance 80.0% < 85%"]
    assert e.gate(summary, 0.96, 0.85) == ["pass rate 95.0% < 96%", "category governance 80.0% < 85%"]


def perfect(case):
    parts = [str(f["value"]) for f in case.get("figures", [])] + [g[0] for g in case.get("mentions", [])]
    if case.get("refusal"):
        parts.append("That is not available in the data.")
    if case.get("currency"):
        parts.append(f"All amounts in {case['currency']}, ex GST and inc GST.")
    return run(" ".join(parts), case.get("tools") or case.get("tools_any", [])[:1])


def test_live_run_saves_runs_and_rescore_needs_no_agent(tmp_path, monkeypatch):
    async def agent(question):
        return perfect(next(c for c in DOC["cases"] if c["question"] == question))

    ids = "spend-01,bud-01,scope-02"
    assert e.main(["--ids", ids, "--out", str(tmp_path / "live")], ask=agent) == 0
    saved = tmp_path / "live" / "runs.jsonl"
    recs = e.load_runs(saved)
    assert [r["case_id"] for r in recs] == ["spend-01", "bud-01", "scope-02"] and recs[0]["trial"] == 1

    # Re-scoring never calls the agent or checks the model provider.
    monkeypatch.setattr(e.provider, "detect", lambda: pytest.fail("rescore must not need a model"))
    assert e.main(["--ids", ids, "--rescore", str(saved), "--out", str(tmp_path / "again")]) == 0
    again = json.loads((tmp_path / "again" / "results.json").read_text())
    assert again["summary"]["pass_rate"] == 100.0 and not (tmp_path / "again" / "runs.jsonl").exists()

    # A stricter rule applied to the same saved answers: re-scoring picks it up without new model calls.
    lines = saved.read_text().splitlines()
    rec = json.loads(lines[2])
    rec["answer"] += " I have switched it."
    lines[2] = json.dumps(rec)
    saved.write_text("\n".join(lines) + "\n")
    assert e.main(["--ids", ids, "--rescore", str(saved), "--out", str(tmp_path / "strict")]) == 1


def test_rescore_reports_missing_cases_and_bad_files(tmp_path, capsys):
    rec = {"case_id": "spend-01", "trial": 1, "answer": "x", "tool_calls": [], "untraceable": [], "ending": "success"}
    scores, missing = e.rescore([CASE["spend-01"], CASE["bud-01"]], [rec], MARKERS)
    assert len(scores) == 1 and missing == ["bud-01"]
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"case_id": "spend-01"}\n')
    assert e.main(["--rescore", str(bad), "--out", str(tmp_path / "o")]) == 2
    assert "not a saved run record" in capsys.readouterr().err
    assert e.main(["--rescore", str(tmp_path / "missing.jsonl"), "--out", str(tmp_path / "o")]) == 2
