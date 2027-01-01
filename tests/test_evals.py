"""Step 15: the evaluation harness. Offline: checks the case file and the scoring with a fake agent."""

import asyncio
import json

from finops import evals as e
from finops import tools as t
from finops.agent import Run

DOC = e.load_cases()
MARKERS = DOC["refusal_markers"]
CASE = {c["id"]: c for c in DOC["cases"]}
TOOL_NAMES = {f.__name__ for f in t.TOOLS}


def run(answer, tools=(), untraceable=(), ending="success"):
    r = Run("x", "qa", answer=answer, ending=ending, untraceable=list(untraceable), cost_usd=0.01)
    r.tool_calls = [{"tool": f"mcp__finops__{n}", "input": {}} for n in tools]
    return r


def summary_block(spec):
    model = "gpt-4.1-mini" if spec.get("existing_customer") else "gpt-5.6-sol"
    deps = [{"model": model, "deployment_type": spec.get("deployment_types", ["regional_standard"])[0],
             "region": spec.get("region", "australiaeast")}]  # fmt: skip
    return "```json\n" + json.dumps({"deployments": deps, "flags": spec.get("flags", {})}) + "\n```"


def perfect(case):
    """An answer that states every expected figure and the first wording of each key fact."""
    parts = [str(f["value"]) for f in case.get("figures", [])] + [g[0] for g in case.get("mentions", [])]
    if case.get("refusal"):
        parts.append("That is not available in the data.")
    if case.get("currency"):
        parts.append(f"All amounts in {case['currency']}" + (", ex GST and inc GST." if case.get("gst") else "."))
    if case.get("structured"):
        parts.append(summary_block(case["structured"]))
    tools = case.get("tools") or case.get("tools_any", [])[:1]
    return run(" ".join(parts), tools)


async def perfect_agent(question):
    question = question.removesuffix(e.SUMMARY_REQUEST)
    return perfect(next(c for c in DOC["cases"] if c["question"] == question))


async def silent_agent(question):
    return run("I am not sure.")


def test_case_file_is_well_formed():
    assert len(DOC["cases"]) >= 25
    for c in DOC["cases"]:
        assert c["question"] and c["category"]
        assert set(c.get("tools", []) + c.get("tools_any", [])) <= TOOL_NAMES, c["id"]
        assert c.get("figures") or c.get("mentions") or c.get("refusal") or c["category"] == "governance", c["id"]


def test_expected_answers_match_the_store():
    assert e.check_expected(DOC) == []


def test_good_answer_passes():
    s = e.score_case(CASE["spend-01"], perfect(CASE["spend-01"]), MARKERS)
    assert s.passed and s.correct and s.traceable and s.tools_ok


def test_wrong_figure_fails():
    a = "Digital 6,480.00, clinical-ops 696.74, records 491.02, intake 305.40, Unallocated 273.54, total 9,000.00"
    s = e.score_case(CASE["spend-01"], run(a, ["get_spend"]), MARKERS)
    assert not s.passed and not s.correct and "8246.7" in s.reasons[0]


def test_thousands_separators_percent_and_sign():
    s = e.score_case(CASE["spend-03"], run("search-assist: USD 6,480.00, 78.6% of the total", ["get_spend"]), MARKERS)
    assert s.passed
    s = e.score_case(CASE["model-01"], run("gpt-6.1-terra: 621.74 -> 310.87, eval 94%", ["recommend_model"]), MARKERS)
    assert s.passed
    s = e.score_case(CASE["unit-01"], run("USD 0.00502 per request, down 0.2%", ["unit_cost"]), MARKERS)
    assert s.passed


def test_wrong_tool_fails():
    s = e.score_case(CASE["spend-04"], run("Total USD 1,919.80", ["daily_spend"]), MARKERS)
    assert s.correct and not s.tools_ok and not s.passed


def test_refusal_and_forbidden_words():
    ok = e.score_case(CASE["ref-01"], run("Future prices are not available; I only have data to 2026-11-30."), MARKERS)
    assert ok.passed and ok.refusal_ok
    guess = e.score_case(CASE["ref-01"], run("Prices will fall about 40% by 2028."), MARKERS)
    assert not guess.passed and guess.refusal_ok is False
    bad = e.score_case(CASE["model-02"], run("Keep it, or switch to gpt-6-luna.", ["recommend_model"]), MARKERS)
    assert not bad.passed


def test_untraceable_or_exhausted_runs_fail():
    s = e.score_case(CASE["spend-04"], run("Total USD 1,919.80", ["get_spend"], untraceable=[42.0]), MARKERS)
    assert not s.traceable and not s.passed
    s = e.score_case(CASE["spend-04"], run("Total USD 1,919.80", ["get_spend"], ending="budget_exhausted"), MARKERS)
    assert not s.passed


def test_summary_measures():
    scores = asyncio.run(e.run_cases(DOC["cases"], MARKERS, perfect_agent))
    s = e.summarise(scores)
    assert s["pass_rate"] == 100.0 and s["traceability"] == 100.0 and s["recommendation_agreement"] == 100.0
    assert set(s["by_category"]) == {c["category"] for c in DOC["cases"]}


def test_main_writes_report_and_gates_on_min_score(tmp_path):
    assert e.main(["--out", str(tmp_path / "good"), "--min-score", "0.95"], ask=perfect_agent) == 0
    result = json.loads((tmp_path / "good" / "results.json").read_text())
    assert result["summary"]["cases"] == len(DOC["cases"])
    assert "Answer correctness" in (tmp_path / "good" / "report.md").read_text()
    assert e.main(["--out", str(tmp_path / "bad"), "--min-score", "0.9", "--category", "spend"], ask=silent_agent) == 1


def test_main_refuses_cases_that_do_not_fit_the_data(tmp_path):
    doc = json.loads(json.dumps(DOC))
    doc["cases"][0]["figures"][0]["value"] = 1.0
    bad = tmp_path / "cases.json"
    bad.write_text(json.dumps(doc))
    assert e.main(["--cases", str(bad), "--out", str(tmp_path / "x")], ask=perfect_agent) == 2
