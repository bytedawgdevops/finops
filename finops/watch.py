"""Step 18: the daily watch. The agent reviews the latest data against a standing goal, investigates what
looks wrong, and records findings in its memory (findings.duckdb). This runner then checks every recorded
figure against the run's tool results and writes the daily summary from the findings table, so the
summary itself never contains model-written numbers.

Needs a model provider (Claude in Microsoft Foundry or ANTHROPIC_API_KEY; see finops/provider.py).
Run:  python -m finops.watch            (schedule it every morning)
      python -m finops.watch --days 14  (window to review, ending on the latest data date)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from finops import agent, findings

DEFAULT_DAYS = 14
RECORD = "mcp__findings__record_finding"


def prompt(days: int) -> str:
    return (
        f"Run the daily watch. Review the {days} days ending on the latest data date, then record, update "
        "and resolve findings as your instructions describe."
    )


def _recorded(run: agent.Run) -> dict[str, dict]:
    """Findings this run asked to record, by key (from the tool inputs the budget hook logged)."""
    out = {}
    for call in run.tool_calls:
        args = call.get("input") or {}
        if call.get("tool") == RECORD and all(k in args for k in ("kind", "scope_type", "scope", "topic")):
            out[findings.key(args["kind"], args["scope_type"], args["scope"], args["topic"])] = args
    return out


def check_figures(run: agent.Run) -> dict[str, list[float]]:
    """Flag recorded findings holding figures that no tool returned in this run."""
    flagged = {}
    for fid, args in _recorded(run).items():
        text = " ".join(str(args.get(k) or "") for k in ("title", "cause", "recommendation", "impact_monthly"))
        bad = agent.figure_check(text, run.tool_texts)
        if bad:
            findings.flag_for_review(fid, f"figures not found in this run's tool results: {bad}")
            flagged[fid] = bad
    return flagged


def summarise(run: agent.Run) -> dict:
    allf = findings.list_findings(None)["data"]["findings"]
    mine = [f for f in allf if f["last_run_id"] == run.run_id]
    fresh = {f["finding_id"] for f in mine if f["last_outcome"] in ("new", "reopened")}
    return {
        "run_id": run.run_id,
        "ending": run.ending,
        "tool_calls": len(run.tool_calls),
        "cost_usd": run.cost_usd,
        "provider": run.provider,
        "new": [f for f in mine if f["last_outcome"] == "new"],
        "reopened": [f for f in mine if f["last_outcome"] == "reopened"],
        "resolved": [f for f in mine if f["last_outcome"] == "resolved"],
        "still_open": [f for f in allf if f["status"] == "open" and f["finding_id"] not in fresh],
        "needs_review": [f for f in allf if f["needs_review"] and f["status"] == "open"],
        "agent_note": run.answer if not run.untraceable else None,
    }


def _line(f: dict) -> str:
    impact = f" (about {f['currency'] or ''} {f['impact_monthly']:,.2f} a month)" if f["impact_monthly"] else ""
    review = " **Needs review: a figure wasn't found in the tool results.**" if f["needs_review"] else ""
    return (
        f"- **{f['title']}**{impact}. {f['cause']} *Recommendation:* {f['recommendation']} "
        f"(`{f['finding_id']}`, first seen {f['first_seen']}, seen {f['times_seen']}x){review}"
    )


def to_markdown(s: dict, data_date: str) -> str:
    out = [f"# Daily FinOps watch, data to {data_date}", ""]
    counts = (
        f"{len(s['new'])} new, {len(s['reopened'])} reopened, {len(s['still_open'])} still open, "
        f"{len(s['resolved'])} resolved"
    )
    out += [f"Run `{s['run_id'][:8]}` ended **{s['ending']}**: {counts}.", ""]
    for title, key in (("New", "new"), ("Reopened", "reopened"), ("Still open", "still_open")):
        if s[key]:
            out += [f"## {title}", "", *map(_line, s[key]), ""]
    if s["resolved"]:
        out += ["## Resolved", "", *[f"- **{f['title']}**: {f['resolution']}" for f in s["resolved"]], ""]
    if not any(s[k] for k in ("new", "reopened", "still_open", "resolved")):
        out += ["Nothing found that needs attention.", ""]
    if s["ending"] != "success":
        out += [f"This run did not finish cleanly ({s['ending']}); findings above may be incomplete.", ""]
    return "\n".join(out)


async def run_watch(days: int = DEFAULT_DAYS, ask=None) -> tuple[dict, Path | None]:
    ask = ask or agent.answer
    run = await ask(prompt(days), mode="watch")
    if run.ending == "blocked":
        return {"run_id": run.run_id, "ending": "blocked", "message": run.answer}, None
    check_figures(run)
    s = summarise(run)
    data_date = str(findings._data_date())
    out = findings.path().parent / "watch"
    out.mkdir(parents=True, exist_ok=True)
    md = out / f"{data_date}-{run.run_id[:8]}.md"
    md.write_text(to_markdown(s, data_date))
    md.with_suffix(".json").write_text(json.dumps(s, indent=1, default=str))
    return s, md


def main(argv: list[str] | None = None, ask=None) -> int:
    ap = argparse.ArgumentParser(description="Run the daily FinOps watch.")
    ap.add_argument("--days", type=int, default=DEFAULT_DAYS, help="days to review, ending on the latest data")
    a = ap.parse_args(argv)
    if not 1 <= a.days <= 92:
        print("--days must be 1-92", file=sys.stderr)
        return 2
    s, md = asyncio.run(run_watch(a.days, ask))
    if md is None:
        print(s["message"], file=sys.stderr)
        return 1
    print(md.read_text())
    print(f"Saved: {md}")
    return 0 if s["ending"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
