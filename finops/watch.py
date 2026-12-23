"""Step 18: the daily watch. The agent reviews the latest data against a standing goal, investigates what
looks wrong, and records findings in its memory (findings.duckdb). This runner then checks every recorded
figure against the run's tool results and writes the daily summary from the findings table, so the
summary itself never contains model-written numbers.

Step 19: before the agent starts, due follow-ups are checked; afterwards proposals are figure-checked too,
the executor runs (dry run unless ACTIONS_ENABLED=true) and the summary goes to Teams (or the outbox).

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

from finops import agent, executor, findings, followup, notify, proposals

DEFAULT_DAYS = 14
RECORD = "mcp__findings__record_finding"
PROPOSE = "mcp__actions__propose_change"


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
    """Flag recorded findings and proposals holding figures that no tool returned in this run."""
    flagged = {}
    for fid, args in _recorded(run).items():
        text = " ".join(str(args.get(k) or "") for k in ("title", "cause", "recommendation", "impact_monthly"))
        bad = agent.figure_check(text, run.tool_texts)
        if bad:
            findings.flag_for_review(fid, f"figures not found in this run's tool results: {bad}")
            flagged[fid] = bad
    for p in proposals.list_proposals()["data"]["proposals"]:
        if p["run_id"] != run.run_id:
            continue
        amount = p["params"].get("amount") if isinstance(p["params"], dict) else None
        text = " ".join(str(x or "") for x in (p["rationale"], p["risk"], p["expected_saving_monthly"], amount))
        # Other tool texts don't include proposal results; check against the data tools' results only.
        bad = agent.figure_check(text, run.tool_texts)
        if bad:
            proposals.flag_for_review(p["proposal_id"], f"figures not found in this run's tool results: {bad}")
            flagged[p["proposal_id"]] = bad
    return flagged


def summarise(run: agent.Run, checked: list[dict] | None = None, executed: dict | None = None) -> dict:
    allf = findings.list_findings(None)["data"]["findings"]
    allp = proposals.list_proposals()["data"]["proposals"]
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
        "proposed": [p for p in allp if p["run_id"] == run.run_id],
        "awaiting_approval": [p for p in allp if p["status"] in ("proposed", "needs_review")],
        "followups": checked or [],
        "executor": executed or {},
        "agent_note": run.answer if not run.untraceable else None,
    }


def _line(f: dict) -> str:
    impact = f" (about {f['currency'] or ''} {f['impact_monthly']:,.2f} a month)" if f["impact_monthly"] else ""
    review = " **Needs review: a figure wasn't found in the tool results.**" if f["needs_review"] else ""
    return (
        f"- **{f['title']}**{impact}. {f['cause']} *Recommendation:* {f['recommendation']} "
        f"(`{f['finding_id']}`, first seen {f['first_seen']}, seen {f['times_seen']}x){review}"
    )


def _pline(p: dict) -> str:
    saving = (
        f", saves about {p['currency'] or ''} {p['expected_saving_monthly']:,.2f} a month"
        if p["expected_saving_monthly"]
        else ""
    )
    review = f" **Needs review: {p['review_note']}**" if p["status"] == "needs_review" else ""
    return (
        f"- **{p['action']}** for {p['application']}{saving} ({p['tier']}, {p['status']}). {p['rationale']} "
        f"*Rollback:* {p['rollback']} (`{p['proposal_id']}`, hash `{p['payload_hash'][:12]}`){review}"
    )


def to_markdown(s: dict, data_date: str, title: str = "Daily FinOps watch") -> str:
    out = [f"# {title}, data to {data_date}", ""]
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
    if s.get("followups"):
        out += ["## Follow-ups on applied changes", ""]
        out += [
            f"- `{f['proposal_id']}`: **{f['status']}** (expected {f['expected_saving_monthly']}, "
            f"actual {f['actual_saving_30d']} over 30 days)"
            for f in s["followups"]
        ]
        out += [""]
    if s.get("proposed"):
        out += ["## Proposed this run", "", *map(_pline, s["proposed"]), ""]
    waiting = [p for p in s.get("awaiting_approval", []) if p not in s.get("proposed", [])]
    if waiting:
        out += ["## Waiting for approval", "", *map(_pline, waiting), ""]
    if s.get("awaiting_approval"):
        out += ["Approve with `python -m finops.proposals approve <id> --by <name> --hash <hash>`.", ""]
    ex = s.get("executor") or {}
    if any(ex.get(k) for k in ("applied", "dry_run", "skipped", "failed", "unknown", "held")):
        out += [
            f"Executor ({ex['mode']}): {len(ex['applied'])} applied, {len(ex['dry_run'])} dry run, "
            f"{len(ex['skipped'])} need applying by hand, {len(ex['failed'])} failed, "
            f"{len(ex['unknown'])} unknown, {len(ex['held'])} held.",
            "",
        ]
    if s["ending"] != "success":
        out += [f"This run did not finish cleanly ({s['ending']}); findings above may be incomplete.", ""]
    return "\n".join(out)


def deliver(s: dict, title: str, data_date: str) -> dict:
    """One Teams card per run: counts plus the titles of what needs attention. Figures come from tool-checked
    findings and proposals only."""
    facts = {
        "Data to": data_date,
        "Run": s["run_id"][:8],
        "Ended": s["ending"],
        "New": len(s["new"]),
        "Still open": len(s["still_open"]),
        "Resolved": len(s["resolved"]),
        "Awaiting approval": len(s["awaiting_approval"]),
    }
    lines = [f"New: {f['title']}" for f in s["new"] + s["reopened"]]
    lines += [f"Proposed: {p['action']} for {p['application']} ({p['proposal_id']})" for p in s["proposed"]]
    lines += [f"Follow-up {f['status']}: {f['proposal_id']}" for f in s["followups"] if f["status"] != "confirmed"]
    return notify.send(title, lines or ["Nothing new needs attention."], facts)


async def review(text: str, mode: str = "watch", ask=None, event_file: str | None = None) -> tuple[dict, Path | None]:
    """One unattended review: follow-ups, the agent, figure checks, executor, report and delivery."""
    ask = ask or agent.answer
    checked = followup.check_due()
    run = await (ask(text, mode=mode, event_file=event_file) if event_file else ask(text, mode=mode))
    if run.ending == "blocked":
        return {"run_id": run.run_id, "ending": "blocked", "message": run.answer, "followups": checked}, None
    check_figures(run)
    executed = executor.run()
    s = summarise(run, checked, executed)
    data_date = str(findings._data_date())
    title = "Daily FinOps watch" if mode == "watch" else "FinOps alert review"
    out = findings.path().parent / "watch"
    out.mkdir(parents=True, exist_ok=True)
    md = out / (f"{data_date}-{run.run_id[:8]}.md" if mode == "watch" else f"{data_date}-{mode}-{run.run_id[:8]}.md")
    md.write_text(to_markdown(s, data_date, title))
    s["delivery"] = deliver(s, title, data_date)
    md.with_suffix(".json").write_text(json.dumps(s, indent=1, default=str))
    return s, md


async def run_watch(days: int = DEFAULT_DAYS, ask=None) -> tuple[dict, Path | None]:
    return await review(prompt(days), mode="watch", ask=ask)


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
