"""Step 8: weekly digest as a fixed workflow, held for owner approval before it is sent.

python -m finops.digest draft 2026-11-24 2026-11-30   -> writes a pending draft, prints its id
python -m finops.digest approve <id> --by "Jane Citizen"
python -m finops.digest reject  <id> --by "Jane Citizen" --reason "..."
python -m finops.digest send    <id>                   -> only sends approved drafts
"""

from __future__ import annotations

import argparse
import json
import os
import uuid
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from finops import goals
from finops import tools as t

OUT = Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parent.parent / "data")) / "digests"
APPROVAL_DAYS = 2  # proposed: unapproved drafts expire and are never sent


def draft_report(start: str, end: str) -> str:
    """Deterministic markdown built only from tool results (no LLM numbers)."""
    spend = t.get_spend(start, end, "team")
    anoms = t.detect_anomalies(start, end)
    opts = t.scan_optimizations((date.fromisoformat(end) - timedelta(days=29)).isoformat(), end)
    lines = [
        f"# AI spend digest, {start} to {end}",
        f"Data as of {spend['data_as_of']} (status: {spend['status']}). Currency {spend['data']['currency']}.",
        "",
        f"## Spend by team (total {spend['data']['total']:,.2f})",
        "| Team | Cost | Share |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {r['dimension']} | {r['cost']:,.2f} | {r['share_pct']}% |" for r in spend["data"]["rows"]]
    lines += ["", "## Anomalies"]
    lines += [
        f"- {a['date']} {a['dimension']}: {a['actual']:,.2f} vs expected {a['expected']:,.2f} ({a['top_driver']})"
        for a in anoms["data"]["anomalies"]
    ] or ["- None this week."]
    lines += ["", "## Top optimization opportunities (last 30 days)"]
    for r in opts["data"]["recommendations"][:3]:
        saving = f"~{r['est_monthly_saving']:,.2f}/month" if r["est_monthly_saving"] else "saving to be measured"
        lines.append(
            f"- **{r['application']}: {r['lever']}** ({saving}). {r['evidence']}. Quality risk: {r['quality_risk']}."
        )
    return "\n".join(lines)


def _path(did: str) -> Path:
    return OUT / f"{did}.json"


def _load(did: str) -> dict:
    return json.loads(_path(did).read_text())


def _save(rec: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _path(rec["id"]).write_text(json.dumps(rec, indent=2))


def draft(start: str, end: str) -> dict:
    rec = {
        "id": uuid.uuid4().hex[:12],
        "period": [start, end],
        "status": "pending",
        "created": datetime.now(UTC).isoformat(),
        "body": draft_report(start, end),
    }
    _save(rec)
    return rec


def decide(did: str, approved: bool, by: str, reason: str = "") -> dict:
    rec = _load(did)
    if rec["status"] != "pending":
        raise SystemExit(f"digest {did} is {rec['status']}, not pending")
    if approved and not goals.is_approver(by):
        raise SystemExit(f"{by!r} is not an approver; approvers are listed in goals.toml [policy] approvers")
    rec.update(
        status="approved" if approved else "rejected",
        decided_by=by,
        reason=reason,
        decided=datetime.now(UTC).isoformat(),
    )
    _save(rec)
    return rec


def send(did: str) -> dict:
    rec = _load(did)
    age = datetime.now(UTC) - datetime.fromisoformat(rec["created"])
    if rec["status"] == "pending" and age > timedelta(days=APPROVAL_DAYS):
        rec["status"] = "expired"
        _save(rec)
    if rec["status"] != "approved":
        raise SystemExit(f"not sent: digest {did} is {rec['status']}")
    if rec.get("sent"):
        return rec  # idempotent: never send twice
    # Replace with your delivery (Teams webhook, email). Keep this the only place that sends.
    (OUT / f"{did}.sent.md").write_text(rec["body"])
    rec["sent"] = datetime.now(UTC).isoformat()
    _save(rec)
    return rec


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft")
    d.add_argument("start")
    d.add_argument("end")
    for name in ("approve", "reject"):
        a = sub.add_parser(name)
        a.add_argument("id")
        a.add_argument("--by", required=True)
        a.add_argument("--reason", default="")
    s = sub.add_parser("send")
    s.add_argument("id")
    args = p.parse_args()
    if args.cmd == "draft":
        r = draft(args.start, args.end)
        print(r["body"])
        print(f"\npending approval: {r['id']}")
    elif args.cmd in ("approve", "reject"):
        print(decide(args.id, args.cmd == "approve", args.by, args.reason)["status"])
    else:
        print("sent at", send(args.id)["sent"])
