"""Step 19: run approved proposals. Deterministic code, not the model, and the only part that can act.

Safety rules, all enforced here:
  - Kill switch: nothing is applied unless ACTIONS_ENABLED=true. Otherwise every approved proposal gets a
    dry-run receipt describing exactly what would be done.
  - Only actions in finops/actions.py, approved by a named approver (goals.toml [policy] approvers), whose
    payload hash still matches the hash that was approved. There is no automatic approval.
  - One operation key runs once: a receipt is written *before* the change, so a crash leaves "started",
    which the next run marks "unknown" for a person to reconcile. Unknown results are never retried.
  - At most max_actions_per_day (goals.toml) applied per day.
  - Budgets and deployment types are recommendations: the executor never applies them, even approved and
    with ACTIONS_ENABLED=true; it writes the plan and a person makes the change by hand (mark-applied).
  - switch_model, once a named approver approves it, creates a deployment of the approved model next to the
    current one (finops/azure_deploy.py) and tells the owner to repoint the app. It never edits or deletes
    the current deployment. Messages to the owner are the only other live action.

Run:  python -m finops.executor        (after each watch run, or on its own schedule)
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date

from finops import azure_deploy, goals, notify, proposals
from finops.actions import APPLIED_BY_PEOPLE

LIVE_HANDLERS = frozenset({"notify", "open_ticket", "switch_model"})  # switch_model: new deployment only
if LIVE_HANDLERS & APPLIED_BY_PEOPLE:  # a real check, not an assert: it must survive python -O
    raise RuntimeError("recommend-only actions must never get a live handler")


def enabled() -> bool:
    return os.getenv("ACTIONS_ENABLED", "").lower() == "true"


def plan(p: dict) -> dict:
    """What the change would do, as data. Shown in dry runs and stored on every receipt."""
    a, prm = p["action"], p["params"]
    owner = goals.for_app(p["application"])["owner"]
    steps = {
        "notify": lambda: f"Message {owner}: {prm['message']}",
        "open_ticket": lambda: f"Open a work item for {owner}: {prm['title']}",
        "set_budget_alert": lambda: (
            f"PUT budget for {prm['scope_type']} {prm['scope']}: amount {prm['amount']}, "
            f"alerts at {prm['thresholds']}% (Microsoft.Consumption/budgets)"
        ),
        "switch_model": lambda: (
            f"Create deployment {prm['new_deployment']} running {prm['to_model']} on {prm['resource_id']}, "
            f"copying {prm['current_deployment']} ({prm['from_model']}); then {owner} repoints "
            f"{p['application']} to it. {prm['current_deployment']} is kept for rollback"
        ),
        "change_deployment_tier": lambda: f"Change {prm['resource_id']} from {prm['from_tier']} to {prm['to_tier']}",
    }
    step = steps[a]() if a in steps else "no plan"
    return {"action": a, "application": p["application"], "step": step, "rollback": p["rollback"]}


def _switch(p: dict, owner: str, send, session=None) -> tuple[str, dict]:
    """Approved switch_model: create the new deployment, then tell the owner to repoint the app."""
    from finops import tools

    prm = p["params"]
    tc = tools._con()
    lc = tools._lifecycle(tc, prm["to_model"])
    tc.close()
    r = azure_deploy.create_switch_deployment(
        prm["resource_id"],
        prm["current_deployment"],
        prm["new_deployment"],
        prm["to_model"],
        (lc or {}).get("version"),
        session=session,
    )
    if r["status"] != "ok":
        return ("unknown" if r["status"] == "unknown" else "failed"), r
    send(
        f"Approved model switch ready: {p['application']}",
        [
            f"Deployment {prm['new_deployment']} now runs {prm['to_model']}.",
            f"Repoint {p['application']} from {prm['current_deployment']} to {prm['new_deployment']} in its "
            "settings, run its eval, then watch quality and cost.",
            f"{prm['current_deployment']} ({prm['from_model']}) is unchanged; to roll back, point the app back to it. "
            "Delete it only once no requests reach it.",
        ],
        {"Owner": owner, "Proposal": p["proposal_id"]},
    )
    return "applied", r


def _apply(p: dict, send=notify.send, session=None) -> tuple[str, dict]:
    """Do the change. Returns (status, detail). Only LIVE_HANDLERS reach the outside world."""
    if p["action"] in APPLIED_BY_PEOPLE or p["action"] not in LIVE_HANDLERS:
        return "skipped", {"reason": f"{p['action']} is a recommendation; a person applies it by hand using the plan"}
    owner = goals.for_app(p["application"])["owner"]
    if p["action"] == "switch_model":
        return _switch(p, owner, send, session)
    if p["action"] == "notify":
        r = send(
            f"FinOps: {p['application']}", [p["params"]["message"]], {"Owner": owner, "Proposal": p["proposal_id"]}
        )
        return ("applied" if r["status"] == "ok" else "failed"), r
    # open_ticket: no ticket system is wired up yet, so the ticket is delivered as a message to the owner.
    r = send(f"Ticket: {p['params']['title']}", [p["params"]["body"]], {"Owner": owner, "Proposal": p["proposal_id"]})
    return ("applied" if r["status"] == "ok" else "failed"), r


def _today() -> date:
    return date.today()


def run(send=notify.send, session=None) -> dict:
    live = enabled()
    mode = "live" if live else "dry_run"
    g = goals.load()
    cap = g["defaults"]["max_actions_per_day"]
    c = proposals.con()
    today = _today()
    out = {"mode": mode, "applied": [], "dry_run": [], "skipped": [], "failed": [], "unknown": [], "held": []}

    # A receipt left at "started" means a run stopped mid-change: the result is unknown, never retried.
    for key, pid in c.execute("SELECT operation_key, proposal_id FROM receipts WHERE status = 'started'").fetchall():
        c.execute("UPDATE receipts SET status = 'unknown' WHERE operation_key = ? AND status = 'started'", [key])
        c.execute("UPDATE proposals SET status = 'unknown' WHERE proposal_id = ?", [pid])
        out["unknown"].append(pid)

    used = c.execute(
        "SELECT COUNT(*) FROM receipts WHERE mode = 'live' AND run_date = ? AND status IN ('applied', 'started')",
        [today],
    ).fetchone()[0]
    approved = c.execute("SELECT proposal_id FROM proposals WHERE status = 'approved' ORDER BY created_at").fetchall()
    for (pid,) in approved:
        p = proposals.get(pid, c)
        who = proposals.approver(pid, c) or ""
        if who.startswith("policy:") or not goals.is_approver(who, g):
            c.execute(
                "UPDATE proposals SET status = 'needs_review', review_note = ? WHERE proposal_id = ?",
                ["not approved by a named approver; approve again", pid],
            )
            out["held"].append(pid)
            continue
        if proposals.approval_hash(pid, c) != p["payload_hash"] or proposals.payload_hash(p) != p["payload_hash"]:
            c.execute(
                "UPDATE proposals SET status = 'needs_review', review_note = ? WHERE proposal_id = ?",
                ["changed after approval; approve again", pid],
            )
            out["held"].append(pid)
            continue
        if c.execute(
            "SELECT 1 FROM receipts WHERE operation_key = ? AND mode = ?", [p["operation_key"], mode]
        ).fetchone():
            continue  # already handled in this mode
        if live and used >= cap:
            out["held"].append(pid)  # stays approved; runs on a later day
            continue
        detail = plan(p)
        if not live:
            c.execute(
                "INSERT INTO receipts VALUES (?, 'dry_run', ?, 'dry_run', ?, now(), now(), ?)",
                [p["operation_key"], pid, json.dumps(detail), today],
            )
            out["dry_run"].append({"proposal_id": pid, **detail})
            continue
        c.execute(
            "INSERT INTO receipts VALUES (?, 'live', ?, 'started', ?, now(), NULL, ?)",
            [p["operation_key"], pid, json.dumps(detail), today],
        )
        used += 1
        try:
            status, result = _apply(p, send, session)
        except Exception as e:  # noqa: BLE001 - record and carry on with the next proposal
            status, result = "unknown", {"error": type(e).__name__}
        c.execute(
            "UPDATE receipts SET status = ?, detail = ?, finished_at = now() WHERE operation_key = ? AND mode = 'live'",
            [status, json.dumps({**detail, "result": result}), p["operation_key"]],
        )
        if status == "skipped":
            used -= 1  # nothing was changed, so it doesn't count toward the daily cap
            c.execute("DELETE FROM receipts WHERE operation_key = ? AND mode = 'live'", [p["operation_key"]])
            out["skipped"].append({"proposal_id": pid, **detail, **result})
            continue
        new = {"applied": "done", "failed": "failed"}.get(status, "unknown")
        c.execute("UPDATE proposals SET status = ? WHERE proposal_id = ?", [new, pid])
        out[status if status in out else "unknown"].append(pid)
        if status == "applied" and p["expected_saving_monthly"]:
            proposals.schedule_followup(c, p, today, goals.for_app(p["application"], g)["follow_up_days"])
    c.close()
    return out


def main() -> int:
    r = run()
    print(json.dumps(r, indent=1, default=str))
    return 1 if r["failed"] or r["unknown"] else 0


if __name__ == "__main__":
    sys.exit(main())
