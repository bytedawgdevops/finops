"""Step 19: proposed changes, approvals, receipts and follow-ups (actions.duckdb in FINOPS_DATA).

The agent can only *propose*. Each proposal carries:
  - operation_key: hash of action + application + params. The same change proposed twice is one proposal,
    and the executor never runs one operation key twice.
  - payload_hash: hash of everything a person approves (the change, the saving, the risk, the rollback).
    Approval names the hash, so a proposal edited after approval can't run.

People approve or reject from this CLI (or a front end that calls decide()). The agent has no tool for it.

  python -m finops.proposals list [--status proposed]
  python -m finops.proposals show <proposal_id>
  python -m finops.proposals approve <proposal_id> --by "Name" --hash <first 12+ chars of payload_hash>
  python -m finops.proposals reject  <proposal_id> --by "Name" --note "why"
  python -m finops.proposals mark-applied <proposal_id> --by "Name" --on YYYY-MM-DD   (applied by hand)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb

from finops import azure_deploy, goals
from finops.actions import ACTIONS

MAX_TEXT = 600
MIN_HASH = 12
REJECT_COOLDOWN_DAYS = 30  # a rejected change isn't proposed again for this long
BUDGET_SCOPES = {"total", "team", "application"}
OPEN = ("proposed", "approved", "needs_review")
SCHEMA = [
    """CREATE TABLE IF NOT EXISTS proposals (
        proposal_id VARCHAR PRIMARY KEY, operation_key VARCHAR, action VARCHAR, tier VARCHAR,
        application VARCHAR, params VARCHAR, rationale VARCHAR, risk VARCHAR, rollback VARCHAR,
        expected_saving_monthly DOUBLE, currency VARCHAR, finding_id VARCHAR, payload_hash VARCHAR,
        status VARCHAR,  -- proposed, approved, rejected, needs_review, done, failed, unknown
        created_at TIMESTAMP, run_id VARCHAR, review_note VARCHAR)""",
    """CREATE TABLE IF NOT EXISTS decisions (
        proposal_id VARCHAR, decision VARCHAR, decided_by VARCHAR, payload_hash VARCHAR,
        note VARCHAR, decided_at TIMESTAMP)""",
    """CREATE TABLE IF NOT EXISTS receipts (
        operation_key VARCHAR, mode VARCHAR, proposal_id VARCHAR,
        status VARCHAR,  -- started, applied, dry_run, skipped, failed, unknown
        detail VARCHAR, started_at TIMESTAMP, finished_at TIMESTAMP, run_date DATE,
        PRIMARY KEY (operation_key, mode))""",
    """CREATE TABLE IF NOT EXISTS followups (
        proposal_id VARCHAR PRIMARY KEY, scope_type VARCHAR, scope VARCHAR, applied_on DATE, due_on DATE,
        status VARCHAR,  -- pending, confirmed, partial, regressed, no_data
        baseline_daily DOUBLE, after_daily DOUBLE, actual_saving_30d DOUBLE, expected_saving_monthly DOUBLE,
        checked_on DATE, note VARCHAR)""",
]
COLS = [
    "proposal_id",
    "operation_key",
    "action",
    "tier",
    "application",
    "params",
    "rationale",
    "risk",
    "rollback",
    "expected_saving_monthly",
    "currency",
    "finding_id",
    "payload_hash",
    "status",
    "created_at",
    "run_id",
    "review_note",
]


def path() -> Path:
    return Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parent.parent / "data")) / "actions.duckdb"


def con():
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    c = duckdb.connect(str(p))
    for s in SCHEMA:
        c.execute(s)
    return c


def _err(msg: str) -> dict:
    return {"status": "error", "message": msg}


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)  # stored as naive UTC


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def operation_key(action: str, application: str, params: dict) -> str:
    return hashlib.sha256(canonical([action, application.strip().lower(), params]).encode()).hexdigest()[:24]


def payload_hash(p: dict) -> str:
    fields = [
        "action",
        "application",
        "params",
        "rationale",
        "risk",
        "rollback",
        "expected_saving_monthly",
        "currency",
        "finding_id",
    ]
    return hashlib.sha256(canonical({k: p.get(k) for k in fields}).encode()).hexdigest()


def _row(r) -> dict:
    d = dict(zip(COLS, r, strict=True))
    d["params"] = json.loads(d["params"])
    d["created_at"] = str(d["created_at"])
    return d


def get(proposal_id: str, c=None) -> dict | None:
    own = c is None
    c = c or con()
    sql = f"SELECT {', '.join(COLS)} FROM proposals WHERE proposal_id = ?"  # noqa: S608  # nosec B608 - fixed columns
    r = c.execute(sql, [proposal_id]).fetchone()
    if own:
        c.close()
    return _row(r) if r else None


def _params_problem(action: str, params: dict) -> str | None:
    """Type and range checks, so a malformed proposal never reaches a person or the executor."""
    texts = {k: v for k, v in params.items() if k not in ("amount", "thresholds")}
    if any(not isinstance(v, str) or not v.strip() for v in texts.values()):
        return f"{sorted(texts)} must be non-empty text"
    if action == "set_budget_alert":
        if params["scope_type"] not in BUDGET_SCOPES:
            return f"scope_type must be one of {sorted(BUDGET_SCOPES)}"
        amt = params["amount"]
        if isinstance(amt, bool) or not isinstance(amt, int | float) or amt <= 0:
            return "amount must be a number above zero"
        th = params["thresholds"]
        ok = isinstance(th, list) and 0 < len(th) <= 5
        ok = ok and all(not isinstance(t, bool) and isinstance(t, int | float) and 0 < t <= 1000 for t in th)
        if not ok:
            return "thresholds must be 1-5 percentages of the amount, each above 0 and at most 1000"
    if action == "switch_model" and params["from_model"] == params["to_model"]:
        return "to_model must differ from from_model"
    if action == "change_deployment_tier" and params["from_tier"] == params["to_tier"]:
        return "to_tier must differ from from_tier"
    return None


def _eval_check(application: str, params: dict, app_goals: dict) -> str | None:
    """switch_model needs an approved, non-retiring target that fits the app and passed its eval at the bar."""
    from finops import tools

    tc = tools._con()
    ev = tools._latest_eval(tc, application, params["to_model"])
    req = tc.execute(
        "SELECT needs_tools, api, min_context_tokens, quality_bar FROM dim_app_requirements WHERE application=?",
        [application],
    ).fetchone()
    model = tools._catalog(tc).get(params["to_model"])
    tc.close()
    if model is None:
        return f"{params['to_model']} is not in the model catalog"
    target = app_goals.get("deployment")
    if why := azure_deploy.target_problem(target):
        return why
    tc = tools._con()
    lc = tools._lifecycle(tc, params["to_model"])
    tc.close()
    if lc and lc["lifecycle"] == "Deprecated":
        return f"{params['to_model']} is Deprecated: new deployments aren't allowed for new customers"
    excluded = tools._exclusions(model, req[:3] if req else None, target.get("region"), date.today())
    if excluded:
        return f"{params['to_model']} can't be proposed: {'; '.join(excluded)}"
    # The stricter of the goal and the recorded quality bar applies; goals can raise the bar, never lower it.
    bars = [b for b in (app_goals.get("min_eval_pass_rate"), req[3] if req else None) if b is not None]
    bar = max(bars) if bars else None
    if ev is None:
        return f"no eval of {params['to_model']} on {application}; propose running the eval instead"
    if bar is None:
        return f"no quality bar for {application}; set min_eval_pass_rate in goals.toml"
    if ev[0] < bar:
        return f"{params['to_model']} scored {ev[0]} on {application}, below the bar of {bar}"
    return None


def propose_change(
    action: str,
    application: str,
    params: dict,
    rationale: str,
    risk: str,
    rollback: str,
    expected_saving_monthly: float | None = None,
    currency: str | None = None,
    finding_id: str | None = None,
    run_id: str | None = None,
) -> dict:
    """Record a proposed change. Never applies anything."""
    spec = ACTIONS.get(action)
    if spec is None:
        return _err(f"action must be one of {sorted(a for a, s in ACTIONS.items() if s['tier'] != 'human')}")
    if spec["tier"] == "human":
        return _err(f"{action} is done by people, not proposed by the agent; record a finding for the owner instead")
    if not str(application).strip():
        return _err("application is required")
    if not isinstance(params, dict):
        return _err("params must be an object")
    missing = spec["params"] - set(params)
    if missing:
        return _err(f"{action} needs params {sorted(missing)}")
    extra = set(params) - spec["params"]
    if extra:
        return _err(f"unexpected params for {action}: {sorted(extra)}")
    if not all(str(x).strip() for x in (rationale, risk, rollback)):
        return _err("rationale, risk and rollback are required")
    if any(len(str(x)) > MAX_TEXT for x in (rationale, risk, rollback, canonical(params))):
        return _err(f"rationale, risk, rollback and params must each be under {MAX_TEXT} characters")
    bad = _params_problem(action, params)
    if bad:
        return _err(bad)
    if expected_saving_monthly is not None and not isinstance(expected_saving_monthly, int | float):
        return _err("expected_saving_monthly must be a number")
    g = goals.load()
    app_goals = goals.for_app(application, g)
    if action not in app_goals["allowed_actions"]:
        return _err(
            f"goals.toml doesn't allow {action} for {application} (allowed: {app_goals['allowed_actions']}); "
            "record a finding with the recommendation instead"
        )
    if action == "switch_model":
        why = _eval_check(application, params, app_goals)
        if why:
            return _err(why)
        # The approval covers exactly where the new deployment goes, so it is part of the hashed payload.
        target = app_goals["deployment"]
        params = {
            **params,
            "resource_id": target["resource_id"],
            "current_deployment": target["name"],
            "new_deployment": azure_deploy.new_deployment_name(target["name"], params["to_model"]),
        }

    key = operation_key(action, application, params)
    c = con()
    existing = c.execute(
        "SELECT proposal_id, status FROM proposals WHERE operation_key = ? AND status IN (?, ?, ?)", [key, *OPEN]
    ).fetchone()
    rejected = c.execute(
        "SELECT p.proposal_id FROM proposals p JOIN decisions d USING (proposal_id) WHERE p.operation_key = ? "
        "AND d.decision = 'reject' AND d.decided_at >= ? ORDER BY d.decided_at DESC LIMIT 1",
        [key, _now() - timedelta(days=REJECT_COOLDOWN_DAYS)],
    ).fetchone()
    if rejected and not existing:
        c.close()
        return _err(
            f"this change was rejected in the last {REJECT_COOLDOWN_DAYS} days ({rejected[0]}); "
            "don't propose it again, keep it in the finding's recommendation"
        )
    if existing:
        c.close()
        return {
            "status": "ok",
            "data": {"proposal_id": existing[0], "outcome": "already_proposed", "proposal_status": existing[1]},
        }
    p = {
        "action": action,
        "application": application,
        "params": params,
        "rationale": rationale,
        "risk": risk,
        "rollback": rollback,
        "expected_saving_monthly": expected_saving_monthly,
        "currency": currency,
        "finding_id": finding_id,
    }
    h = payload_hash(p)
    pid = f"p-{key[:10]}-{_now():%Y%m%d%H%M%S}"
    c.execute(
        "INSERT INTO proposals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
        [
            pid,
            key,
            action,
            spec["tier"],
            application,
            canonical(params),
            rationale,
            risk,
            rollback,
            expected_saving_monthly,
            currency,
            finding_id,
            h,
            "proposed",  # never approved here: every proposal waits for a named approver
            _now(),
            run_id,
        ],
    )
    c.close()
    return {
        "status": "ok",
        "data": {
            "proposal_id": pid,
            "outcome": "new",
            "tier": spec["tier"],
            "proposal_status": "proposed",
            "next": (
                "waits for an approver; after approval a person applies it by hand"
                if spec["tier"] == "recommend"
                else "waits for an approver"
            ),
        },
    }


def list_proposals(status: str | None = None) -> dict:
    valid = {"proposed", "approved", "rejected", "needs_review", "done", "failed", "unknown"}
    if status is not None and status not in valid:
        return _err(f"status must be one of {sorted(valid)} or omitted")
    c = con()
    sql = f"SELECT {', '.join(COLS)} FROM proposals"  # noqa: S608  # nosec B608 - fixed columns
    rows = (
        c.execute(sql + " WHERE status = ? ORDER BY created_at DESC", [status])
        if status
        else c.execute(sql + " ORDER BY created_at DESC")
    ).fetchall()
    c.close()
    return {"status": "ok", "data": {"count": len(rows), "proposals": [_row(r) for r in rows]}}


def flag_for_review(proposal_id: str, note: str) -> None:
    """Runner only: a proposal holding figures no tool returned can't be approved until a person fixes it."""
    c = con()
    c.execute(
        "UPDATE proposals SET status = 'needs_review', review_note = ? WHERE proposal_id = ? AND status IN (?, ?)",
        [note[:MAX_TEXT], proposal_id, "proposed", "approved"],
    )
    c.close()


def decide(proposal_id: str, decision: str, by: str, hash_prefix: str | None = None, note: str = "") -> dict:
    """A person approves or rejects. Approval must quote the payload hash the person reviewed."""
    if decision not in ("approve", "reject"):
        return _err("decision must be approve or reject")
    if not str(by).strip() or str(by).startswith("policy:"):
        return _err("by must name the person deciding")
    if decision == "approve" and not goals.is_approver(by):
        return _err(f"{str(by).strip()!r} is not an approver; approvers are listed in goals.toml [policy] approvers")
    c = con()
    p = get(proposal_id, c)
    if p is None:
        c.close()
        return _err(f"no proposal {proposal_id!r}")
    decidable = ("proposed",) if decision == "approve" else ("proposed", "needs_review")
    if p["status"] not in decidable:
        c.close()
        what = "approved" if decision == "approve" else "rejected"
        return _err(f"proposal is {p['status']}; only {' or '.join(decidable)} changes can be {what}")
    if decision == "approve":
        if not hash_prefix or len(hash_prefix) < MIN_HASH or not p["payload_hash"].startswith(hash_prefix):
            c.close()
            return _err(f"approval must quote at least {MIN_HASH} characters of the payload hash shown by 'show'")
        if payload_hash(p) != p["payload_hash"]:
            c.close()
            return _err("proposal changed since it was recorded; it can't be approved")
    new = "approved" if decision == "approve" else "rejected"
    c.execute("UPDATE proposals SET status = ? WHERE proposal_id = ?", [new, proposal_id])
    c.execute(
        "INSERT INTO decisions VALUES (?, ?, ?, ?, ?, ?)",
        [proposal_id, decision, by.strip(), p["payload_hash"], note[:MAX_TEXT], _now()],
    )
    c.close()
    return {"status": "ok", "data": {"proposal_id": proposal_id, "proposal_status": new}}


def approver(proposal_id: str, c) -> str | None:
    """Who gave the latest approval, or None."""
    r = c.execute(
        "SELECT decided_by FROM decisions WHERE proposal_id = ? AND decision = 'approve' "
        "ORDER BY decided_at DESC LIMIT 1",
        [proposal_id],
    ).fetchone()
    return r[0] if r else None


def approval_hash(proposal_id: str, c) -> str | None:
    r = c.execute(
        "SELECT payload_hash FROM decisions WHERE proposal_id = ? AND decision = 'approve' "
        "ORDER BY decided_at DESC LIMIT 1",
        [proposal_id],
    ).fetchone()
    return r[0] if r else None


def schedule_followup(c, p: dict, applied_on: date, days: int) -> None:
    """After a change with an expected saving is applied, check the real saving `days` later."""
    rid = p["params"].get("resource_id")
    scope_type, scope = ("resource_id", rid) if rid else ("application", p["application"])
    c.execute(
        "INSERT INTO followups VALUES (?, ?, ?, ?, ?, 'pending', NULL, NULL, NULL, ?, NULL, NULL) "
        "ON CONFLICT DO NOTHING",
        [
            p["proposal_id"],
            scope_type,
            scope,
            applied_on,
            applied_on + timedelta(days=days),
            p["expected_saving_monthly"],
        ],
    )


def mark_applied(proposal_id: str, by: str, applied_on: str, note: str = "") -> dict:
    """A person applied an approved change by hand (no live handler yet). Records it and starts the follow-up."""
    if not str(by).strip() or str(by).startswith("policy:"):
        return _err("by must name the person who applied the change")
    try:
        day = date.fromisoformat(applied_on)
    except ValueError:
        return _err("applied_on must be YYYY-MM-DD")
    c = con()
    p = get(proposal_id, c)
    if p is None or p["status"] != "approved":
        c.close()
        return _err("only an approved proposal can be marked applied")
    if approval_hash(proposal_id, c) != p["payload_hash"]:
        c.close()
        return _err("proposal changed after approval; approve it again first")
    detail = json.dumps({"applied_by": by.strip(), "note": note[:MAX_TEXT]})
    c.execute(
        "INSERT INTO receipts VALUES (?, 'manual', ?, 'applied', ?, now(), now(), ?) ON CONFLICT DO NOTHING",
        [p["operation_key"], proposal_id, detail, day],
    )
    c.execute("UPDATE proposals SET status = 'done' WHERE proposal_id = ?", [proposal_id])
    followup = False
    if p["expected_saving_monthly"]:
        schedule_followup(c, p, day, goals.for_app(p["application"])["follow_up_days"])
        followup = True
    c.close()
    return {"status": "ok", "data": {"proposal_id": proposal_id, "proposal_status": "done", "followup": followup}}


def list_followups(status: str | None = None) -> dict:
    c = con()
    cols = [
        "proposal_id",
        "scope_type",
        "scope",
        "applied_on",
        "due_on",
        "status",
        "baseline_daily",
        "after_daily",
        "actual_saving_30d",
        "expected_saving_monthly",
        "checked_on",
        "note",
    ]
    sql = f"SELECT {', '.join(cols)} FROM followups"  # noqa: S608  # nosec B608 - fixed columns
    rows = (
        c.execute(sql + " WHERE status = ? ORDER BY due_on", [status])
        if status
        else c.execute(sql + " ORDER BY due_on")
    ).fetchall()
    c.close()
    out = [{k: (str(v) if isinstance(v, date) else v) for k, v in zip(cols, r, strict=True)} for r in rows]
    return {"status": "ok", "data": {"count": len(out), "followups": out}}


def _print(obj) -> None:
    print(json.dumps(obj, indent=1, default=str))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Review and decide proposed changes.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list")
    ls.add_argument("--status")
    sh = sub.add_parser("show")
    sh.add_argument("proposal_id")
    for name in ("approve", "reject"):
        d = sub.add_parser(name)
        d.add_argument("proposal_id")
        d.add_argument("--by", required=True)
        d.add_argument("--note", default="")
        if name == "approve":
            d.add_argument("--hash", required=True, help=f"at least {MIN_HASH} characters of the payload hash")
    ma = sub.add_parser("mark-applied", help="record that a person applied an approved change by hand")
    ma.add_argument("proposal_id")
    ma.add_argument("--by", required=True)
    ma.add_argument("--on", required=True, dest="applied_on", help="YYYY-MM-DD")
    ma.add_argument("--note", default="")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        r = list_proposals(a.status)
    elif a.cmd == "show":
        p = get(a.proposal_id)
        r = {"status": "ok", "data": p} if p else _err(f"no proposal {a.proposal_id!r}")
    elif a.cmd == "mark-applied":
        r = mark_applied(a.proposal_id, a.by, a.applied_on, a.note)
    else:
        r = decide(a.proposal_id, a.cmd, a.by, getattr(a, "hash", None), a.note)
    _print(r)
    return 0 if r["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
