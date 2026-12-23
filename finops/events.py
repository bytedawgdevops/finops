"""Step 19: start a review when something happens, not only on the morning schedule.

Wiring: an Azure budget (subscription or resource group scope) calls an action group when a threshold is
crossed; the action group calls a Logic App (or webhook), which starts the Container Apps job with the
alert body in FINOPS_EVENT_JSON. Cost anomaly alerts are email only, so anomalies stay with the daily watch.

Accepted bodies:
  - the budget alert body ("schemaId": "AIP Budget Notification"), sent when the action group does not use
    the common alert schema
  - any Azure Monitor common alert schema body ("schemaId": "azureMonitorCommonAlertSchema")

Only a small, cleaned set of fields reaches the agent, through the get_trigger_event tool, so the figures it
uses are traceable and free text in the alert (budget names are user-chosen) can't carry instructions.

Run:  python -m finops.events --file alert.json      or set FINOPS_EVENT_JSON and run python -m finops.events
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import uuid
from pathlib import Path

from finops import findings, watch

SAFE = re.compile(r"[^\w .:/@-]")
MAX_FIELD = 80
MAX_BODY = 64_000


def _clean(v) -> str | None:
    if v is None:
        return None
    return SAFE.sub("", str(v))[:MAX_FIELD] or None


def _num(v) -> float | None:
    try:
        return float(str(v).replace(",", ""))
    except (TypeError, ValueError):
        return None


def parse(body: dict) -> dict:
    """Normalise an alert body. Returns {'status': 'ok', 'event': {...}} or an error."""
    if not isinstance(body, dict):
        return {"status": "error", "message": "alert body must be a JSON object"}
    schema = body.get("schemaId")
    data = body.get("data") or {}
    if schema == "AIP Budget Notification":
        amount, spend, threshold = (
            _num(data.get("Budget")),
            _num(data.get("SpendingAmount")),
            _num(data.get("NotificationThresholdAmount")),
        )
        ev = {
            "type": "budget_threshold",
            "budget_name": _clean(data.get("BudgetName")),
            "budget_type": _clean(data.get("BudgetType")),
            "budget_amount": amount,
            "spending_amount": spend,
            "threshold_amount": threshold,
            "spent_share": round(spend / amount, 4) if amount and spend is not None else None,
            "currency": _clean(data.get("Unit")),
            "subscription_id": _clean(data.get("SubscriptionId")),
            "resource_group": _clean(data.get("ResourceGroup")),
            "budget_start": _clean(data.get("BudgetStartDate")),
        }
        if amount is None or spend is None:
            return {"status": "error", "message": "budget alert is missing Budget or SpendingAmount"}
        return {"status": "ok", "event": ev}
    if schema == "azureMonitorCommonAlertSchema":
        ess = data.get("essentials") or {}
        ev = {
            "type": "monitor_alert",
            "alert_rule": _clean(ess.get("alertRule")),
            "severity": _clean(ess.get("severity")),
            "monitor_condition": _clean(ess.get("monitorCondition")),
            "monitoring_service": _clean(ess.get("monitoringService")),
            "fired_at": _clean(ess.get("firedDateTime")),
            "targets": [_clean(t) for t in (ess.get("alertTargetIDs") or [])[:5]],
        }
        return {"status": "ok", "event": ev}
    return {"status": "error", "message": f"unsupported alert schema {_clean(schema)!r}"}


def event_dir() -> Path:
    return findings.path().parent / "events"


def save(ev: dict) -> Path:
    d = event_dir()
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{uuid.uuid4().hex[:12]}.json"
    f.write_text(json.dumps(ev, indent=1))
    return f


def get_trigger_event(event_file: str | None) -> dict:
    """Tool view of the cleaned event that started this run."""
    if not event_file or not Path(event_file).is_file():
        return {"status": "error", "message": "this run was not started by an event"}
    return {"status": "ok", "data": json.loads(Path(event_file).read_text())}


def prompt(ev: dict) -> str:
    return (
        f"An alert started this run ({ev['type']}). Call get_trigger_event for its details, investigate it "
        "with your tools, and record, update or resolve findings and propose changes as your instructions "
        "describe."
    )


async def run_event(body: dict, ask=None) -> tuple[dict, Path | None]:
    parsed = parse(body)
    if parsed["status"] != "ok":
        return {"ending": "rejected", "message": parsed["message"]}, None
    f = save(parsed["event"])
    return await watch.review(prompt(parsed["event"]), mode="event", ask=ask, event_file=str(f))


def main(argv: list[str] | None = None, ask=None) -> int:
    ap = argparse.ArgumentParser(description="Run an event-triggered FinOps review.")
    ap.add_argument("--file", help="alert body as a JSON file (default: $FINOPS_EVENT_JSON)")
    a = ap.parse_args(argv)
    raw = Path(a.file).read_text() if a.file else os.getenv("FINOPS_EVENT_JSON", "")
    if not raw or len(raw) > MAX_BODY:
        print("no alert body (use --file or FINOPS_EVENT_JSON, at most 64 KB)", file=sys.stderr)
        return 2
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        print("alert body is not valid JSON", file=sys.stderr)
        return 2
    s, md = asyncio.run(run_event(body, ask))
    if md is None:
        print(s["message"], file=sys.stderr)
        return 2 if s["ending"] == "rejected" else 1
    print(md.read_text())
    return 0 if s["ending"] == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
