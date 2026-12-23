"""Step 19: close the loop. Did an applied change save what it promised?

For each follow-up whose due date the cost data has reached, compare average daily cost in the scope
for the same number of days before and after the change (the change day itself is left out). Outcomes:
  confirmed - saving at least 80% of the expected monthly saving (30-day basis)
  partial   - cost fell, but by less than that
  regressed - cost rose more than 5%: the finding is flagged for review and a rollback should be considered
  no_data   - no cost rows in one of the windows

Dates come from the cost data (billing_as_of), not the clock, because billing lags by a day or two.
Run by the watch before the agent starts, so the agent sees the outcomes through list_followups.
"""

from __future__ import annotations

from datetime import date, timedelta

from finops import findings, proposals

CONFIRM_SHARE = 0.8
REGRESS_RATIO = 1.05
DAYS_PER_MONTH = 30


def _avg_daily(tc, scope_type: str, scope: str, start: date, end: date) -> float | None:
    # scope_type is only ever 'application' or 'resource_id' (set by proposals.schedule_followup).
    col = "resource_id" if scope_type == "resource_id" else "application"
    rows = tc.execute(
        f"SELECT charge_date, SUM(effective_cost) FROM fact_ai_cost WHERE {col} = ? "  # noqa: S608  # nosec B608
        "AND charge_date BETWEEN ? AND ? GROUP BY 1",
        [scope, start, end],
    ).fetchall()
    return sum(r[1] for r in rows) / len(rows) if rows else None


def outcome(before: float | None, after: float | None, expected_monthly: float | None) -> tuple[str, float | None]:
    if before is None or after is None:
        return "no_data", None
    actual = round((before - after) * DAYS_PER_MONTH, 2)
    if after > before * REGRESS_RATIO:
        return "regressed", actual
    if expected_monthly and actual >= CONFIRM_SHARE * expected_monthly:
        return "confirmed", actual
    if not expected_monthly and actual > 0:
        return "confirmed", actual
    return "partial", actual


def check_due(data_date: date | None = None) -> list[dict]:
    from finops import tools

    data_date = data_date or findings._data_date()
    c = proposals.con()
    due = c.execute(
        "SELECT proposal_id, scope_type, scope, applied_on, due_on, expected_saving_monthly FROM followups "
        "WHERE status = 'pending' AND due_on <= ?",
        [data_date],
    ).fetchall()
    if not due:
        c.close()
        return []
    tc = tools._con()
    results = []
    for pid, scope_type, scope, applied_on, due_on, expected in due:
        days = (due_on - applied_on).days
        before = _avg_daily(tc, scope_type, scope, applied_on - timedelta(days=days), applied_on - timedelta(days=1))
        after = _avg_daily(tc, scope_type, scope, applied_on + timedelta(days=1), due_on)
        status, actual = outcome(before, after, expected)
        note = {
            "confirmed": "saving confirmed",
            "partial": "cost fell less than expected",
            "regressed": "cost rose after the change; consider the rollback",
            "no_data": "no cost data in one of the windows",
        }[status]
        c.execute(
            "UPDATE followups SET status = ?, baseline_daily = ?, after_daily = ?, actual_saving_30d = ?, "
            "checked_on = ?, note = ? WHERE proposal_id = ?",
            [
                status,
                None if before is None else round(before, 2),
                None if after is None else round(after, 2),
                actual,
                data_date,
                note,
                pid,
            ],
        )
        if status == "regressed":
            fid = c.execute("SELECT finding_id FROM proposals WHERE proposal_id = ?", [pid]).fetchone()[0]
            if fid:
                findings.flag_for_review(fid, f"change {pid} was followed by higher cost; consider its rollback")
        results.append(
            {"proposal_id": pid, "status": status, "actual_saving_30d": actual, "expected_saving_monthly": expected}
        )
    tc.close()
    c.close()
    return results
