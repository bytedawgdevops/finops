"""Step 18: the watch loop's memory. Findings live in their own file, so the nightly rebuild of the
curated store never wipes them, and this is the only store the agent can write to.

Each finding has a stable key (kind | scope_type | scope | topic). Recording the same problem again
updates it instead of creating a duplicate; recording a resolved problem reopens it.
"""

from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path

import duckdb

KINDS = {"anomaly", "budget", "optimisation", "capacity", "model", "allocation"}
SCOPES = {"total", "team", "application", "resource"}
MAX_TEXT = 600
SCHEMA = """
CREATE TABLE IF NOT EXISTS findings (
    finding_id VARCHAR PRIMARY KEY,
    kind VARCHAR, scope_type VARCHAR, scope VARCHAR, topic VARCHAR,
    title VARCHAR, cause VARCHAR, recommendation VARCHAR,
    impact_monthly DOUBLE, currency VARCHAR, evidence VARCHAR,
    status VARCHAR,              -- open or resolved
    first_seen DATE, last_seen DATE, times_seen INTEGER,
    resolved_on DATE, resolution VARCHAR,
    needs_review BOOLEAN, review_note VARCHAR,
    first_run_id VARCHAR, last_run_id VARCHAR,
    last_outcome VARCHAR         -- new, already_open, reopened or resolved
)"""
COLUMNS = [
    "finding_id",
    "kind",
    "scope_type",
    "scope",
    "topic",
    "title",
    "cause",
    "recommendation",
    "impact_monthly",
    "currency",
    "evidence",
    "status",
    "first_seen",
    "last_seen",
    "times_seen",
    "resolved_on",
    "resolution",
    "needs_review",
    "review_note",
    "first_run_id",
    "last_run_id",
    "last_outcome",
]


def path() -> Path:
    return Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parent.parent / "data")) / "findings.duckdb"


def _con():
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(p))
    con.execute(SCHEMA)
    return con


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def key(kind: str, scope_type: str, scope: str, topic: str) -> str:
    return "|".join(_norm(x) for x in (kind, scope_type, scope, topic))


def _err(msg: str) -> dict:
    return {"status": "error", "message": msg}


def _data_date() -> date:
    """The latest billing date in the curated store, so findings are dated by the data, not the clock."""
    try:
        from finops import tools

        return tools._con().execute("SELECT billing_as_of FROM meta").fetchone()[0]
    except Exception:  # no store yet: fall back to today  # noqa: BLE001
        return date.today()


def _row(r) -> dict:
    d = dict(zip(COLUMNS, r, strict=True))
    for k in ("first_seen", "last_seen", "resolved_on"):
        d[k] = str(d[k]) if d[k] else None
    d["evidence"] = json.loads(d["evidence"]) if d["evidence"] else None
    return d


def list_findings(status: str | None = "open") -> dict:
    if status not in (None, "open", "resolved"):
        return _err("status must be open, resolved or omitted for all")
    con = _con()
    sql = f"SELECT {', '.join(COLUMNS)} FROM findings"  # noqa: S608  # nosec B608 - fixed column list
    rows = (
        con.execute(sql + " WHERE status = ? ORDER BY last_seen DESC", [status]).fetchall()
        if status
        else con.execute(sql + " ORDER BY last_seen DESC").fetchall()
    )
    con.close()
    return {"status": "ok", "data": {"count": len(rows), "findings": [_row(r) for r in rows]}}


def record_finding(
    kind: str,
    scope_type: str,
    scope: str,
    topic: str,
    title: str,
    cause: str,
    recommendation: str,
    impact_monthly: float | None = None,
    currency: str | None = None,
    evidence: dict | list | None = None,
    run_id: str | None = None,
) -> dict:
    """Create a finding, or update the open one with the same key, or reopen a resolved one."""
    if kind not in KINDS:
        return _err(f"kind must be one of {sorted(KINDS)}")
    if scope_type not in SCOPES:
        return _err(f"scope_type must be one of {sorted(SCOPES)}")
    if not all(str(x).strip() for x in (scope, topic, title, cause, recommendation)):
        return _err("scope, topic, title, cause and recommendation are required")
    if any(len(str(x)) > MAX_TEXT for x in (title, cause, recommendation)):
        return _err(f"title, cause and recommendation must each be under {MAX_TEXT} characters")
    if impact_monthly is not None and not isinstance(impact_monthly, int | float):
        return _err("impact_monthly must be a number")
    ev = json.dumps(evidence)[:4000] if evidence is not None else None
    fid, today = key(kind, scope_type, scope, topic), _data_date()
    con = _con()
    existing = con.execute("SELECT status FROM findings WHERE finding_id = ?", [fid]).fetchone()
    values = [title, cause, recommendation, impact_monthly, currency, ev, today, run_id]
    if existing is None:
        outcome = "new"
        con.execute(
            "INSERT INTO findings VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, 1, NULL, NULL, "
            "FALSE, NULL, ?, ?, 'new')",
            [fid, kind, scope_type, scope, topic, title, cause, recommendation, impact_monthly, currency, ev]
            + [today, today, run_id, run_id],
        )
    else:
        outcome = "already_open" if existing[0] == "open" else "reopened"
        con.execute(
            "UPDATE findings SET title = ?, cause = ?, recommendation = ?, impact_monthly = ?, currency = ?, "
            "evidence = ?, last_seen = ?, last_run_id = ?, times_seen = times_seen + 1, status = 'open', "
            "resolved_on = NULL, resolution = NULL, needs_review = FALSE, review_note = NULL, last_outcome = ? "
            "WHERE finding_id = ?",
            values + [outcome, fid],
        )
    con.close()
    return {"status": "ok", "data": {"finding_id": fid, "outcome": outcome}}


def resolve_finding(finding_id: str, resolution: str, run_id: str | None = None) -> dict:
    """Mark an open finding resolved, with the evidence that the problem no longer shows."""
    if not str(resolution).strip() or len(resolution) > MAX_TEXT:
        return _err(f"resolution is required and must be under {MAX_TEXT} characters")
    con = _con()
    row = con.execute("SELECT status FROM findings WHERE finding_id = ?", [finding_id]).fetchone()
    if row is None:
        con.close()
        return _err(f"no finding {finding_id!r}")
    if row[0] == "resolved":
        con.close()
        return {"status": "ok", "data": {"finding_id": finding_id, "outcome": "already_resolved"}}
    con.execute(
        "UPDATE findings SET status = 'resolved', resolved_on = ?, resolution = ?, last_run_id = ?, "
        "last_outcome = 'resolved' WHERE finding_id = ?",
        [_data_date(), resolution, run_id, finding_id],
    )
    con.close()
    return {"status": "ok", "data": {"finding_id": finding_id, "outcome": "resolved"}}


def flag_for_review(finding_id: str, note: str) -> None:
    """Used by the watch runner (not the agent) when a finding holds figures no tool returned."""
    con = _con()
    con.execute(
        "UPDATE findings SET needs_review = TRUE, review_note = ? WHERE finding_id = ?", [note[:MAX_TEXT], finding_id]
    )
    con.close()
