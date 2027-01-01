"""Step 4: deterministic, read-only tools. The LLM calls these; it never computes figures itself."""

from __future__ import annotations

import math
import os
import re
import statistics as st
from datetime import date, timedelta
from pathlib import Path

import duckdb

from finops.guidance import framework_guidance  # listed in TOOLS

DB = Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parent.parent / "data")) / "finops.duckdb"
GROUPS = {"team", "application", "model", "deployment_type", "resource_id"}
UTIL_TARGET = 0.75  # FinOps Foundation example target for dedicated capacity peak


def _con(db: Path | None = None):
    return duckdb.connect(str(db or DB), read_only=True)


def _envelope(con, start, end, data, status="ok", note=None) -> dict:
    as_of = con.execute("SELECT billing_as_of FROM meta").fetchone()[0]
    if end and date.fromisoformat(str(end)) > as_of:
        status, note = "stale", f"billing data only runs to {as_of}"
    dq = (
        con.execute(
            "SELECT COUNT(*) FROM data_quality WHERE status <> 'ok' AND charge_date BETWEEN ? AND ?", [start, end]
        ).fetchone()[0]
        if start and end
        else 0
    )
    if dq and status == "ok":
        status, note = "partial", f"{dq} day(s) in the window are unreconciled"
    out = {"status": status, "data_as_of": str(as_of), "query_window": [str(start), str(end)], "data": data}
    if note:
        out["note"] = note
    return out


def _currency(con) -> str:
    """Billing currency from the data (FOCUS BillingCurrency), never assumed."""
    return con.execute("SELECT currency FROM meta").fetchone()[0] or "unknown"


def _error(reason: str) -> dict:
    return {"status": "error", "reason": reason, "data": None}


def get_spend(start: str, end: str, group_by: str = "team", db: Path | None = None) -> dict:
    """Effective cost by one dimension, with Unallocated kept as its own row."""
    if group_by not in {"team", "application", "resource_id"}:
        return _error(f"group_by must be team, application or resource_id, not {group_by!r}")
    con = _con(db)
    # Identifiers below come only from the allow-lists checked above; values are bound parameters.
    sql = f"SELECT {group_by}, SUM(effective_cost) FROM fact_ai_cost WHERE charge_date BETWEEN ? AND ? GROUP BY 1"  # noqa: S608  # nosec B608
    rows = con.execute(sql + " ORDER BY 2 DESC", [start, end]).fetchall()
    total = sum(r[1] for r in rows)
    data = {
        "currency": _currency(con),
        "total": round(total, 2),
        "rows": [
            {"dimension": d, "cost": round(c, 2), "share_pct": round(100 * c / total, 1) if total else None}
            for d, c in rows
        ],
    }
    return _envelope(con, start, end, data)


def get_usage(
    start: str, end: str, group_by: str = "application", metric: str = "input_tokens", db: Path | None = None
) -> dict:
    metrics = {"input_tokens", "output_tokens", "cached_input_tokens", "requests"}
    if group_by not in GROUPS or metric not in metrics:
        return _error(f"group_by must be one of {sorted(GROUPS)}, metric one of {sorted(metrics)}")
    con = _con(db)
    # Identifiers below come only from the allow-lists checked above; values are bound parameters.
    sql = f"SELECT {group_by}, SUM({metric}) FROM fact_llm_request WHERE CAST(ts AS DATE) BETWEEN ? AND ?"  # noqa: S608  # nosec B608
    rows = con.execute(sql + " GROUP BY 1 ORDER BY 2 DESC", [start, end]).fetchall()
    return _envelope(con, start, end, {"metric": metric, "rows": [{"dimension": d, "value": int(v)} for d, v in rows]})


def unit_cost(application: str, metric: str, start: str, end: str, db: Path | None = None) -> dict:
    """cost_per_request, cost_per_1k_tokens or tokens_per_request, with the prior period of equal length."""
    if metric not in {"cost_per_request", "cost_per_1k_tokens", "tokens_per_request"}:
        return _error(f"unknown metric {metric!r}")
    con = _con(db)
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    span = (e - s).days + 1
    periods = {"current": (s, e), "prior": (s - timedelta(days=span), s - timedelta(days=1))}
    out = {}
    for name, (ps, pe) in periods.items():
        cost = con.execute(
            "SELECT COALESCE(SUM(effective_cost),0) FROM fact_ai_cost "
            "WHERE application=? AND charge_date BETWEEN ? AND ?",
            [application, ps, pe],
        ).fetchone()[0]
        req, tok = con.execute(
            "SELECT COALESCE(SUM(requests),0), COALESCE(SUM(input_tokens+output_tokens),0) "
            "FROM fact_llm_request WHERE application=? AND CAST(ts AS DATE) BETWEEN ? AND ?",
            [application, ps, pe],
        ).fetchone()
        num, den = {
            "cost_per_request": (cost, req),
            "cost_per_1k_tokens": (cost * 1000, tok),
            "tokens_per_request": (tok, req),
        }[metric]
        out[name] = {
            "window": [str(ps), str(pe)],
            "numerator": round(num, 4),
            "denominator": int(den),
            "value": round(num / den, 6) if den else None,
            "label": None if den else "no activity",
        }
    cur, pri = out["current"]["value"], out["prior"]["value"]
    out["change_pct"] = round(100 * (cur - pri) / pri, 1) if cur is not None and pri else None
    out["metric"], out["application"] = metric, application
    return _envelope(con, start, end, out)


def daily_spend(start: str, end: str, group_by: str = "team", db: Path | None = None) -> dict:
    """Effective cost per day, split by team, application or resource_id (for trend charts)."""
    if group_by not in {"team", "application", "resource_id"}:
        return _error("group_by must be team, application or resource_id")
    con = _con(db)
    # Identifiers below come only from the allow-lists checked above; values are bound parameters.
    sql = f"SELECT charge_date, {group_by}, SUM(effective_cost) FROM fact_ai_cost WHERE charge_date BETWEEN ? AND ?"  # noqa: S608  # nosec B608
    rows = con.execute(sql + " GROUP BY 1, 2 ORDER BY 1, 2", [start, end]).fetchall()
    data = {
        "currency": _currency(con),
        "group_by": group_by,
        "rows": [{"date": str(d), "dimension": g, "cost": round(c, 2)} for d, g, c in rows],
    }
    return _envelope(con, start, end, data)


def detect_anomalies(
    start: str,
    end: str,
    group_by: str = "application",
    weeks: int = 8,
    threshold: float = 4.0,
    min_cost: float = 25.0,
    db: Path | None = None,
) -> dict:
    """Robust z-score (median/MAD) against the same weekday over the trailing `weeks`."""
    if group_by not in {"team", "application", "resource_id"}:
        return _error("group_by must be team, application or resource_id")
    con = _con(db)
    # Identifiers below come only from the allow-lists checked above; values are bound parameters.
    sql = f"SELECT {group_by}, charge_date, SUM(effective_cost) FROM fact_ai_cost GROUP BY 1, 2"  # noqa: S608  # nosec B608
    daily = con.execute(sql).fetchall()
    series: dict[str, dict[date, float]] = {}
    for g, d, c in daily:
        series.setdefault(g, {})[d] = c
    found = []
    d = date.fromisoformat(start)
    while d <= date.fromisoformat(end):
        for g, s in series.items():
            x = s.get(d)
            hist = [s[d - timedelta(weeks=w)] for w in range(1, weeks + 1) if d - timedelta(weeks=w) in s]
            if x is None or len(hist) < 4 or x < min_cost:
                continue
            med = st.median(hist)
            mad = st.median([abs(h - med) for h in hist])
            scale = max(1.4826 * mad, 0.05 * med, 1e-9)
            z = (x - med) / scale
            if z > threshold:
                found.append(
                    {
                        "dimension": g,
                        "date": str(d),
                        "actual": round(x, 2),
                        "expected": round(med, 2),
                        "robust_z": round(z, 1),
                        "history_points": len(hist),
                        "top_driver": _driver(con, group_by, g, d, weeks),
                    }
                )
        d += timedelta(days=1)
    return _envelope(
        con,
        start,
        end,
        {"anomalies": found, "method": f"robust z > {threshold}, same weekday, {weeks} weeks, min cost {min_cost}"},
    )


def _driver(con, group_by, g, d, weeks):
    if group_by not in GROUPS:
        return None
    q = "SELECT SUM(requests), SUM(input_tokens+output_tokens) FROM fact_llm_request"
    # Identifiers below come only from the allow-lists checked above; values are bound parameters.
    q += f" WHERE {group_by}=? AND CAST(ts AS DATE)=?"  # noqa: S608
    req, tok = con.execute(q, [g, d]).fetchone()
    base = [con.execute(q, [g, d - timedelta(weeks=w)]).fetchone() for w in range(1, weeks + 1)]
    base = [b for b in base if b[0]]
    if not req or not base:
        return "no usage data (possible price or non-token charge change)"
    b_req = st.median(b[0] for b in base)
    b_tpr = st.median(b[1] / b[0] for b in base)
    req_ratio, tpr_ratio = req / b_req, (tok / req) / b_tpr
    return f"request volume x{req_ratio:.1f}" if req_ratio >= tpr_ratio else f"tokens per request x{tpr_ratio:.1f}"


def capacity_check(resource_id: str, start: str, end: str, db: Path | None = None) -> dict:
    con = _con(db)
    cap = con.execute("SELECT capacity_tokens_per_hour FROM dim_capacity WHERE resource_id=?", [resource_id]).fetchone()
    if not cap:
        return _error(f"no provisioned capacity recorded for {resource_id}")
    peak, fb, req = con.execute(
        """
        SELECT MAX(tok), SUM(fb), SUM(req) FROM (
          SELECT date_trunc('hour', ts) h, SUM(input_tokens - cached_input_tokens + output_tokens) tok,
                 SUM(fallback_to_shared) fb, SUM(requests) req
          FROM fact_llm_request WHERE resource_id=? AND CAST(ts AS DATE) BETWEEN ? AND ? GROUP BY 1)""",
        [resource_id, start, end],
    ).fetchone()
    util = peak / cap[0] if peak else 0.0
    fb_share = fb / req if req else None
    if util < UTIL_TARGET * 0.6 and (fb_share or 0) == 0:
        rec = "oversized: consider reducing provisioned capacity toward the ~75% peak target"
    elif util >= 0.95 or (fb_share or 0) > 0.05:
        rec = "undersized or spiky: review capacity or spillover settings"
    else:
        rec = "within range"
    return _envelope(
        con,
        start,
        end,
        {
            "resource_id": resource_id,
            "peak_utilization": round(util, 3),
            "target_peak_utilization": UTIL_TARGET,
            "fallback_share": round(fb_share, 4) if fb_share is not None else None,
            "recommendation": rec,
            "note": "peak = busiest hour's uncached tokens / capacity tokens per hour",
        },
    )


def scan_optimizations(start: str, end: str, db: Path | None = None) -> dict:
    """Rule-based optimization scan. Savings are estimates for the window, scaled to 30 days."""
    con = _con(db)
    days = (date.fromisoformat(end) - date.fromisoformat(start)).days + 1
    rows = con.execute(
        """
        SELECT q.application, q.model, q.deployment_type, SUM(q.requests), SUM(q.input_tokens),
               SUM(q.output_tokens), SUM(q.cached_input_tokens), AVG(q.prompt_hash_repeat_share),
               ANY_VALUE(r.price_input_per_1m), ANY_VALUE(r.price_cached_per_1m), ANY_VALUE(r.price_output_per_1m)
        FROM fact_llm_request q JOIN dim_rate_card r USING (model, deployment_type)
        WHERE CAST(q.ts AS DATE) BETWEEN ? AND ? GROUP BY 1, 2, 3""",
        [start, end],
    ).fetchall()
    # Right-sizing target: the cheapest small-tier standard model in the rate card.
    small = con.execute(
        "SELECT model, price_input_per_1m, price_output_per_1m FROM dim_rate_card "
        "WHERE tier='small' AND deployment_type='standard' ORDER BY price_input_per_1m LIMIT 1"
    ).fetchone()
    tiers = dict(con.execute("SELECT model, ANY_VALUE(tier) FROM dim_rate_card GROUP BY 1").fetchall())
    per_month = 30 / days
    recs = []
    for app, model, dtype, req, tin, tout, tc, repeat, pin, pc, pout in rows:
        if dtype == "provisioned":
            continue  # handled by capacity_check
        if repeat > 0.5 and tc / tin < 0.2:
            cacheable = tin * repeat - tc
            recs.append(
                {
                    "application": app,
                    "lever": "prompt caching",
                    "evidence": f"{repeat:.0%} of prompts share a prefix; cached share is {tc / tin:.0%}",
                    "est_monthly_saving": round(cacheable * (pin - pc) / 1e6 * per_month, 2),
                    "quality_risk": "none expected (same prompt, same output); saving is before cache-write charges",
                    "confidence": "medium",
                }
            )
        if small and tiers.get(model) == "large" and tout / req <= 20 and tin / req <= 1000:
            now = ((tin - tc) * pin + tc * pc + tout * pout) / 1e6
            alt = (tin * small[1] + tout * small[2]) / 1e6
            recs.append(
                {
                    "application": app,
                    "lever": "model right-sizing",
                    "evidence": f"avg {tin / req:.0f} input / {tout / req:.0f} output tokens per request "
                    f"on {model}, a large-tier model (short, structured task); compare {small[0]}",
                    "est_monthly_saving": round((now - alt) * per_month, 2),
                    "quality_risk": "run an accuracy evaluation on the smaller model before switching",
                    "confidence": "medium",
                }
            )
        if tin / req > 4000 and tin / max(tout, 1) > 10:
            recs.append(
                {
                    "application": app,
                    "lever": "token reduction",
                    "evidence": f"avg {tin / req:.0f} input tokens per request, {tin / max(tout, 1):.0f}x the output",
                    "est_monthly_saving": None,
                    "quality_risk": "trimming context can drop needed facts; test answers before rollout",
                    "confidence": "low (saving depends on how much context can be cut)",
                }
            )
    recs.sort(key=lambda r: r["est_monthly_saving"] or 0, reverse=True)
    return _envelope(con, start, end, {"currency": _currency(con), "recommendations": recs})


def forecast(
    application: str,
    horizon_months: int = 3,
    saving_pct: float = 0.0,
    price_change_pct: float = 0.0,
    as_of: str | None = None,
    db: Path | None = None,
) -> dict:
    """cost_m = V * T * P * (1 - s) + C_infra, from the trailing 28 days. Band = +/- 2 sd of daily cost x sqrt(30)."""
    con = _con(db)
    end = date.fromisoformat(as_of) if as_of else con.execute("SELECT billing_as_of FROM meta").fetchone()[0]
    start = end - timedelta(days=27)
    daily = [
        r[0]
        for r in con.execute(
            "SELECT SUM(effective_cost) FROM fact_ai_cost WHERE application=? "
            "AND charge_date BETWEEN ? AND ? GROUP BY charge_date",
            [application, start, end],
        ).fetchall()
    ]
    if not daily:
        return _error(f"no cost history for {application}")
    mean, sd = st.mean(daily), (st.stdev(daily) if len(daily) > 1 else 0.0)
    month = mean * 30.4 * (1 + price_change_pct / 100) * (1 - saving_pct / 100)
    band = 2 * sd * (30.4**0.5)
    points = [
        {
            "month_offset": m,
            "cost": round(month, 2),
            "low": round(max(month - band, 0), 2),
            "high": round(month + band, 2),
        }
        for m in range(1, horizon_months + 1)
    ]
    return _envelope(
        con,
        str(start),
        str(end),
        {
            "application": application,
            "currency": _currency(con),
            "points": points,
            "assumptions": {
                "baseline_daily_cost": round(mean, 2),
                "saving_pct": saving_pct,
                "price_change_pct": price_change_pct,
                "note": "flat volume; add growth and component inventory (step 9) for real forecasts",
            },
        },
    )


# --- Model and budget advice (guide step 14) -------------------------------------------------------
# Proposed settings: change them to match your organisation's policy.
PRICE_MAX_AGE_DAYS = 30  # catalog prices older than this make results "stale"
RETIRE_WINDOW_DAYS = 90  # never recommend a model retiring within this many days
RETIRE_WARN_DAYS = 180  # warn (don't exclude) when a model retires within this many days

# Image input: billable tokens = 32px patches x the model's multiplier (OpenAI vision guide, checked
# 2026-12-24). Budget: (max patches, max side in px) the image is scaled into first; None = not recorded.
IMAGE_PATCH = {
    "gpt-6-astra": (1.2, (2500, 65535)), "gpt-5.6-sol": (1.2, (2500, 2048)), "gpt-5.6-terra": (1.2, (2500, 2048)),
    "gpt-5.6-luna": (1.2, (2500, 2048)), "gpt-5.5": (1.2, (2500, 2048)), "gpt-5.4": (1.2, (2500, 2048)),
    "gpt-5.4-mini": (1.2, (2500, 2048)), "gpt-5.4-nano": (1.2, (2500, 2048)), "gpt-5.2": (1.2, (6144, 2048)),
    "gpt-5-mini": (1.2, None), "gpt-5-nano": (1.5, None), "gpt-4.1-mini": (1.62, (6144, 2048)),
    "gpt-4.1-nano": (2.46, None), "o4-mini": (1.72, None),
}  # fmt: skip
IMAGE_MAX_PATCHES = 30_000  # requests above this are rejected


def image_tokens(model: str, width: int, height: int) -> tuple[int | None, str]:
    """Billable input tokens for one image at high detail, with how they were counted."""
    if model not in IMAGE_PATCH:
        return None, f"image token rule not recorded for {model}"
    mult, budget = IMAGE_PATCH[model]
    w, h = float(width), float(height)
    note = ""
    if budget:
        max_patches, max_side = budget
        if max(w, h) > max_side:
            k = max_side / max(w, h)
            w, h = w * k, h * k
        if math.ceil(w / 32) * math.ceil(h / 32) > max_patches:
            k = math.sqrt(max_patches * 32 * 32 / (w * h))
            while math.ceil(w * k / 32) * math.ceil(h * k / 32) > max_patches:
                k *= 0.99
            w, h = w * k, h * k
        if (w, h) != (float(width), float(height)):
            note = f", scaled to {w:.0f}x{h:.0f}"
    else:
        note = ", patch budget not recorded (counted at full size)"
    patches = math.ceil(w / 32) * math.ceil(h / 32)
    if patches > IMAGE_MAX_PATCHES:
        return None, f"{patches} patches exceeds the {IMAGE_MAX_PATCHES:,} limit: the API rejects it"
    return math.ceil(patches * mult), f"{patches} patches x {mult}{note}"


def _retire_warning(model: str, m: dict, today: date) -> str | None:
    if m.get("retirement_date") and (left := (m["retirement_date"] - today).days) <= RETIRE_WARN_DAYS:
        return f"{model} retires {m['retirement_date']} ({left} days): plan the migration and price its successor"
    return None


def _lifecycle(con, model: str) -> dict | None:
    """Lifecycle row (Microsoft's stage, retirement date, replacements) or None when not recorded."""
    try:
        row = con.execute(
            "SELECT version, lifecycle, retirement_date, regional_replacement, global_replacement, source "
            "FROM dim_model_lifecycle WHERE model = ?",
            [model],
        ).fetchone()
    except duckdb.Error:  # older stores without the table
        return None
    if not row:
        return None
    keys = ["version", "lifecycle", "retirement_date", "regional_replacement", "global_replacement", "source"]
    out = dict(zip(keys, row, strict=True))
    for k in ("version", "retirement_date"):  # read_csv_auto reads ISO-like strings as dates
        out[k] = str(out[k]) if out[k] else None
    return out


def _deployability(con, model: str, existing_customer: bool, deployment: str = "global") -> str | None:
    """Why a new deployment can't be created (Deprecated and not an existing customer), else None."""
    lc = _lifecycle(con, model)
    if not lc or lc["lifecycle"] != "Deprecated" or existing_customer:
        return None
    regional = deployment == "regional"
    repl = lc["regional_replacement"] if regional else lc["global_replacement"]
    msg = (
        f"{model} {lc['version']} is Deprecated: new customers can't create deployments (only subscriptions that "
        "have deployed this version before can); pass existing_customer=True if that applies"
    )
    if repl:
        msg += f"; Microsoft's {'regional' if regional else 'global/data zone'} replacement is {repl}"
    return msg


def _convert(
    out: dict, total_key: str, prices, to_currency: str | None, fx_rate: float | None, gst_rate: float
) -> dict:
    """Adds the total in another currency, ex and inc GST/VAT. The rate is the one given, else the stored rate."""
    if not to_currency and not gst_rate:
        return out
    data = out["data"]
    have = (data.get("currency") or "").upper()
    want = (to_currency or have).upper()
    rate, basis = 1.0, "no conversion"
    if want != have:
        if fx_rate is not None:
            rate, basis = fx_rate, "rate supplied with the question"
        elif prices is not None and (stored := prices.get(f"fx/{have.lower()}/{want.lower()}")) is not None:
            rate, basis = stored, "stored rate (see prices_used)"
        else:
            return {
                **out,
                "status": "partial",
                "note": "; ".join(x for x in [out.get("note"), f"no {have}->{want} rate: pass fx_rate"] if x),
            }
    total = data.get(total_key) or 0.0
    ex = total * rate
    data["converted"] = {
        "currency": want, "fx_rate": rate, "fx_basis": basis, "total_ex_tax": round(ex, 2),
        "tax_rate": gst_rate, "tax": round(ex * gst_rate, 2), "total_inc_tax": round(ex * (1 + gst_rate), 2),
        "note": "compare a budget cap with the total on the same tax basis (ex or inc) and in the same currency",
    }  # fmt: skip
    return out


CACHE_WRITE_SHARE = 0.03  # share of input written to the cache when a what-if turns caching on
P90_Z = 1.2816  # one-sided 90% normal quantile; assumes independent days
BUDGET_SCOPES = {"total", "team", "application"}
MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _window(con, start, end):
    """The given window, or the last 30 days of billing data."""
    if start and end:
        return date.fromisoformat(start), date.fromisoformat(end)
    e = con.execute("SELECT billing_as_of FROM meta").fetchone()[0]
    return e - timedelta(days=29), e


def _catalog(con) -> dict:
    cols = [
        "model",
        "tier",
        "pi",
        "pc",
        "pw",
        "po",
        "context_window",
        "tools_api",
        "regions",
        "retirement_date",
        "approved",
        "price_as_of",
        "source",
        "pli",
        "plc",
        "plo",
        "pw12",
        "long_threshold",
    ]
    rows = con.execute(
        "SELECT model, tier, price_input_per_1m, price_cached_per_1m, price_cache_write_per_1m, "
        "price_output_per_1m, context_window, tools_api, regions, retirement_date, approved, price_as_of, "
        "source, price_long_input_per_1m, price_long_cached_per_1m, price_long_output_per_1m, "
        "price_cache_write_12h_per_1m, TRY_CAST(long_context_threshold AS BIGINT) FROM dim_model_catalog"
    ).fetchall()
    return {r[0]: dict(zip(cols, r, strict=True)) for r in rows}


def _cost(m: dict, tin, tc, tw, tout) -> float:
    """Same formula as the pipeline's reconciliation: uncached input, cached input, cache writes, output."""
    return ((tin - tc - tw) * m["pi"] + tc * m["pc"] + tw * m["pw"] + tout * m["po"]) / 1e6


def _mix(con, application, s, e):
    """The app's token mix in the window, or None if it had no requests."""
    row = con.execute(
        "SELECT ANY_VALUE(model), ANY_VALUE(deployment_type), SUM(requests), SUM(input_tokens), "
        "SUM(cached_input_tokens), SUM(cache_write_tokens), SUM(output_tokens) "
        "FROM fact_llm_request WHERE application=? AND CAST(ts AS DATE) BETWEEN ? AND ?",
        [application, s, e],
    ).fetchone()
    return None if not row[2] else row


def _latest_eval(con, application, model):
    return con.execute(
        "SELECT pass_rate, eval_set, cases, eval_date FROM dim_model_eval WHERE application=? AND model=? "
        "ORDER BY eval_date DESC LIMIT 1",
        [application, model],
    ).fetchone()


def _price_check(out: dict, catalog: dict, today: date) -> dict:
    oldest = min(m["price_as_of"] for m in catalog.values())
    if (today - oldest).days > PRICE_MAX_AGE_DAYS:
        out["status"] = "stale"
        out["note"] = f"model prices are from {oldest}, older than {PRICE_MAX_AGE_DAYS} days: refresh the catalog"
    return out


def _exclusions(m: dict, req, region, today: date) -> list[str]:
    reasons = []
    if not m["approved"]:
        reasons.append("not on the approved-models list")
    if m["retirement_date"] and (m["retirement_date"] - today).days <= RETIRE_WINDOW_DAYS:
        reasons.append(f"retires {m['retirement_date']}")
    if region and region not in (m["regions"] or "").split(";"):
        reasons.append(f"not available in {region}")
    if req:
        needs_tools, api, min_ctx = req
        if m["context_window"] < min_ctx:
            reasons.append(f"context window {m['context_window']} < {min_ctx} needed")
        if needs_tools and m["tools_api"] == "responses_only" and api != "responses":
            reasons.append("tool calling needs the Responses API; this app uses Chat Completions")
    return reasons


def _retirement_warnings(
    models: list[str], catalog: dict, candidates: list[dict], today: date, lifecycle: dict | None = None
) -> list[dict]:
    """Models retiring within RETIRE_WARN_DAYS, with the cheapest passing candidate that outlives the window."""
    lifecycle = lifecycle or {}
    out = []
    for name in dict.fromkeys(models):
        m = catalog.get(name)
        if not m or not (warn := _retire_warning(name, m, today)):
            continue
        lasting = [
            c for c in candidates
            if c["meets_quality_bar"] and c["model"] != name
            and not (catalog[c["model"]]["retirement_date"]
                     and (catalog[c["model"]]["retirement_date"] - today).days <= RETIRE_WARN_DAYS)
        ]  # fmt: skip
        nxt = lasting[0] if lasting else None
        out.append({
            "model": name, "retires": str(m["retirement_date"]), "days_left": (m["retirement_date"] - today).days,
            "warning": warn, "lifecycle": lifecycle.get(name),
            "replacement": {"model": nxt["model"], "deployment": nxt["deployment"], "monthly_cost": nxt["monthly_cost"]}
            if nxt else None,
            "replacement_note": None if nxt else "no passing candidate inside the boundary outlives the window; "
            "price provisioned throughput or another deployment type before the retirement date",
        })  # fmt: skip
    return out


def recommend_model(
    application: str,
    start: str | None = None,
    end: str | None = None,
    region: str | None = None,
    today: str | None = None,
    db: Path | None = None,
    data_boundary: str | None = None,
    home_region: str | None = None,
    existing_customer: bool = False,
) -> dict:
    """Cheapest approved model that meets the app's needs and passes its quality bar, priced on the
    app's real token mix. Never recommends a model without an eval result for that app. With a data
    boundary (region or data_zone), only deployment types that keep processing inside it count, priced at
    that deployment type's own rates."""
    con = _con(db)
    catalog = _catalog(con)
    if not catalog:
        return _error("no model catalog loaded (model_catalog.csv)")
    req = _requirements(con, application)
    if not req:
        return _error(f"no requirements recorded for {application} (app_requirements.csv)")
    boundary = (data_boundary or req["data_boundary"]).strip().lower()
    if boundary not in BOUNDARIES:
        return _error(f"data_boundary must be one of {sorted(BOUNDARIES)}")
    home = (home_region or (region if boundary != "none" else None) or req["home_region"] or "").lower() or None
    if boundary != "none" and not home:
        return _error(f"data_boundary {boundary} needs home_region (the region the data must stay in)")
    req_row = (req["needs_tools"], req["api"], req["min_context_tokens"], req["quality_bar"])
    s, e = _window(con, start, end)
    mix = _mix(con, application, s, e)
    if not mix:
        return _error(f"no usage for {application} between {s} and {e}")
    model, dtype, _req, tin, tc, tw, tout = mix
    today_d = date.fromisoformat(today) if today else date.today()
    per_month = 30 / ((e - s).days + 1)
    bar = req_row[3]
    if dtype == "provisioned":
        data = {
            "application": application,
            "status": "not_applicable",
            "reason": "runs on provisioned capacity billed hourly; use capacity_check to size it",
        }
        return _price_check(_envelope(con, str(s), str(e), data), catalog, today_d)
    if model not in catalog:
        return _error(f"current model {model} is not in the model catalog")

    def placed(name: str, m: dict) -> tuple[dict | None, str, list[str], bool]:
        """(priced model, deployment, reasons it can't be ranked, offered inside the boundary at all)."""
        if boundary == "none":
            return m, "global_standard (catalog price)", [], True
        allowed_types = ALLOWED_PAYGO[boundary]
        deps = _deployments(con, name, home)
        allowed = [d for d in deps if d["deployment_type"] in allowed_types]
        if not allowed:
            have = sorted({d["deployment_type"] for d in deps})
            where = f" (offered there only as {', '.join(have)})" if have else ""
            return None, "", [f"not offered as {' or '.join(allowed_types)} in {home}{where}"], False
        priced = [d for d in allowed if _priced(d)]
        if not priced:
            dep = allowed[0]["deployment_type"]
            return None, dep, [f"no {dep} price for {home} in model_deployments.csv"], True
        d = min(priced, key=lambda x: x["pi"] + x["po"])
        pw = d["pw"] if d["pw"] is not None else m["pw"]
        return (
            {**m, "pi": d["pi"], "pc": d["pc"] if d["pc"] is not None else d["pi"], "pw": pw, "po": d["po"]},
            (d["deployment_type"] + (f" ({d['data_zone']} zone)" if d["data_zone"] else "")),
            [],
            True,
        )

    cur_m, cur_dep, cur_why, current_compliant = placed(model, catalog[model])
    # An offered but unpriced current deployment is costed at the catalog (Global) price and flagged.
    current_cost = _cost(cur_m or catalog[model], tin, tc, tw, tout) * per_month
    cur_eval = _latest_eval(con, application, model)
    candidates, excluded = [], []
    for name, m in catalog.items():
        reasons = _exclusions(m, req_row[:3], region if boundary == "none" else None, today_d)
        pm, dep, why, _offered = placed(name, m)
        reasons += why
        dep_kind = "regional" if "regional" in dep else "global"
        if name != model and (blocked := _deployability(con, name, existing_customer, dep_kind)):
            reasons.append(blocked.split(";")[0])
        if reasons:
            excluded.append({"model": name, "reasons": reasons})
            continue
        ev = _latest_eval(con, application, name)
        candidates.append(
            {
                "model": name,
                "deployment": dep,
                "monthly_cost": round(_cost(pm, tin, tc, tw, tout) * per_month, 2),
                "pass_rate": ev[0] if ev else None,
                "meets_quality_bar": (ev[0] >= bar) if ev else None,
                "eval": f"{ev[1]}, {ev[2]} cases, {ev[3]}" if ev else "no eval for this app",
            }
        )
    candidates.sort(key=lambda c: c["monthly_cost"])
    current_ok = cur_eval is not None and cur_eval[0] >= bar and current_compliant
    passing = [c for c in candidates if c["meets_quality_bar"]]
    cheaper_pass = [c for c in passing if c["monthly_cost"] < current_cost and c["model"] != model]
    best = cheaper_pass[0] if cheaper_pass else None
    if not current_ok and passing and not best:
        best = passing[0]  # quality or residency first: the cheapest model that passes, even if it costs more
    limit = best["monthly_cost"] if best else (current_cost if current_compliant else float("inf"))
    untested = [c["model"] for c in candidates if c["pass_rate"] is None and c["monthly_cost"] < limit]
    provisioned = (
        sorted(
            r[0]
            for r in con.execute(
                "SELECT model FROM dim_model_deployments WHERE region = ? AND deployment_type = ?",
                [home, "regional_provisioned" if boundary == "region" else "data_zone_provisioned"],
            ).fetchall()
        )
        if boundary != "none"
        else []
    )

    if not current_compliant and best:
        status, next_step = (
            "move_for_residency",
            f"{model} can't run inside the {boundary} boundary ({cur_why[0]}); move to {best['model']}",
        )
    elif not current_compliant and untested:
        status, next_step = (
            "candidate_needs_eval",
            f"{model} can't run inside the {boundary} boundary; run the {application} eval set on: "
            + ", ".join(untested),
        )
    elif not current_compliant:
        status = "no_compliant_model"
        next_step = f"no approved pay-as-you-go model runs inside the {boundary} boundary in {home}; " + (
            f"price provisioned throughput with ptu_vs_paygo for: {', '.join(provisioned)}"
            if provisioned
            else "no provisioned option is recorded either"
        )
    elif best and best["monthly_cost"] < current_cost:
        status, next_step = "recommended", f"canary {best['model']} on a share of traffic, then switch"
    elif best:
        status, next_step = "upgrade_for_quality", f"current model is below the {bar:.0%} bar; move to {best['model']}"
    elif untested:
        status, next_step = "candidate_needs_eval", f"run the {application} eval set on: {', '.join(untested)}"
    else:
        status, next_step = "keep_current", "no cheaper model passes the quality bar"

    data = {
        "application": application,
        "currency": _currency(con),
        "status": status,
        "data_boundary": boundary,
        "home_region": home,
        "current": {
            "model": model,
            "monthly_cost": round(current_cost, 2),
            "pass_rate": cur_eval[0] if cur_eval else None,
            "deployment": cur_dep or None,
            "inside_boundary": current_compliant,
            "priced_at": "deployment price"
            if cur_m and not cur_why
            else "catalog Global price (deployment price missing)",
        },
        "quality_bar": bar,
        "recommendation": (
            {**best, "est_monthly_saving": round(current_cost - best["monthly_cost"], 2)} if best else None
        ),
        "needs_eval": untested,
        "candidates": candidates,
        "excluded": excluded,
        "next_step": next_step,
        "provisioned_options_in_boundary": provisioned,
        "boundary_note": _boundary_note(con, boundary, home),
        "retirement_warnings": _retirement_warnings(
            [x for x in [model, best["model"] if best else None] if x],
            catalog,
            candidates,
            today_d,
            {n: _lifecycle(con, n) for n in [model, best["model"] if best else None] if n},
        ),
        "assumptions": "same token mix and cached share as the window, scaled to 30 days; list prices of the "
        "deployment type shown on each candidate (catalog prices are Global Standard)",
    }
    return _price_check(_envelope(con, str(s), str(e), data), catalog, today_d)


def what_if(
    application: str,
    model: str | None = None,
    cache_rate: float | None = None,
    volume_change_pct: float = 0.0,
    start: str | None = None,
    end: str | None = None,
    today: str | None = None,
    db: Path | None = None,
) -> dict:
    """Monthly cost of one app now vs a scenario: another model, a cached share of input, a volume change."""
    if cache_rate is not None and not 0 <= cache_rate <= 0.95:
        return _error("cache_rate is the cached share of input tokens, between 0 and 0.95")
    if volume_change_pct <= -100:
        return _error("volume_change_pct must be greater than -100")
    con = _con(db)
    catalog = _catalog(con)
    if not catalog:
        return _error("no model catalog loaded (model_catalog.csv)")
    s, e = _window(con, start, end)
    mix = _mix(con, application, s, e)
    if not mix:
        return _error(f"no usage for {application} between {s} and {e}")
    cur_model, dtype, _req, tin, tc, tw, tout = mix
    if dtype == "provisioned":
        return _error(f"{application} runs on provisioned capacity billed hourly; use capacity_check")
    new_model = model or cur_model
    for mdl in {cur_model, new_model}:
        if mdl not in catalog:
            return _error(f"model {mdl} is not in the model catalog")
    today_d = date.fromisoformat(today) if today else date.today()
    per_month = 30 / ((e - s).days + 1)
    f = 1 + volume_change_pct / 100
    n_in, n_out = tin * f, tout * f
    if cache_rate is None:
        n_c, n_w = tc * f, tw * f
    else:
        n_c, n_w = n_in * cache_rate, (n_in * CACHE_WRITE_SHARE if cache_rate > 0 else 0)
    now = _cost(catalog[cur_model], tin, tc, tw, tout) * per_month
    then = _cost(catalog[new_model], n_in, n_c, n_w, n_out) * per_month
    warnings = _exclusions(catalog[new_model], None, None, today_d)
    bar = con.execute("SELECT quality_bar FROM dim_app_requirements WHERE application=?", [application]).fetchone()
    ev = _latest_eval(con, application, new_model)
    if new_model != cur_model and not ev:
        warnings.append(f"no eval result for {new_model} on {application}")
    elif new_model != cur_model and bar and ev[0] < bar[0]:
        warnings.append(f"{new_model} scored {ev[0]:.0%}, below the {bar[0]:.0%} quality bar")
    data = {
        "application": application,
        "currency": _currency(con),
        "current": {"model": cur_model, "cached_share": round(tc / tin, 3), "monthly_cost": round(now, 2)},
        "scenario": {
            "model": new_model,
            "cached_share": round(n_c / n_in, 3),
            "volume_change_pct": volume_change_pct,
            "monthly_cost": round(then, 2),
        },
        "change": round(then - now, 2),
        "change_pct": round(100 * (then - now) / now, 1) if now else None,
        "warnings": warnings,
        "assumptions": f"token mix from the window scaled to 30 days; turning caching on adds cache writes "
        f"of {CACHE_WRITE_SHARE:.0%} of input",
    }
    return _price_check(_envelope(con, str(s), str(e), data), catalog, today_d)


def _scope_filter(scope_type: str) -> str:
    # Column names come only from BUDGET_SCOPES, checked by the callers.
    return "" if scope_type == "total" else f" AND {scope_type} = ?"


def _scope_daily(con, scope_type, scope, s, e) -> dict:
    params = [s, e] + ([] if scope_type == "total" else [scope])
    sql = "SELECT charge_date, SUM(effective_cost) FROM fact_ai_cost WHERE charge_date BETWEEN ? AND ?"
    sql += _scope_filter(scope_type) + " GROUP BY 1"
    return dict(con.execute(sql, params).fetchall())


def _month_bounds(month: str):
    y, m = int(month[:4]), int(month[5:])
    first = date(y, m, 1)
    nxt = date(y + (m == 12), m % 12 + 1, 1)
    return first, nxt - timedelta(days=1)


def budget_status(scope_type: str, scope: str, month: str, as_of: str | None = None, db: Path | None = None) -> dict:
    """Actual spend vs budget for a month, with alert thresholds crossed and a month-end projection."""
    if scope_type not in BUDGET_SCOPES:
        return _error(f"scope_type must be one of {sorted(BUDGET_SCOPES)}")
    if not MONTH.match(month):
        return _error("month must be YYYY-MM")
    con = _con(db)
    if scope_type == "total":
        row = con.execute(
            "SELECT SUM(amount), ANY_VALUE(alert_pcts) FROM dim_budget WHERE scope_type='team' AND month=?", [month]
        ).fetchone()
    else:
        row = con.execute(
            "SELECT SUM(amount), ANY_VALUE(alert_pcts) FROM dim_budget WHERE scope_type=? AND scope=? AND month=?",
            [scope_type, scope, month],
        ).fetchone()
    if not row or row[0] is None:
        return _error(f"no budget recorded for {scope_type} {scope} in {month} (budgets.csv)")
    budget, alerts = row[0], [int(a) for a in (row[1] or "80;100").split(";")]
    first, last = _month_bounds(month)
    billing_as_of = con.execute("SELECT billing_as_of FROM meta").fetchone()[0]
    through = min(last, billing_as_of, date.fromisoformat(as_of) if as_of else last)
    if through < first:
        data = {"scope": scope, "month": month, "budget": round(budget, 2), "actual": 0.0}
        return _envelope(con, str(first), str(first), data, status="partial", note="no billing data for this month yet")
    daily = _scope_daily(con, scope_type, scope, first, through)
    days_elapsed, days_in_month = (through - first).days + 1, (last - first).days + 1
    cum, crossed, d = 0.0, {}, first
    while d <= through:
        cum += daily.get(d, 0.0)
        for a in alerts:
            if a not in crossed and cum >= budget * a / 100:
                crossed[a] = str(d)
        d += timedelta(days=1)
    actual = cum
    complete = through == last
    run_rate = actual / days_elapsed
    projected = actual if complete else run_rate * days_in_month
    overrun_date = None
    if not complete and projected > budget and run_rate > 0 and 100 not in crossed:
        overrun_date = str(first + timedelta(days=math.ceil(budget / run_rate) - 1))
    pct = 100 * actual / budget if budget else None
    state = "over" if actual > budget else ("warning" if pct and pct >= min(alerts) else "ok")
    data = {
        "scope_type": scope_type,
        "scope": scope,
        "month": month,
        "currency": _currency(con),
        "budget": round(budget, 2),
        "actual": round(actual, 2),
        "used_pct": round(pct, 1) if pct is not None else None,
        "state": state,
        "alerts_crossed": [{"threshold_pct": a, "date": dt} for a, dt in sorted(crossed.items())],
        "month_complete": complete,
        "projected_month_end": round(projected, 2),
        "projected_overrun_date": overrun_date,
        "method": "projection = month-to-date spend / days elapsed x days in month",
    }
    return _envelope(con, str(first), str(through), data)


def budget_plan(
    scope_type: str,
    scope: str,
    month: str,
    growth_pct: float = 0.0,
    planned_saving_monthly: float = 0.0,
    apply_recommendations: bool = False,
    as_of: str | None = None,
    db: Path | None = None,
) -> dict:
    """Suggested budget for a month: trailing 28-day run rate, adjusted for growth and planned savings,
    with a P50 and P90. The suggested budget is the P90 (proposed rule)."""
    if scope_type not in BUDGET_SCOPES:
        return _error(f"scope_type must be one of {sorted(BUDGET_SCOPES)}")
    if not MONTH.match(month):
        return _error("month must be YYYY-MM")
    con = _con(db)
    end = date.fromisoformat(as_of) if as_of else con.execute("SELECT billing_as_of FROM meta").fetchone()[0]
    start = end - timedelta(days=27)
    daily = _scope_daily(con, scope_type, scope, start, end)
    if not daily:
        return _error(f"no cost history for {scope_type} {scope}")
    series = [daily.get(start + timedelta(days=i), 0.0) for i in range(28)]
    mean, sd = st.mean(series), st.stdev(series)
    first, last = _month_bounds(month)
    days = (last - first).days + 1

    rec_savings = []
    if apply_recommendations:
        params = [] if scope_type == "total" else [scope]
        sql = "SELECT DISTINCT application FROM fact_ai_cost WHERE application <> 'Unallocated'"
        sql += _scope_filter(scope_type)
        for (app,) in con.execute(sql, params).fetchall():
            r = recommend_model(app, today=str(end), db=db)
            rec = (r.get("data") or {}).get("recommendation")
            if r["status"] != "error" and r["data"]["status"] == "recommended":
                rec_savings.append({"application": app, "model": rec["model"], "saving": rec["est_monthly_saving"]})
    saving = planned_saving_monthly + sum(x["saving"] for x in rec_savings)
    p50 = max(mean * days * (1 + growth_pct / 100) - saving, 0.0)
    p90 = p50 + P90_Z * sd * days**0.5
    if scope_type == "total":
        cur_sql, params = "SELECT SUM(amount) FROM dim_budget WHERE month=? AND scope_type='team'", [month]
    else:
        cur_sql = "SELECT SUM(amount) FROM dim_budget WHERE month=? AND scope_type=? AND scope=?"
        params = [month, scope_type, scope]
    cur = con.execute(cur_sql, params).fetchone()[0]
    data = {
        "scope_type": scope_type,
        "scope": scope,
        "month": month,
        "currency": _currency(con),
        "baseline_daily_cost": round(mean, 2),
        "p50": round(p50, 2),
        "p90": round(p90, 2),
        "suggested_budget": round(p90, 2),
        "current_budget": round(cur, 2) if cur is not None else None,
        "savings_applied": round(saving, 2),
        "recommendations_applied": rec_savings,
        "assumptions": {
            "history": f"28 days to {end}",
            "growth_pct": growth_pct,
            "planned_saving_monthly": planned_saving_monthly,
            "rule": "suggested budget = P90; P90 = P50 + 1.28 x daily sd x sqrt(days), independent days",
        },
    }
    return _envelope(con, str(start), str(end), data)


# --- PTU vs pay-as-you-go and full RAG cost (guide step 16) -----------------------------------------
HOURS_PER_MONTH = 730
PTU_MIN = {"global": 15, "data_zone": 15}  # current models, Microsoft PTU sizing docs; regional varies by model
PTU_STEP = 5
PTU_DEPLOYMENTS = {"global", "data_zone", "regional"}
SEARCH_SKUS = {"none", "serverless", "basic", "s1"}
LOG_PLANS = {"analytics", "basic"}


class _Prices:
    """Looks up service prices and records which were used, missing, unverified or stale."""

    def __init__(self, con, today: date, overrides: dict | None, region: str | None = None):
        rows = con.execute(
            "SELECT service, sku, meter, unit, price, region, source, verified, price_as_of FROM dim_service_prices"
        ).fetchall()
        self.rows: dict[str, list[tuple]] = {}
        for s, k, m, u, p, r, src, v, a in rows:
            self.rows.setdefault(f"{s}/{k}/{m}", []).append((u, p, r, src, v, a))
        self.overrides, self.today, self.region = overrides or {}, today, region
        self.used, self.missing, self.unverified, self.stale = [], [], [], []

    def _pick(self, key: str):
        """The row for the asked region, else a region-neutral row, else the first row (its region is reported)."""
        rows = self.rows.get(key) or []
        wanted = [self.region] if isinstance(self.region, str) else list(self.region or [])
        exact = [r for w in wanted for r in rows if (r[2] or "").lower() == w.lower()]
        neutral = [r for r in rows if (r[2] or "").lower() in ("", "global")]
        for found in (exact, neutral, rows):
            if found:
                return found[0]
        return None

    def get(self, key: str) -> float | None:
        if key in self.overrides:
            self.used.append({"price": key, "value": self.overrides[key], "source": "supplied with the question"})
            return float(self.overrides[key])
        row = self._pick(key)
        if not row or row[1] is None:
            self.missing.append(key)
            return None
        unit, price, region, source, verified, as_of = row
        self.used.append(
            {
                "price": key,
                "value": price,
                "unit": unit,
                "region": region or None,
                "source": source,
                "verified": verified,
                "as_of": str(as_of),
            }
        )
        if not verified:
            self.unverified.append(key)
        if (self.today - as_of).days > PRICE_MAX_AGE_DAYS:
            self.stale.append(key)
        return price

    def finish(self, out: dict) -> dict:
        out["data"]["prices_used"] = self.used
        notes = []
        if self.missing:
            notes.append(f"missing prices, left out of the total: {sorted(set(self.missing))}")
        if self.unverified:
            notes.append(
                f"unverified prices (not checked against Microsoft's price list): {sorted(set(self.unverified))}"
            )
        if self.stale:
            out["status"] = "stale"
            notes.append(f"prices older than {PRICE_MAX_AGE_DAYS} days: {sorted(set(self.stale))}")
        elif (self.missing or self.unverified) and out["status"] == "ok":
            out["status"] = "partial"
        if notes:
            out["note"] = "; ".join(notes + ([out["note"]] if out.get("note") else []))
        out["data"]["price_basis"] = (
            "list prices, not negotiated EA/MCA rates, for the region shown on each price; "
            "validate final estimates in the Azure pricing calculator"
        )
        return out


DEPLOYMENT_TYPES = {
    "global_standard", "data_zone_standard", "regional_standard",
    "global_provisioned", "data_zone_provisioned", "regional_provisioned", "global_batch", "data_zone_batch",
}  # fmt: skip
BOUNDARIES = {"none", "data_zone", "region"}
# Pay-as-you-go deployment types that keep processing inside each data boundary.
ALLOWED_PAYGO = {
    "none": ("global_standard", "data_zone_standard", "regional_standard"),
    "data_zone": ("data_zone_standard", "regional_standard"),
    "region": ("regional_standard",),
}


def _deployments(con, model: str, region: str | None) -> list[dict]:
    """Where a model can run in a region, with each deployment type's own token prices (may be blank)."""
    cols = ["deployment_type", "data_zone", "pi", "pc", "pw", "po", "source", "verified", "price_as_of"]
    rows = con.execute(
        "SELECT deployment_type, data_zone, price_input_per_1m, price_cached_per_1m, price_cache_write_per_1m, "
        "price_output_per_1m, source, verified, price_as_of FROM dim_model_deployments WHERE model = ? AND region = ?",
        [model, region],
    ).fetchall()
    return [dict(zip(cols, r, strict=True)) for r in rows]


def _priced(d: dict) -> bool:
    return d["pi"] is not None and d["po"] is not None


def _requirements(con, application: str) -> dict | None:
    """The app's requirements; data_boundary and home_region default to none when the file predates them."""
    have = {r[0] for r in con.execute("DESCRIBE dim_app_requirements").fetchall()}
    extra = [c for c in ("data_boundary", "home_region") if c in have]
    cols = ["needs_tools", "api", "min_context_tokens", "quality_bar", *extra]
    row = con.execute(
        f"SELECT {', '.join(cols)} FROM dim_app_requirements WHERE application=?",  # noqa: S608  # nosec B608
        [application],
    ).fetchone()
    if not row:
        return None
    req = dict(zip(cols, row, strict=True))
    req["data_boundary"] = (req.get("data_boundary") or "none").strip().lower()
    req["home_region"] = (req.get("home_region") or "").strip().lower() or None
    return req


def _boundary_note(con, boundary: str, home: str | None) -> str | None:
    if boundary == "region":
        return f"Regional deployments only: prompts and responses are processed only in {home}"
    if boundary == "data_zone":
        zones = {
            r[0]
            for r in con.execute(
                "SELECT DISTINCT data_zone FROM dim_model_deployments WHERE region = ? AND data_zone <> ''", [home]
            ).fetchall()
            if r[0]
        }
        if "apac" in zones:
            return (
                "the Asia Pacific data zone processes data anywhere in Asia Pacific (several countries); "
                "use data_boundary region for single-country residency"
            )
        return "data zone deployments process data anywhere in the zone (US or EU member states)"
    return None


def _ptu_spec(con, model: str) -> dict | None:
    cols = ["input_tpm_per_ptu", "output_weight", "gdz_min", "gdz_step", "regional_min", "regional_step",
            "latency_target", "source"]  # fmt: skip
    row = con.execute(
        f"SELECT {', '.join(cols)} FROM dim_ptu_specs WHERE model = ?",  # noqa: S608  # nosec B608 - fixed columns
        [model],
    ).fetchone()
    return dict(zip(cols, row, strict=True)) if row else None


def _bad_overrides(overrides) -> str | None:
    if overrides is None:
        return None
    if not isinstance(overrides, dict) or not all(
        isinstance(k, str) and isinstance(v, int | float) and v >= 0 for k, v in overrides.items()
    ):
        return "overrides must map 'service/sku/meter' to a non-negative price"
    return None


def _token_month(m: dict, tin: float, tout: float, cached_share: float) -> float:
    """Monthly token cost for a hypothetical workload (cache writes not modelled)."""
    cached = tin * cached_share
    return ((tin - cached) * m["pi"] + cached * m["pc"] + tout * m["po"]) / 1e6


PAYGO_TYPE = {"global": "global_standard", "data_zone": "data_zone_standard", "regional": "regional_standard"}


def _paygo_rates(con, catalog: dict, model: str, deployment: str, region: str | None) -> tuple[dict | None, str]:
    """Pay-as-you-go rates for the deployment type, in the region when recorded. (None, why) when missing."""
    paygo_type = PAYGO_TYPE[deployment]
    m, basis = catalog[model], "Global Standard catalog price"
    if region:
        deps = {d["deployment_type"]: d for d in _deployments(con, model, region)}
        d = deps.get(paygo_type)
        if d and _priced(d):
            m = {**m, "pi": d["pi"], "pc": d["pc"] if d["pc"] is not None else d["pi"], "po": d["po"]}
            m["pw"] = d["pw"] if d["pw"] is not None else m["pw"]
            return m, f"{paygo_type} price in {region} ({d['source']}, as of {d['price_as_of']})"
        if deployment != "global":
            return None, f"no {paygo_type} price for {model} in {region} in model_deployments.csv"
    elif deployment != "global":
        basis += f"; {paygo_type} usually costs more: give region for its own price"
    return m, basis


DAYS_PER_MONTH = 30
WEEKS_PER_MONTH = 52 / 12  # 4.33


def traffic_profile(
    queries_month: float,
    business_hours_share: float = 0.7,
    working_days: int = 22,
    hours_per_day: float = 10,
    peak_factors: list[float] | None = None,
    surge_multiplier: float = 1.0,
    surge_weeks: float = 0,
    input_tokens_per_request: float | None = None,
    output_tokens_per_request: float | None = None,
    model: str | None = None,
    deployment: str = "global",
    region: str | None = None,
    today: str | None = None,
    db: Path | None = None,
) -> dict:
    """Requests per minute (average, peak, surge) from monthly volume, with the peak factor as a range, the
    tokens-per-minute quota a surge needs, and (with a model) normal, surge-week and surge-month costs with
    the weeks-in-a-month basis stated. Use its peak requests per minute for ptu_vs_paygo."""
    factors = sorted(peak_factors or [1.5, 2.0, 3.0])
    checks = [
        (queries_month > 0, "queries_month must be above zero"),
        (0 < business_hours_share <= 1, "business_hours_share must be above 0 and at most 1"),
        (1 <= working_days <= 31, "working_days must be 1-31"),
        (0 < hours_per_day <= 24, "hours_per_day must be above 0 and at most 24"),
        (0 < len(factors) <= 5 and all(1 <= f <= 20 for f in factors), "peak_factors must be 1-5 values, each 1-20"),
        (1 <= surge_multiplier <= 50, "surge_multiplier must be 1-50"),
        (0 <= surge_weeks <= DAYS_PER_MONTH / 7, "surge_weeks must be 0 to 4.3"),
        (deployment in PAYGO_TYPE, f"deployment must be one of {sorted(PAYGO_TYPE)}"),
    ]
    sizes = (input_tokens_per_request, output_tokens_per_request)
    if any(v is not None for v in sizes) or model:
        checks.append((all(v is not None and v >= 0 for v in sizes), "give input and output tokens per request"))
    for ok, msg in checks:
        if not ok:
            return _error(msg)
    con = _con(db)
    minutes = working_days * hours_per_day * 60
    avg = queries_month * business_hours_share / minutes
    label = lambda f: f"{f:g}x"  # noqa: E731
    peak = {label(f): round(avg * f, 1) for f in factors}
    surge = {label(f): round(avg * f * surge_multiplier, 1) for f in factors}
    data = {
        "currency": _currency(con),
        "business_hours_queries": round(queries_month * business_hours_share),
        "business_minutes_month": round(minutes),
        "avg_rpm_business_hours": round(avg, 2),
        "peak_rpm": peak,
        "surge_peak_rpm": surge,
        "method": f"avg = queries x {business_hours_share:g} business-hours share / ({working_days} days x "
        f"{hours_per_day:g} h x 60 min); peak = avg x peak factor (busiest minute vs the business-hours average); "
        f"surge = peak x {surge_multiplier:g}",
    }
    if input_tokens_per_request is not None:
        top = max(factors) * surge_multiplier * avg
        data["quota_tpm_at_highest_surge"] = {
            "input": round(top * input_tokens_per_request),
            "output": round(top * output_tokens_per_request),
            "peak_factor": label(max(factors)),
        }
        data["tokens_month"] = {
            "input": round(queries_month * input_tokens_per_request),
            "output": round(queries_month * output_tokens_per_request),
        }
    status, note = "ok", None
    if model:
        catalog = _catalog(con)
        if model not in catalog:
            return _error(f"model {model} is not in the model catalog")
        m, basis = _paygo_rates(con, catalog, model, deployment, region.lower() if region else None)
        if m is None:
            status, note = "partial", basis
            data["costs"] = None
        else:
            tin = queries_month * input_tokens_per_request
            tout = queries_month * output_tokens_per_request
            monthly = _cost(m, tin, 0, 0, tout)
            extra = surge_multiplier - 1
            week_30, week_433 = monthly / (DAYS_PER_MONTH / 7), monthly / WEEKS_PER_MONTH
            data["costs"] = {
                "model": model,
                "deployment": deployment,
                "price_basis": basis,
                "normal_month": round(monthly, 2),
                "whole_month_at_surge": round(monthly * surge_multiplier, 2),
                "extra_per_surge_week": {
                    "30_day_month": round(week_30 * extra, 2),
                    "4.33_weeks_a_month": round(week_433 * extra, 2),
                },
                "month_with_surge_weeks": round(monthly + week_30 * extra * surge_weeks, 2),
                "surge_weeks": surge_weeks,
                "basis": "a surge week adds (surge multiplier - 1) x one normal week; a normal week is the month "
                "x 7/30 (30-day month) or the month / 4.33 (52 weeks / 12); whole month at surge = month x "
                "multiplier; no prompt caching",
            }
    return _envelope(con, None, None, data, status=status, note=note)


def ptu_vs_paygo(
    application: str | None = None,
    input_tokens_month: float | None = None,
    output_tokens_month: float | None = None,
    model: str | None = None,
    cached_share: float = 0.0,
    deployment: str = "global",
    ptus: int | None = None,
    async_share: float = 0.0,
    today: str | None = None,
    overrides: dict | None = None,
    db: Path | None = None,
    region: str | None = None,
    peak_rpm: float | None = None,
    input_tokens_per_request: float | None = None,
    output_tokens_per_request: float | None = None,
) -> dict:
    """Monthly cost of a provisioned (PTU) deployment vs pay-as-you-go for the same tokens, for an existing
    application (last 30 days) or a hypothetical workload. PTUs are billed every hour, used or not.
    Pay-as-you-go is priced at the same deployment type (global, data zone or regional) in `region` when that
    price is recorded. With peak_rpm and per-request token sizes, PTUs are sized from Microsoft's sizing table,
    and the break-even utilisation is worked out per weighted token."""
    if deployment not in PTU_DEPLOYMENTS:
        return _error(f"deployment must be one of {sorted(PTU_DEPLOYMENTS)}")
    if not 0 <= cached_share <= 0.95 or not 0 <= async_share <= 1:
        return _error("cached_share must be 0-0.95 and async_share 0-1")
    if err := _bad_overrides(overrides):
        return _error(err)
    sizing = (peak_rpm, input_tokens_per_request, output_tokens_per_request)
    if any(v is not None for v in sizing) and not all(v is not None and v > 0 for v in sizing):
        return _error("to size PTUs give peak_rpm, input_tokens_per_request and output_tokens_per_request, all > 0")
    con = _con(db)
    catalog = _catalog(con)
    today_d = date.fromisoformat(today) if today else date.today()
    region = region.lower() if region else None
    start = end = None
    if application:
        s, e = _window(con, None, None)
        mix = _mix(con, application, s, e)
        if not mix:
            return _error(f"no usage for {application} in the last 30 days of data")
        model, dtype, _req, tin, tc, tw, tout = mix
        if dtype == "provisioned":
            return _error(f"{application} already runs on provisioned capacity; use capacity_check")
        scale = 30 / ((e - s).days + 1)
        tin, tc, tw, tout = tin * scale, tc * scale, tw * scale, tout * scale
        start, end = str(s), str(e)
        basis = f"{application}'s token mix for {s} to {e}, scaled to 30 days"
    else:
        if input_tokens_month is None or output_tokens_month is None or not model:
            return _error("give application, or input_tokens_month, output_tokens_month and model")
        if input_tokens_month < 0 or output_tokens_month < 0:
            return _error("token volumes must be non-negative")
        if model not in catalog:
            return _error(f"model {model} is not in the model catalog")
        tin, tc, tw, tout = input_tokens_month, input_tokens_month * cached_share, 0.0, output_tokens_month
        basis = "the token volumes given"

    m, paygo_basis = _paygo_rates(con, catalog, model, deployment, region)
    paygo = _cost(m, tin, tc, tw, tout) if m else None

    # PTU size: given, sized from peak load, or the smallest allowed deployment.
    spec = _ptu_spec(con, model)
    if spec:
        floor, step = (
            (spec["regional_min"], spec["regional_step"])
            if deployment == "regional"
            else (spec["gdz_min"], spec["gdz_step"])
        )
    else:
        floor, step = PTU_MIN.get(deployment), PTU_STEP
    needed = None
    if peak_rpm is not None and spec:
        per_request = input_tokens_per_request + output_tokens_per_request * spec["output_weight"]
        needed = peak_rpm * per_request / spec["input_tpm_per_ptu"]
    if ptus is None:
        if floor is None:
            return _error("give ptus for a regional deployment: no PTU sizing is recorded for this model")
        if needed is not None:
            ptus = max(floor, math.ceil(needed / step) * step)
            ptu_note = f"sized for {peak_rpm:g} requests a minute at peak ({needed:.1f} PTUs before rounding)"
        else:
            ptus, ptu_note = floor, "smallest deployment allowed; the PTUs you need come from peak load"
    else:
        if floor is not None and (ptus < floor or ptus % step):
            return _error(f"{deployment} deployments of {model} start at {floor} PTUs in steps of {step}")
        ptu_note = "PTU count as given"

    prices = _Prices(con, today_d, overrides, region)
    rate = prices.get(f"aoai_ptu/{deployment}/hourly")
    month_rate = prices.get(f"aoai_ptu/{deployment}/reservation_1m")
    year_rate = prices.get(f"aoai_ptu/{deployment}/reservation_1y")
    batch = prices.get("aoai_batch/global/discount") if async_share and paygo is not None else None
    per_ptu = {
        "hourly": rate * HOURS_PER_MONTH if rate is not None else None,
        "reservation_1m": month_rate,
        "reservation_1y": year_rate / 12 if year_rate is not None else None,
    }
    hourly, reserved_1m, reserved = (ptus * v if v is not None else None for v in per_ptu.values())
    options = [x for x in (hourly, reserved_1m, reserved) if x is not None]
    cheapest_ptu = min(options) if options else None

    breakeven = None
    if spec and paygo and options:
        weighted_m = ((tin - tc) + tout * spec["output_weight"]) / 1e6
        capacity_m = spec["input_tpm_per_ptu"] * 60 * HOURS_PER_MONTH / 1e6
        best_per_ptu = min(v for v in per_ptu.values() if v is not None)
        ptu_per_m, paygo_per_m = best_per_ptu / capacity_m, paygo / weighted_m if weighted_m else None
        if paygo_per_m:
            breakeven = {
                "weighted_tokens_month_m": round(weighted_m, 1),
                "capacity_per_ptu_month_m": round(capacity_m, 2),
                "ptu_cost_per_1m_weighted_at_full_use": round(ptu_per_m, 2),
                "paygo_cost_per_1m_weighted": round(paygo_per_m, 2),
                "utilisation_needed": round(ptu_per_m / paygo_per_m, 3),
                "output_weight": spec["output_weight"],
            }

    if paygo is None:
        verdict = f"cannot compare: {paygo_basis}"
    elif cheapest_ptu is None:
        verdict = "cannot compare: no PTU price"
    elif breakeven and breakeven["utilisation_needed"] > 1:
        verdict = (
            "pay-as-you-go is cheaper at any utilisation: PTU costs "
            f"{breakeven['ptu_cost_per_1m_weighted_at_full_use']} per 1M weighted tokens even at full use, "
            f"pay-as-you-go {breakeven['paygo_cost_per_1m_weighted']}"
        )
    elif paygo < cheapest_ptu:
        verdict = "pay-as-you-go is cheaper"
    elif breakeven:
        verdict = (
            "PTU may be cheaper, but only while average utilisation stays above "
            f"{breakeven['utilisation_needed']:.0%}; check with capacity_check before buying"
        )
    else:
        verdict = (
            "PTU may be cheaper, but only if busiest-hour traffic keeps the deployment near 75% utilisation; "
            "check with capacity_check before buying"
        )
    data = {
        "currency": _currency(con),
        "basis": basis,
        "model": model,
        "deployment": deployment,
        "region": region,
        "paygo_monthly": round(paygo, 2) if paygo is not None else None,
        "paygo_basis": paygo_basis,
        "ptus": ptus,
        "ptu_note": ptu_note,
        "ptus_needed_for_peak": round(needed, 1) if needed is not None else None,
        "ptu_hourly_monthly": round(hourly, 2) if hourly is not None else None,
        "ptu_reserved_1m_monthly": round(reserved_1m, 2) if reserved_1m is not None else None,
        "ptu_reserved_1y_monthly": round(reserved, 2) if reserved is not None else None,
        "cheapest_ptu_monthly": round(cheapest_ptu, 2) if cheapest_ptu is not None else None,
        "ptu_minus_paygo_monthly": round(cheapest_ptu - paygo, 2) if cheapest_ptu is not None and paygo else None,
        "ptu_to_paygo_ratio": round(cheapest_ptu / paygo, 1) if cheapest_ptu and paygo else None,
        "break_even": breakeven,
        "latency_target": (
            f"{spec['latency_target']} (generation speed at the stated utilisation; not time to first token)"
            if spec
            else None
        ),
        "sizing_source": spec["source"] if spec else None,
        "batch_saving_monthly": round(paygo * async_share * batch, 2) if batch is not None else None,
        "verdict": verdict,
        "assumptions": f"{HOURS_PER_MONTH} hours a month; PTUs billed every hour whether used or not; reservations "
        "at their list price per PTU (one month, or one year divided by 12); output tokens weighted as the sizing "
        "table says; cached input doesn't use PTU capacity; Batch has no Regional option, so its saving applies "
        "to global or data zone batch only",
    }
    return prices.finish(_envelope(con, start, end, data))


def rag_cost(
    input_tokens_month: float,
    output_tokens_month: float,
    model: str,
    cached_share: float = 0.0,
    semantic_cache_hit_rate: float = 0.0,
    embedding_tokens_month: float = 0.0,
    search_sku: str = "serverless",
    search_cu_hours_month: float | None = None,
    search_storage_gb: float = 0.0,
    search_replicas: int = 1,
    search_partitions: int = 1,
    redis_nodes: int = 0,
    log_gb_month: float = 0.0,
    log_plan: str = "analytics",
    conversations_month: int | None = None,
    long_context_share: float = 0.0,
    today: str | None = None,
    overrides: dict | None = None,
    db: Path | None = None,
    region: str | None = None,
    deployment: str = "global",
    images_month: int = 0,
    image_width: int = 1024,
    image_height: int = 1024,
    image_embeddings_month: int = 0,
    vision_text_queries_month: int = 0,
    output_tokens_per_request: float | None = None,
    latency_target_s: float | None = None,
    to_currency: str | None = None,
    fx_rate: float | None = None,
    gst_rate: float = 0.0,
    existing_customer: bool = False,
    hosting_replicas: int = 0,
    hosting_vcpu: float = 0.5,
    hosting_memory_gib: float = 1.0,
    hosting_active_hours: float = HOURS_PER_MONTH,
    private_endpoints: int = 0,
    private_link_gb_month: float = 0.0,
    private_dns_zones: int = 0,
    parsed_pages_month: int = 0,
    parse_model: str = "layout",
    blob_gb: float = 0.0,
) -> dict:
    """Full monthly cost of a RAG application: model tokens (at the deployment type's price in region),
    image input tokens, text and image embeddings, search, semantic-cache hosting and logs, with cost per
    conversation, whether the semantic cache pays for itself, a generation-time check against a latency
    target, and the total in another currency with GST."""
    if search_sku not in SEARCH_SKUS or log_plan not in LOG_PLANS:
        return _error(f"search_sku must be one of {sorted(SEARCH_SKUS)}, log_plan one of {sorted(LOG_PLANS)}")
    if not 0 <= cached_share <= 0.95 or not 0 <= semantic_cache_hit_rate < 1 or not 0 <= long_context_share <= 1:
        return _error("cached_share must be 0-0.95, semantic_cache_hit_rate 0 to below 1, long_context_share 0-1")
    nums = [input_tokens_month, output_tokens_month, embedding_tokens_month, search_storage_gb, log_gb_month]
    if any(n < 0 for n in nums) or redis_nodes < 0 or search_replicas < 1 or search_partitions < 1:
        return _error("volumes must be non-negative; search replicas and partitions at least 1")
    if err := _bad_overrides(overrides):
        return _error(err)
    extra = [
        (deployment in PAYGO_TYPE, f"deployment must be one of {sorted(PAYGO_TYPE)}"),
        (min(images_month, image_embeddings_month, vision_text_queries_month) >= 0, "image counts must be 0 or more"),
        (16 <= image_width <= 65535 and 16 <= image_height <= 65535, "image width and height must be 16-65535 px"),
        (latency_target_s is None or (latency_target_s > 0 and output_tokens_per_request),
         "latency_target_s needs output_tokens_per_request, and must be above 0"),
        (fx_rate is None or fx_rate > 0, "fx_rate must be above 0"),
        (0 <= gst_rate < 1, "gst_rate must be 0 to below 1 (0.10 for Australian GST)"),
        (min(hosting_replicas, private_endpoints, private_dns_zones, parsed_pages_month) >= 0
         and min(private_link_gb_month, blob_gb) >= 0, "infrastructure counts must be 0 or more"),
        (hosting_vcpu > 0 and hosting_memory_gib > 0 and 0 <= hosting_active_hours <= HOURS_PER_MONTH,
         f"hosting vCPU and memory above 0; hosting_active_hours 0-{HOURS_PER_MONTH}"),
        (parse_model in {"layout", "read"}, "parse_model must be layout or read"),
    ]  # fmt: skip
    for ok, msg in extra:
        if not ok:
            return _error(msg)
    con = _con(db)
    catalog = _catalog(con)
    if model not in catalog:
        return _error(f"model {model} is not in the model catalog")
    region = region.lower() if region else None
    today_d = date.fromisoformat(today) if today else date.today()
    prices = _Prices(con, today_d, overrides, region)
    rates, rate_basis = (
        _paygo_rates(con, catalog, model, deployment, region)
        if region or deployment != "global"
        else (catalog[model], "Global Standard catalog price")
    )
    if rates is None:
        return _error(rate_basis)
    m, hit, ls = rates, semantic_cache_hit_rate, long_context_share
    missing_inputs = []
    long_ok = not ls or all(m[k] is not None for k in ("pli", "plc", "plo"))
    if not long_ok:
        missing_inputs.append(f"long-context prices for {model}")
    long_m = {"pi": m["pli"], "pc": m["plc"], "po": m["plo"]} if ls and long_ok else None

    def tokens(tin, tout):
        short = _token_month(m, tin * (1 - ls), tout * (1 - ls), cached_share)
        return short + (_token_month(long_m, tin * ls, tout * ls, cached_share) if long_m else 0.0)

    without_cache = tokens(input_tokens_month, output_tokens_month)
    model_cost = tokens(input_tokens_month * (1 - hit), output_tokens_month * (1 - hit))
    detail = f"{model}, {rate_basis}" + (f", {ls:.0%} of tokens in long-context requests" if ls else "")
    lines = [{"component": "model tokens", "monthly_cost": round(model_cost, 2) if long_ok else None, "detail": detail}]
    if images_month:
        per_image, how = image_tokens(model, image_width, image_height)
        if per_image is None:
            missing_inputs.append(how)
        lines.append(
            {
                "component": "image input tokens",
                "monthly_cost": round(images_month * per_image * m["pi"] / 1e6, 2) if per_image else None,
                "detail": f"{images_month:,} images of {image_width}x{image_height}"
                + (f" = {per_image:,} tokens each ({how}); not cached" if per_image else f": {how}"),
            }
        )
    if image_embeddings_month or vision_text_queries_month:
        vi = prices.get("vision/multimodal/vectorize_image") if image_embeddings_month else 0.0
        vt = prices.get("vision/multimodal/vectorize_text") if vision_text_queries_month else 0.0
        known_v = vi is not None and vt is not None
        lines.append(
            {
                "component": "image embeddings (Azure Vision)",
                "monthly_cost": round((image_embeddings_month * vi + vision_text_queries_month * vt) / 1000, 2)
                if known_v
                else None,
                "detail": f"{image_embeddings_month:,} images + {vision_text_queries_month:,} text queries vectorized",
            }
        )

    if embedding_tokens_month:
        p = prices.get("embeddings/text-embedding-3-small/tokens")
        lines.append(
            {
                "component": "embeddings",
                "monthly_cost": round(embedding_tokens_month / 1e6 * p, 2) if p is not None else None,
                "detail": f"{embedding_tokens_month:,.0f} tokens",
            }
        )
    if search_sku == "serverless":
        cu, gb = prices.get("ai_search/serverless/compute"), prices.get("ai_search/serverless/storage")
        if search_cu_hours_month is None:
            missing_inputs.append("search_cu_hours_month (measure with the x-ms-azs-compute-units-consumed header)")
        known = cu is not None and gb is not None and search_cu_hours_month is not None
        lines.append(
            {
                "component": "AI Search (serverless)",
                "monthly_cost": round(search_cu_hours_month * cu + search_storage_gb * gb, 2) if known else None,
                "detail": f"{search_cu_hours_month} CU-hours, {search_storage_gb} GB",
            }
        )
    elif search_sku in {"basic", "s1"}:
        su = prices.get(f"ai_search/{search_sku}/search_unit")
        units = search_replicas * search_partitions
        sla = "read-write SLA" if search_replicas >= 3 else ("read SLA only" if search_replicas == 2 else "no SLA")
        lines.append(
            {
                "component": f"AI Search ({search_sku})",
                "monthly_cost": round(su * units, 2) if su is not None else None,
                "detail": f"{search_replicas} replica(s) x {search_partitions} partition(s) = {units} search unit(s), "
                f"billed whether used or not; {sla} (Dedicated needs 2 replicas for a read SLA, 3 for read-write)",
            }
        )
    redis_cost = None
    if redis_nodes:
        node = prices.get("redis/managed/node")
        redis_cost = redis_nodes * HOURS_PER_MONTH * node if node is not None else None
        lines.append(
            {
                "component": "semantic cache (Redis)",
                "monthly_cost": round(redis_cost, 2) if redis_cost is not None else None,
                "detail": f"{redis_nodes} node(s)",
            }
        )
    if log_gb_month:
        p = prices.get(f"log_analytics/{log_plan}/ingestion")
        free = 0.0
        if p is not None and prices._pick(f"log_analytics/{log_plan}/free"):
            free = prices.get(f"log_analytics/{log_plan}/free") or 0.0
        billable = max(0.0, log_gb_month - free)
        lines.append(
            {
                "component": f"Log Analytics ({log_plan})",
                "monthly_cost": round(billable * p, 2) if p is not None else None,
                "detail": f"{log_gb_month} GB" + (f", first {free:g} GB free" if free else ""),
            }
        )

    def infra(component: str, keys: list[str], cost_fn, detail: str) -> None:
        vals = [prices.get(k) for k in keys]
        cost = None if None in vals else round(cost_fn(*vals), 2)
        lines.append({"component": component, "monthly_cost": cost, "detail": detail})

    if hosting_replicas:
        idle_h = HOURS_PER_MONTH - hosting_active_hours

        def hosting(va, vi, mem):
            vcpu_s = hosting_vcpu * (hosting_active_hours * va + idle_h * vi)
            return hosting_replicas * 3600 * (vcpu_s + hosting_memory_gib * HOURS_PER_MONTH * mem)

        infra(
            "app hosting (Container Apps)",
            [f"container_apps/consumption/{k}" for k in ("vcpu_active", "vcpu_idle", "memory")],
            hosting,
            f"{hosting_replicas} replica(s) x {hosting_vcpu:g} vCPU / {hosting_memory_gib:g} GiB, "
            f"{hosting_active_hours:g} active and {idle_h:g} idle hours; requests and free grants not included",
        )
    if private_endpoints or private_link_gb_month:
        infra(
            "private endpoints",
            ["private_link/standard/endpoint", "private_link/standard/data_processed"],
            lambda hr, gb: private_endpoints * HOURS_PER_MONTH * hr + private_link_gb_month * gb,
            f"{private_endpoints} endpoint(s) x {HOURS_PER_MONTH} h + {private_link_gb_month:g} GB processed",
        )
    if private_dns_zones:
        infra(
            "private DNS zones", ["dns/private/zone"], lambda z: private_dns_zones * z, f"{private_dns_zones} zone(s)"
        )
    if parsed_pages_month:
        infra(
            "document parsing (Document Intelligence)",
            [f"document_intelligence/s0/{parse_model}"],
            lambda p: parsed_pages_month / 1000 * p,
            f"{parsed_pages_month:,} pages a month, {parse_model} model",
        )
    if blob_gb:
        infra("blob storage", ["blob/hot_lrs/stored"], lambda g: blob_gb * g, f"{blob_gb:g} GB hot LRS")

    known = [x for x in lines if x["monthly_cost"] is not None]
    total = sum(x["monthly_cost"] for x in known)
    complete = len(known) == len(lines) and not missing_inputs
    saving = without_cache - model_cost
    cache = None
    if hit:
        cache = {
            "model_saving_monthly": round(saving, 2),
            "hosting_monthly": round(redis_cost, 2) if redis_cost is not None else None,
            "pays_for_itself": (saving >= redis_cost) if redis_cost is not None else None,
            "note": "hosting not included: set redis_nodes" if not redis_nodes else None,
        }
    latency = None
    if output_tokens_per_request:
        spec = _ptu_spec(con, model)
        tps = re.search(r"(\d+)\s*TPS", spec["latency_target"] or "") if spec else None
        if tps:
            gen_s = output_tokens_per_request / int(tps.group(1))
            latency = {
                "output_tokens_per_request": output_tokens_per_request,
                "generation_speed_tps": int(tps.group(1)),
                "generation_seconds": round(gen_s, 2),
                "latency_target_s": latency_target_s,
                "fits_target": (gen_s <= latency_target_s) if latency_target_s else None,
                "basis": f"Microsoft's provisioned latency target for {model} ({spec['latency_target']}); "
                "standard deployments have no speed guarantee; time to first token and retrieval not included",
            }
        else:
            latency = {"note": f"no generation-speed figure recorded for {model} (dim_ptu_specs)"}
    data = {
        "currency": _currency(con),
        "lines": lines,
        "total_monthly": round(total, 2),
        "total_complete": complete,
        "largest_component": max(known, key=lambda x: x["monthly_cost"])["component"] if known else None,
        "cost_per_conversation": round(total / conversations_month, 4) if conversations_month else None,
        "semantic_cache": cache,
        "latency_check": latency,
        "missing_inputs": missing_inputs,
        "assumptions": f"{HOURS_PER_MONTH} hours a month; semantic cache hits skip the model call entirely; "
        "prompt-cache writes not modelled (GPT-5.6 and later charge for them, by 30-minute or 12-hour TTL); "
        "Serverless search has a read-write SLA built in and can't be migrated to or from Dedicated; "
        "total covers only the lines with a known cost",
    }
    out = prices.finish(_envelope(con, None, None, data))
    if warn := _retire_warning(model, catalog[model], today_d):
        out["note"] = "; ".join(x for x in [out.get("note"), warn] if x)
    if blocked := _deployability(con, model, existing_customer, deployment):
        out["status"] = "not_deployable"
        out["note"] = "; ".join(x for x in [blocked, out.get("note")] if x)
    out["data"]["lifecycle"] = _lifecycle(con, model)
    return _convert(out, "total_monthly", prices, to_currency, fx_rate, gst_rate)


VOICE_PIPELINES = {"voice_live_standard", "voice_live_lite", "speech_plus_model"}
VOICE_NUMBERS = {"us": {"local", "toll_free"}, "au": {"local", "mobile", "toll_free"}}
VOICE_REGIONS = {"us": ("eastus2", "eastus"), "au": ("australiaeast",)}  # Azure regions priced per country
STT_COMMITMENTS = {"none": None, "2k": 2_000, "10k": 10_000, "50k": 50_000}
# Audio tokens a second in and out (Microsoft Learn, Voice Live token estimation).
AUDIO_IN_PER_S = 10
AUDIO_OUT_PER_S = 20
VOICE_LIVE_DEFAULT_TPM = 100_000  # Voice Live default tokens per minute per resource (Microsoft Learn FAQ)


def voice_call_cost(
    calls_month: float,
    avg_call_minutes: float,
    pipeline: str = "voice_live_standard",
    country: str = "us",
    number_type: str = "local",
    phone_numbers: int = 1,
    model: str | None = None,
    agent_talk_share: float = 0.45,
    chars_per_second: float = 15,
    turns_per_call: int = 10,
    input_tokens_per_turn: int = 3_000,
    output_tokens_per_turn: int = 90,
    cached_share: float = 0.5,
    stt_commitment: str = "none",
    fixed_monthly: float = 0.0,
    customers: int | None = None,
    price_per_customer: float | None = None,
    target_margin: float = 0.70,
    today: str | None = None,
    overrides: dict | None = None,
    db: Path | None = None,
    to_currency: str | None = None,
    fx_rate: float | None = None,
    gst_rate: float = 0.0,
) -> dict:
    """Cost per call and per month of an inbound AI phone agent: carrier minutes and number rental (Twilio,
    US or Australia), audio streaming, speech-to-text and text-to-speech, model tokens for turn-taking and tool
    calls, plus fixed costs. pipeline: voice_live_standard / voice_live_lite (Azure Voice Live, priced by tier)
    or speech_plus_model (Azure Speech + a catalog model, with optional speech-to-text commitment). With
    customers and price_per_customer: gross margin against target_margin, the price that meets it, and how
    many calls a customer can include at the current price."""
    country, number_type = (country or "").lower(), (number_type or "").lower()
    checks = [
        (calls_month > 0 and 0 < avg_call_minutes <= 60, "calls_month must be above 0 and avg_call_minutes 0-60"),
        (pipeline in VOICE_PIPELINES, f"pipeline must be one of {sorted(VOICE_PIPELINES)}"),
        (country in VOICE_NUMBERS, f"country must be one of {sorted(VOICE_NUMBERS)}"),
        (number_type in VOICE_NUMBERS.get(country, set()), f"number_type for {country} must be one of "
         f"{sorted(VOICE_NUMBERS.get(country, set()))}"),
        (phone_numbers >= 0, "phone_numbers must be 0 or more"),
        (0 < agent_talk_share <= 1 and 0 < chars_per_second <= 40, "agent_talk_share 0-1, chars_per_second 0-40"),
        (1 <= turns_per_call <= 200 and input_tokens_per_turn >= 0 and output_tokens_per_turn >= 0,
         "turns_per_call 1-200; tokens per turn 0 or more"),
        (0 <= cached_share <= 0.95, "cached_share must be 0-0.95"),
        (stt_commitment in STT_COMMITMENTS, f"stt_commitment must be one of {sorted(STT_COMMITMENTS)}"),
        (stt_commitment == "none" or pipeline == "speech_plus_model",
         "stt_commitment applies only to pipeline speech_plus_model (Voice Live bills speech by token)"),
        ((model is not None) == (pipeline == "speech_plus_model"), "give model only with pipeline speech_plus_model"),
        (fixed_monthly >= 0 and 0 < target_margin < 1, "fixed_monthly 0 or more; target_margin above 0, below 1"),
        ((customers is None) == (price_per_customer is None), "give customers and price_per_customer together"),
        (customers is None or (customers > 0 and price_per_customer > 0), "customers and price must be above 0"),
        (fx_rate is None or fx_rate > 0, "fx_rate must be above 0"),
        (0 <= gst_rate < 1, "gst_rate must be 0 to below 1 (0.10 for Australian GST)"),
    ]  # fmt: skip
    for ok, msg in checks:
        if not ok:
            return _error(msg)
    if err := _bad_overrides(overrides):
        return _error(err)
    con = _con(db)
    regions = VOICE_REGIONS[country]
    prices = _Prices(con, date.fromisoformat(today) if today else date.today(), overrides, regions)
    minutes = calls_month * avg_call_minutes
    seconds = avg_call_minutes * 60
    talk_s = seconds * agent_talk_share
    tin, tout = turns_per_call * input_tokens_per_turn, turns_per_call * output_tokens_per_turn
    sku = f"twilio_{country}_{number_type}"
    lines: list[dict] = []

    def line(component: str, per_call: float | None, detail: str, monthly: float | None = None) -> None:
        if monthly is None and per_call is not None:
            monthly = per_call * calls_month
        lines.append({"component": component, "per_call": None if per_call is None else round(per_call, 4),
                      "monthly_cost": None if monthly is None else round(monthly, 2), "detail": detail})  # fmt: skip

    def times(*vals):
        return None if any(v is None for v in vals) else math.prod(vals)

    inbound, stream = prices.get(f"phone/{sku}/inbound"), prices.get("phone/twilio/media_streams")
    line("phone minutes (inbound)", times(inbound, avg_call_minutes), f"{sku}, {avg_call_minutes:g} min a call")
    line("audio streaming (Media Streams)", times(stream, avg_call_minutes), "caller audio to the voice service")
    rental = times(prices.get(f"phone/{sku}/number"), phone_numbers)
    line("phone number rental", None if rental is None else rental / calls_month, f"{phone_numbers} number(s)", rental)
    model_note, stt_detail = None, None
    if pipeline.startswith("voice_live"):
        tier = pipeline.removeprefix("voice_live_")
        g = {k: prices.get(f"voice_live/{tier}/{k}") for k in
             ("speech_audio_input", "speech_audio_output", "text_input", "text_cached", "text_output")}  # fmt: skip
        a_in, a_out = seconds * AUDIO_IN_PER_S, talk_s * AUDIO_OUT_PER_S
        line(
            "speech-to-text (audio in)",
            times(g["speech_audio_input"], a_in / 1e6),
            f"{a_in:,.0f} audio tokens a call (~{AUDIO_IN_PER_S}/s for the whole call)",
        )
        line(
            "text-to-speech (audio out)",
            times(g["speech_audio_output"], a_out / 1e6),
            f"{a_out:,.0f} audio tokens a call (~{AUDIO_OUT_PER_S}/s while the agent talks)",
        )
        txt = None
        if None not in (g["text_input"], g["text_cached"], g["text_output"]):
            txt = (tin * (1 - cached_share) * g["text_input"] + tin * cached_share * g["text_cached"]
                   + tout * g["text_output"]) / 1e6  # fmt: skip
        line(
            "model tokens (text)",
            txt,
            f"Voice Live {tier} tier: {tin:,} input ({cached_share:.0%} cached) + {tout:,} output tokens a call",
        )
        tokens_per_min = (a_in + a_out + tin + tout) / avg_call_minutes
    else:
        catalog = _catalog(con)
        if model not in catalog:
            return _error(f"model {model} is not in the model catalog")
        m = catalog[model]
        model_note = _retire_warning(model, m, prices.today)
        hours = minutes / 60
        payg_rate = prices.get("speech/s1/speech_to_text")
        payg = times(payg_rate, hours)
        stt_monthly, stt_detail = payg, f"{hours:,.0f} audio-hours a month, pay-as-you-go"
        if (included := STT_COMMITMENTS[stt_commitment]) is not None:
            fee = prices.get(f"speech/commit_{stt_commitment}/monthly")
            over = prices.get(f"speech/commit_{stt_commitment}/overage")
            stt_monthly = None if None in (fee, over) else fee + max(0.0, hours - included) * over
            stt_detail = f"{hours:,.0f} audio-hours a month on the {included:,}-hour commitment"
            if stt_monthly is not None and payg is not None and stt_monthly > payg:
                stt_detail += f" (costs {stt_monthly - payg:,.2f} more than pay-as-you-go at this volume)"
        line("speech-to-text", None if stt_monthly is None else stt_monthly / calls_month, stt_detail, stt_monthly)
        chars = talk_s * chars_per_second
        line(
            "text-to-speech",
            times(prices.get("speech/s1/neural_tts"), chars / 1e6),
            f"{chars:,.0f} characters a call (neural voice)",
        )
        line(
            "model tokens (text)",
            _token_month(m, tin, tout, cached_share),
            f"{model}: {tin:,} input ({cached_share:.0%} cached) + {tout:,} output tokens a call",
        )
        tokens_per_min = None
    if fixed_monthly:
        line("fixed costs (compute, queues, other)", fixed_monthly / calls_month, "supplied", fixed_monthly)
    known = [x for x in lines if x["monthly_cost"] is not None]
    total = sum(x["monthly_cost"] for x in known)
    audio_phone = sum(x["monthly_cost"] for x in known if not x["component"].startswith(("model", "fixed")))
    data = {
        "currency": _currency(con),
        "pipeline": pipeline,
        "calls_month": calls_month,
        "minutes_month": round(minutes),
        "lines": lines,
        "total_monthly": round(total, 2),
        "total_complete": len(known) == len(lines),
        "cost_per_call": round(total / calls_month, 4),
        "cost_per_minute": round(total / minutes, 4),
        "largest_component": max(known, key=lambda x: x["monthly_cost"])["component"] if known else None,
        "audio_and_phone_share": round(audio_phone / total, 3) if total else None,
    }
    if tokens_per_min is not None:
        data["voice_live_quota"] = {
            "tokens_per_minute_per_call": round(tokens_per_min),
            "default_limit_per_resource": VOICE_LIVE_DEFAULT_TPM,
            "concurrent_calls_per_resource_at_default": math.floor(VOICE_LIVE_DEFAULT_TPM / tokens_per_min),
            "note": "use traffic_profile for peak concurrent calls; above this, ask for more quota or add resources",
        }
    if customers:
        revenue = customers * price_per_customer
        fixed_part = sum(x["monthly_cost"] for x in known if x["component"].startswith(("phone number", "fixed")))
        per_call_var = (total - fixed_part) / calls_month
        budget = revenue * (1 - target_margin)
        margin = (revenue - total) / revenue
        data["unit_economics"] = {
            "revenue_monthly": round(revenue, 2),
            "gross_margin": round(margin, 4),
            "target_margin": target_margin,
            "meets_target": margin >= target_margin,
            "max_monthly_cost_for_target": round(budget, 2),
            "price_per_customer_for_target": round(total / customers / (1 - target_margin), 2),
            "calls_per_customer_now": round(calls_month / customers, 1),
            "included_calls_per_customer_at_price": (
                max(0, math.floor((budget - fixed_part) / customers / per_call_var)) if per_call_var else None
            ),
            "overage_price_per_call_for_target": round(per_call_var / (1 - target_margin), 4),
            "basis": "gross margin = (revenue - these costs) / revenue; payment fees, support and taxes not included",
        }
    notes = []
    if country == "au" and pipeline.startswith("voice_live"):
        notes.append(
            "Voice Live in Australia East processes every model globally (no Regional option), so transcripts "
            "and prompts can leave Australia; speech-to-text (azure-speech) and standard neural voices stay in "
            "the region, HD voices are global"
        )
    if model_note:
        notes.append(model_note)
    data["assumptions"] = (
        f"agent talks {agent_talk_share:.0%} of each call at {chars_per_second:g} characters a second; "
        f"{turns_per_call} turns of {input_tokens_per_turn:,} input and {output_tokens_per_turn:,} output tokens; "
        "speech-to-text is billed for the whole call; Azure Communication Services can't take new phone-number "
        "customers (since 2026-10-23), so phone prices are a carrier's (Twilio); free grants not included"
    )
    out = prices.finish(_envelope(con, None, None, data, note="; ".join(notes) or None))
    return _convert(out, "total_monthly", prices, to_currency, fx_rate, gst_rate)


def agent_loop_cost(
    requests_month: float,
    turns: int,
    model: str,
    base_tokens: int,
    tokens_added_per_turn: int,
    output_tokens_per_turn: int,
    reasoning_tokens_per_turn: int = 0,
    turn_models: list[str] | None = None,
    turn_reasoning_tokens: list[int] | None = None,
    cached_share: float = 0.0,
    long_context_threshold: int | None = None,
    db: Path | None = None,
    today: str | None = None,
    to_currency: str | None = None,
    fx_rate: float | None = None,
    gst_rate: float = 0.0,
) -> dict:
    """Cost of a multi-turn agent loop. Each turn re-sends the base prompt plus everything added so far:
    input on turn k = base_tokens + tokens_added_per_turn x k. Reasoning tokens are billed as output.
    turn_models / turn_reasoning_tokens give a per-turn model and reasoning budget for routed designs.
    Each turn is priced short- or long-context by its own input tokens."""
    if not 1 <= turns <= 50:
        return _error("turns must be 1-50")
    if min(requests_month, base_tokens, tokens_added_per_turn, output_tokens_per_turn, reasoning_tokens_per_turn) < 0:
        return _error("volumes and token counts must be non-negative")
    if not 0 <= cached_share <= 0.95:
        return _error("cached_share must be 0-0.95")
    if (fx_rate is not None and fx_rate <= 0) or not 0 <= gst_rate < 1:
        return _error("fx_rate must be above 0; gst_rate 0 to below 1")
    models = turn_models or [model] * turns
    reasoning = turn_reasoning_tokens or [reasoning_tokens_per_turn] * turns
    if len(models) != turns or len(reasoning) != turns or min(reasoning) < 0:
        return _error("turn_models and turn_reasoning_tokens need one entry per turn")
    con = _con(db)
    catalog = _catalog(con)
    unknown = sorted(set(models) - set(catalog))
    if unknown:
        return _error(f"models not in the model catalog: {unknown}")
    rows, missing, unknown_threshold, cost = [], set(), set(), 0.0
    tin_total = tout_total = 0
    for k in range(1, turns + 1):
        mdl, m = models[k - 1], catalog[models[k - 1]]
        tin = base_tokens + tokens_added_per_turn * k
        tout = output_tokens_per_turn + reasoning[k - 1]
        threshold = long_context_threshold or m["long_threshold"]
        if threshold is None:
            unknown_threshold.add(mdl)
            band = "short (threshold not known)"
        else:
            band = "long" if tin > threshold else "short"
        price = m if not band.startswith("long") else {"pi": m["pli"], "pc": m["plc"], "po": m["plo"]}
        if band == "long" and None in (price["pi"], price["pc"], price["po"]):
            missing.add(mdl)
            turn_cost = None
        else:
            turn_cost = _token_month(price, tin, tout, cached_share)
            cost += turn_cost
        tin_total, tout_total = tin_total + tin, tout_total + tout
        rows.append(
            {
                "turn": k,
                "model": mdl,
                "input_tokens": tin,
                "output_tokens": tout,
                "band": band,
                "cost": round(turn_cost, 6) if turn_cost is not None else None,
            }
        )
    by_model = {}
    for r in rows:
        by_model[r["model"]] = by_model.get(r["model"], 0.0) + (r["cost"] or 0.0)
    data = {
        "currency": _currency(con),
        "input_tokens_per_request": tin_total,
        "output_tokens_per_request": tout_total,
        "cost_per_request": round(cost, 4),
        "monthly_cost": round(cost * requests_month, 2),
        "requests_month": requests_month,
        "cost_by_model_per_request": {k: round(v, 4) for k, v in by_model.items()},
        "long_context_turns": [r["turn"] for r in rows if r["band"] == "long"],
        "turns": rows,
        "complete": not missing,
        "assumptions": "input on turn k = base + added x k (history re-sent every turn); reasoning billed as "
        "output; cache writes not modelled; catalog list prices",
    }
    out = _envelope(con, None, None, data)
    notes = []
    if missing:
        notes.append(f"long-context prices missing for {sorted(missing)}: those turns are left out of the cost")
    if unknown_threshold:
        notes.append(
            f"long-context threshold not known for {sorted(unknown_threshold)}: turns priced as short-context; "
            "pass long_context_threshold from the Azure pricing page"
        )
    if notes:
        out["status"], out["note"] = "partial", "; ".join(notes)
    today_d = date.fromisoformat(today) if today else date.today()
    warns = [w for name in dict.fromkeys(models) if (w := _retire_warning(name, catalog[name], today_d))]
    if warns:
        out["note"] = "; ".join(x for x in [out.get("note"), *warns] if x)
    prices = _Prices(con, today_d, None) if to_currency else None
    out = _convert(out, "monthly_cost", prices, to_currency, fx_rate, gst_rate)
    if prices is not None and prices.used:
        out["data"]["prices_used"] = prices.used
    return out


def focus_ai_breakdown(start: str, end: str, application: str | None = None, db: Path | None = None) -> dict:
    """AI cost and tokens by model from FOCUS 1.5 billing columns: input and output tokens, prompt-cache reads
    and writes, cache hit rate, and cost by principal (opaque ID). partial when the data has no FOCUS 1.5
    AI columns (Azure exports FOCUS 1.2-preview as of January 2027)."""
    con = _con(db)
    try:
        con.execute("SELECT 1 FROM fact_focus_ai LIMIT 0")
    except duckdb.Error:
        con.close()
        return _error("no fact_focus_ai table: rebuild the store (python -m finops.pipeline)")
    where, args = "charge_date BETWEEN ? AND ?", [start, end]
    if application:
        where, args = where + " AND application = ?", [*args, application]
    tok = "CASE WHEN lower(consumed_unit) LIKE '%token%' THEN consumed_quantity ELSE 0 END"
    # `where` is built only from the fixed fragments above; values are bound parameters.
    rows = con.execute(
        f"""SELECT model_id, any_value(model_family), any_value(model_developer), any_value(model_version),
                   SUM(effective_cost), any_value(currency),
                   SUM(CASE WHEN token_direction = 'Input' THEN {tok} ELSE 0 END),
                   SUM(CASE WHEN token_direction = 'Output' THEN {tok} ELSE 0 END),
                   SUM(CASE WHEN token_cache_action = 'Read' THEN {tok} ELSE 0 END),
                   SUM(CASE WHEN token_cache_action = 'Write' THEN {tok} ELSE 0 END)
            FROM fact_focus_ai WHERE {where} GROUP BY 1 ORDER BY 5 DESC""",  # noqa: S608  # nosec B608
        args,
    ).fetchall()
    principals = con.execute(
        f"""SELECT principal_id, SUM(effective_cost) FROM fact_focus_ai
            WHERE {where} AND principal_id IS NOT NULL AND principal_id <> ''
            GROUP BY 1 ORDER BY 2 DESC LIMIT 10""",  # noqa: S608  # nosec B608
        args,
    ).fetchall()
    models = []
    for m, fam, dev, ver, cost, cur, tin, tout, tread, twrite in rows:
        models.append(
            {
                "model_id": m,
                "model_family": fam,
                "model_developer": dev,
                "model_version": ver,
                "effective_cost": round(cost or 0, 2),
                "currency": cur,
                "input_tokens": int(tin),
                "output_tokens": int(tout),
                "cache_read_tokens": int(tread),
                "cache_write_tokens": int(twrite),
                # FOCUS counts a cached token once, on its Read or Write row, so reads / all input is the hit rate.
                "cache_hit_rate": round(tread / tin, 4) if tin else None,
            }
        )
    data = {
        "models": models,
        "top_principals": [{"principal_id": p, "effective_cost": round(c, 2)} for p, c in principals],
        "source": "FOCUS 1.5 SkuPriceDetails, ConsumedQuantity and PrincipalId",
    }
    if not models:
        return _envelope(
            con, start, end, data, status="partial",
            note="no FOCUS 1.5 AI columns in the billing data for this period: Azure Cost Management exports "
            "FOCUS 1.2-preview, which has no SkuPriceDetails; use get_spend and get_usage instead",
        )  # fmt: skip
    return _envelope(con, start, end, data)


TOOLS = [
    get_spend,
    get_usage,
    daily_spend,
    unit_cost,
    detect_anomalies,
    capacity_check,
    scan_optimizations,
    forecast,
    recommend_model,
    what_if,
    budget_status,
    budget_plan,
    ptu_vs_paygo,
    rag_cost,
    agent_loop_cost,
    traffic_profile,
    voice_call_cost,
    framework_guidance,
    focus_ai_breakdown,
]
