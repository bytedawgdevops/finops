"""Step 19: load and check goals.toml, the policy the agent works to.

Looks for $FINOPS_GOALS, then $FINOPS_DATA/goals.toml, then goals.toml in the repo. With no file at all,
every application gets the built-in defaults (notify and open_ticket only), so the agent still runs.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

from finops.actions import ACTIONS

BUILT_IN = {
    "owner": "finops-team",
    "allowed_actions": ["notify", "open_ticket"],
    "follow_up_days": 7,
    "max_actions_per_day": 5,
}
APP_FIELDS = {"owner", "monthly_budget", "min_eval_pass_rate", "allowed_actions", "follow_up_days", "notes"}


def path() -> Path | None:
    for p in (
        os.getenv("FINOPS_GOALS"),
        Path(os.getenv("FINOPS_DATA", "")) / "goals.toml" if os.getenv("FINOPS_DATA") else None,
        Path(__file__).resolve().parent.parent / "goals.toml",
    ):
        if p and Path(p).is_file():
            return Path(p)
    return None


def problems(doc: dict) -> list[str]:
    """Everything wrong with a goals document, so a bad edit fails loudly instead of widening permissions."""
    out = []
    unknown_top = set(doc) - {"defaults", "apps"}
    if unknown_top:
        out.append(f"unknown sections: {sorted(unknown_top)}")
    sections = [("defaults", doc.get("defaults", {}))] + [(f"apps.{k}", v) for k, v in doc.get("apps", {}).items()]
    for name, sec in sections:
        if not isinstance(sec, dict):
            out.append(f"{name} must be a table")
            continue
        allowed_fields = APP_FIELDS | ({"max_actions_per_day"} if name == "defaults" else set())
        for k in set(sec) - allowed_fields:
            out.append(f"{name}: unknown field {k!r}")
        for a in sec.get("allowed_actions", []):
            if a not in ACTIONS:
                out.append(f"{name}: unknown action {a!r}")
            elif ACTIONS[a]["tier"] == "human":
                out.append(f"{name}: {a!r} is done by people and can't be allowed")
        rate = sec.get("min_eval_pass_rate")
        if rate is not None and not (isinstance(rate, int | float) and 0 < rate <= 1):
            out.append(f"{name}: min_eval_pass_rate must be between 0 and 1")
        for k in ("follow_up_days", "max_actions_per_day"):
            v = sec.get(k)
            if v is not None and not (isinstance(v, int) and 1 <= v <= 90):
                out.append(f"{name}: {k} must be a whole number from 1 to 90")
        budget = sec.get("monthly_budget")
        if budget is not None and not (isinstance(budget, int | float) and budget > 0):
            out.append(f"{name}: monthly_budget must be above zero")
    return out


def load() -> dict:
    """{'source', 'defaults', 'apps', 'problems'}. A file with problems loads as built-in defaults only."""
    p = path()
    if p is None:
        return {"source": None, "defaults": dict(BUILT_IN), "apps": {}, "problems": []}
    try:
        doc = tomllib.loads(p.read_text())
    except (tomllib.TOMLDecodeError, OSError) as e:
        return {"source": str(p), "defaults": dict(BUILT_IN), "apps": {}, "problems": [f"can't read goals: {e}"]}
    bad = problems(doc)
    if bad:
        return {"source": str(p), "defaults": dict(BUILT_IN), "apps": {}, "problems": bad}
    return {
        "source": str(p),
        "defaults": {**BUILT_IN, **doc.get("defaults", {})},
        "apps": doc.get("apps", {}),
        "problems": [],
    }


def for_app(application: str, g: dict | None = None) -> dict:
    """The effective goals for one application: its own section over the defaults."""
    g = g or load()
    own = g["apps"].get(application, {})
    return {**g["defaults"], **own, "application": application, "listed": bool(own)}


def allows(application: str, action: str, g: dict | None = None) -> bool:
    return action in for_app(application, g)["allowed_actions"]


def get_goals(application: str | None = None) -> dict:
    """Tool view: the goals for one application, or all of them."""
    g = load()
    data = {"source": g["source"], "problems": g["problems"]}
    if application:
        data["goals"] = for_app(application, g)
    else:
        data["defaults"] = g["defaults"]
        data["apps"] = {k: for_app(k, g) for k in g["apps"]}
    status = "partial" if g["problems"] else "ok"
    note = "goals file has problems; using built-in defaults" if g["problems"] else None
    return {"status": status, "data": data, **({"note": note} if note else {})}
