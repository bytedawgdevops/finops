"""Step 19: the catalogue of changes the agent may propose, and who has to say yes.

Advisory only: the agent reports and recommends. Nothing is approved automatically.

Tiers:
  approval   - a named approver (goals.toml [policy] approvers) must approve the exact proposal, bound to
               its payload hash, before the executor runs it: messages to the owner, and switch_model, which
               creates a deployment of the approved model next to the current one (the owner repoints the app).
  recommend  - a recommendation for an Azure change (budgets, deployment types). An approver can approve it,
               but the executor never applies it: a person makes the change by hand and records it with
               mark_applied.
  human      - never proposed by the agent; people do these themselves (purchases and commitments).

There is no automatic tier. `params` lists the fields a proposal must carry.
"""

from __future__ import annotations

ACTIONS: dict[str, dict] = {
    "notify": {
        "tier": "approval",
        "params": {"message"},
        "about": "Send a message to the application's owner.",
    },
    "open_ticket": {
        "tier": "approval",
        "params": {"title", "body"},
        "about": "Open a work item for the owning team.",
    },
    "set_budget_alert": {
        "tier": "recommend",
        "params": {"scope_type", "scope", "amount", "thresholds"},
        "about": "Create or change an Azure budget and its alert thresholds (percent of amount).",
    },
    "switch_model": {
        "tier": "approval",
        "params": {"from_model", "to_model"},
        "about": "Move the application to another approved model. Needs a passing eval result first. After "
        "approval the executor creates a deployment of the new model next to the current one; the app owner "
        "repoints the app, and the current deployment stays for rollback.",
    },
    "change_deployment_tier": {
        "tier": "recommend",
        "params": {"resource_id", "from_tier", "to_tier"},
        "about": "Change a deployment's type or size (for example provisioned to pay-as-you-go).",
    },
    "purchase_reservation": {
        "tier": "human",
        "params": set(),
        "about": "Buy a reservation, PTU commitment or prepaid plan. People make purchases, not the agent.",
    },
}


TIERS = ("approval", "recommend", "human")  # no automatic tier, by design
APPLIED_BY_PEOPLE = frozenset(a for a, spec in ACTIONS.items() if spec["tier"] in ("recommend", "human"))


def tier(action: str) -> str | None:
    a = ACTIONS.get(action)
    return a["tier"] if a else None
