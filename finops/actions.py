"""Step 19: the catalogue of changes the agent may propose, and who has to say yes.

Tiers:
  auto      - low risk and reversible: approved by policy and run by the executor without a person.
  approval  - a named person must approve the exact proposal (bound to its payload hash) first.
  human     - never proposed by the agent; people do these themselves (purchases and commitments).

`params` lists the fields a proposal must carry. The executor only runs actions listed here.
"""

from __future__ import annotations

ACTIONS: dict[str, dict] = {
    "notify": {
        "tier": "auto",
        "params": {"message"},
        "about": "Send a message to the application's owner.",
    },
    "open_ticket": {
        "tier": "auto",
        "params": {"title", "body"},
        "about": "Open a work item for the owning team.",
    },
    "set_budget_alert": {
        "tier": "approval",
        "params": {"scope_type", "scope", "amount", "thresholds"},
        "about": "Create or change an Azure budget and its alert thresholds (percent of amount).",
    },
    "switch_model": {
        "tier": "approval",
        "params": {"from_model", "to_model"},
        "about": "Move the application to another approved model. Needs a passing eval result first.",
    },
    "change_deployment_tier": {
        "tier": "approval",
        "params": {"resource_id", "from_tier", "to_tier"},
        "about": "Change a deployment's type or size (for example provisioned to pay-as-you-go).",
    },
    "purchase_reservation": {
        "tier": "human",
        "params": set(),
        "about": "Buy a reservation, PTU commitment or prepaid plan. People make purchases, not the agent.",
    },
}


def tier(action: str) -> str | None:
    a = ACTIONS.get(action)
    return a["tier"] if a else None
