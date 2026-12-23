"""Step 19: goals, proposals and follow-ups over MCP. Only watch and event runs connect to this server.

The agent can read its goals, propose changes and read follow-up results. It can't approve, apply or
mark anything applied: those are in finops.proposals (for people) and finops.executor (deterministic code).
Writes go to actions.duckdb only.
"""

import os

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from finops import events, goals, proposals

server = MCPServer(
    name="finops-actions",
    instructions="Goals and proposed changes. Propose only changes the application's goals allow, each tied to "
    "a finding, with figures taken from tool results. Proposals wait for a person unless their tier is auto.",
)
RO = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)
RUN_ID = os.getenv("FINOPS_RUN_ID")
EVENT_FILE = os.getenv("FINOPS_EVENT_FILE")


@server.tool(annotations=RO)
def get_goals(application: str | None = None) -> dict:
    """The goals for one application (owner, budget, quality bar, allowed actions), or for all of them."""
    return goals.get_goals(application)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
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
) -> dict:
    """Propose a change for a person (or, for the auto tier, policy) to approve. Never applies anything.
    action and its params: notify {message}; open_ticket {title, body}; set_budget_alert {scope_type, scope,
    amount, thresholds}; switch_model {from_model, to_model} (needs a passing eval); change_deployment_tier
    {resource_id, from_tier, to_tier}. The action must be in the application's allowed_actions (get_goals).
    expected_saving_monthly must come from a tool result. Proposing the same change again returns the
    existing proposal."""
    return proposals.propose_change(
        action, application, params, rationale, risk, rollback, expected_saving_monthly, currency, finding_id, RUN_ID
    )


@server.tool(annotations=RO)
def list_proposals(status: str | None = None) -> dict:
    """Proposed changes and their status: proposed, approved, rejected, needs_review, done, failed, unknown."""
    return proposals.list_proposals(status)


@server.tool(annotations=RO)
def list_followups(status: str | None = None) -> dict:
    """Checks of applied changes: expected vs actual saving. status: pending, confirmed, partial, regressed,
    no_data, or omitted for all."""
    return proposals.list_followups(status)


@server.tool(annotations=RO)
def get_trigger_event() -> dict:
    """The cleaned alert that started this run (event runs only)."""
    return events.get_trigger_event(EVENT_FILE)


if __name__ == "__main__":
    server.run("stdio")
