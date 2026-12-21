"""Step 18: the findings tools over MCP. Only the watch run connects to this server; question answering
can't, so it can never write. It writes to findings.duckdb only, never to the curated store or Azure.

The runner sets FINOPS_RUN_ID so each change is tied to the run that made it.
"""

import os

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from finops import findings

server = MCPServer(
    name="finops-findings",
    instructions="Memory for the daily watch: list open findings first, record confirmed problems, and "
    "resolve findings whose problem no longer shows. Every figure you record must come from a tool result.",
)
RUN_ID = os.getenv("FINOPS_RUN_ID")


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False))
def list_findings(status: str | None = "open") -> dict:
    """Findings from earlier watch runs. status: open (default), resolved, or null for all."""
    return findings.list_findings(status)


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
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
) -> dict:
    """Record a confirmed problem. kind: anomaly, budget, optimisation, capacity, model or allocation.
    scope_type: total, team, application or resource. topic keeps the key stable across days: the anomaly
    date (YYYY-MM-DD), the budget month (YYYY-MM), the optimisation lever as the tool names it, 'utilisation',
    'model choice' or 'unallocated'. Recording the same problem again updates it (outcome already_open);
    a resolved one is reopened. evidence: the tool names and figures used."""
    return findings.record_finding(
        kind, scope_type, scope, topic, title, cause, recommendation, impact_monthly, currency, evidence, RUN_ID
    )


@server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True))
def resolve_finding(finding_id: str, resolution: str) -> dict:
    """Mark an open finding resolved. resolution: the evidence from this run that the problem no longer shows."""
    return findings.resolve_finding(finding_id, resolution, RUN_ID)


if __name__ == "__main__":
    server.run("stdio")
