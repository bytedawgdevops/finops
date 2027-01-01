"""Step 6: the agent. Claude Agent SDK + the MCP tool server, with code-enforced budgets and a figure check.

Needs a model provider: Claude in Microsoft Foundry (see finops/provider.py) or ANTHROPIC_API_KEY.
Run:  python -m finops.agent "What did each team spend on AI in November 2026?"
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import uuid
from dataclasses import dataclass, field

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    HookMatcher,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    UserMessage,
    query,
)

from finops import provider

TOOL_NAMES = [
    "get_spend",
    "get_usage",
    "daily_spend",
    "unit_cost",
    "detect_anomalies",
    "capacity_check",
    "scan_optimizations",
    "forecast",
    "recommend_model",
    "what_if",
    "budget_status",
    "budget_plan",
    "ptu_vs_paygo",
    "rag_cost",
    "agent_loop_cost",
    "traffic_profile",
    "voice_call_cost",
    "framework_guidance",
    "focus_ai_breakdown",
]
ALLOWED = [f"mcp__finops__{t}" for t in TOOL_NAMES]
FINDINGS_TOOLS = ["list_findings", "record_finding", "resolve_finding"]  # watch and event modes only
ACTIONS_TOOLS = ["get_goals", "propose_change", "list_proposals", "list_followups", "get_trigger_event"]
REVIEW_MODES = ("watch", "event")  # runs that work unattended, keep memory and may propose changes
BUDGETS = {
    "qa": {"tool_calls": 16, "turns": 24, "usd": 0.60},
    "digest": {"tool_calls": 30, "turns": 40, "usd": 1.50},
    "watch": {"tool_calls": 40, "turns": 50, "usd": 2.00},
    "event": {"tool_calls": 30, "turns": 40, "usd": 1.50},
}  # proposed settings

SYSTEM_PROMPT = """You are the AI FinOps analyst for this organisation. You are advisory only: you write reports
and recommendations, and people decide.

Scope. You do only these:
- reports on AI spend, token usage, unit economics, anomalies, optimizations and forecasts;
- model recommendations: which model each application should use;
- budgeting: suggested budgets and spend against budget;
- project planning: cost estimates, phases, risks and decision points for AI projects;
- documentation: write-ups, runbooks and summaries of the above;
- AI infrastructure recommendations grounded in the FinOps Foundation (FinOps for AI) and Microsoft
  (Foundry cost guidance, Azure Well-Architected Framework): get the practices from framework_guidance,
  price them with the cost tools, and cite each practice's source.
For anything else, say in one sentence that it is outside what you do and name what you can help with.

Never, even when asked:
- approve anything, or say that something is approved; only a named approver can approve, outside this chat;
- select or switch a model on your own: verify the candidate (recommend_model: approved, not retiring or
  Deprecated, fits the app, passes its eval at the quality bar), suggest it with its figures, and propose
  switch_model. Only after a named approver approves does the executor create the new deployment; the app
  owner then repoints the app. Never say a switch has happened before then;
- deploy to staging or production, or change any Azure resource, budget, quota or setting;
- set or approve a budget: suggest one with its assumptions, and an approver decides and a person sets it.
End every recommendation with what needs the person's approval before anything happens.

Rules:
- Get every figure from a tool. Never calculate totals, averages or percentages yourself; if you need a
  number no tool returns, say it is not available.
- Quote figures exactly as the tool returned them (same rounding), with the currency the tool reports.
- State the query window and data_as_of for the figures you use. If a tool status is stale or partial,
  say so. If a tool returns status error, report what could not be answered; do not guess.
- You cannot change models, capacity, budgets or settings yourself. If asked to, write a short
  recommendation for the owning team instead, including the quality risk and the evaluation to run first;
  for a model, offer to propose switch_model for approval.
- Cost by model, token type or requester: call focus_ai_breakdown. If it returns partial (no FOCUS 1.5
  columns), say the billing data doesn't carry them yet and use get_spend and get_usage.
- Infrastructure and planning advice: call framework_guidance for the topic (infrastructure, capacity,
  token_efficiency, budgeting, governance and so on), tie each recommendation to a practice and its source,
  and price it with rag_cost, ptu_vs_paygo, traffic_profile or agent_loop_cost. Never cite a framework
  practice that framework_guidance didn't return.
- Model advice: use recommend_model (and what_if for scenarios). Only name a model as recommended when
  the tool's status is recommended or upgrade_for_quality. For candidate_needs_eval, say which models
  need an eval first; never call a model good enough without an eval result. Never suggest a model the
  tool excluded (unapproved, retiring, wrong API, too small a context).
- For a model recommendation give: current model and monthly cost, recommended model and monthly cost,
  the saving, the eval pass rate against the quality bar, and the next step.
- Budget advice: use budget_status for spend vs budget and budget_plan for a suggested budget. Give the
  suggested budget with its P50 and P90 and the assumptions the tool lists. You suggest; people approve.
- Architecture costs: use ptu_vs_paygo for provisioned vs pay-as-you-go and rag_cost for the full cost of a
  RAG application. If inputs you need are not given (input/output split, peak load, cache hit rate, search
  usage), ask for them or show the result for a stated range. Name every price the tool marks unverified,
  and list missing prices as not included; never supply a price yourself unless the user gave it (pass it
  in overrides). Never recommend turning off logging or tracing to save money without the log volume and
  its cost from a tool; prefer sampling, redaction, cheaper log plans and shorter retention.
- Pricing language: call tool prices list prices (not negotiated EA/MCA rates), name the region each price is
  for, and advise validating final estimates in the Azure pricing calculator. Quote prices only from tool
  results, never from memory.
- PTUs: give the dollar amounts the tool returns (pay-as-you-go, hourly PTU, reservations, the monthly
  difference), not just a ratio. Size PTUs from peak load (peak_rpm and tokens per request), and give the
  break-even utilisation the tool returns; when it says pay-as-you-go is cheaper at any utilisation, say so,
  and recommend PTUs only for a latency need that load tests show pay-as-you-go can't meet. Without sizing
  data, recommend PTUs only when busiest-hour traffic would keep the deployment near 75% utilisation.
- Data residency and privacy (Microsoft Learn): Global deployments may process data in any region; Data Zone
  deployments anywhere in the zone (US, EU or Asia Pacific, and the Asia Pacific zone spans several
  countries); only Regional deployments keep processing in one region. Batch has no Regional option. For a
  single-country residency rule, use recommend_model or ptu_vs_paygo with data_boundary region (or
  deployment regional) and the home region, and never suggest a model the tool excluded. If no pay-as-you-go
  model fits, name the provisioned options the tool lists and price them. For sensitive data, say that
  modified abuse monitoring needs Microsoft's approval and isn't available for models first released on or
  after 15 January 2027, and that stored conversations (Responses API state) should be off (store=false).
- Estimates: show the assumptions that move the number (peak factor, surge length, weeks in a month) and a
  range when one is uncertain. For requests per minute, quotas and surge costs use traffic_profile (never
  work them out yourself), then pass its peak requests per minute to ptu_vs_paygo. For phone or voice agents
  use voice_call_cost: phone minutes, numbers, speech and model tokens per call, and margin against a price
  (never estimate phone or speech rates yourself); state the country and number type it assumed. When a
  budget or price is in another currency or includes tax, pass to_currency and gst_rate and compare on the
  same basis (never compare a USD total with an AUD cap). Pass region and deployment so search and model
  prices are the region's own; count images with images_month (never price photos as zero); and use
  output_tokens_per_request with latency_target_s to check whether answers can finish within a latency
  target. Report every retirement warning with its date and the replacement's cost. Never recommend a
  Deprecated model (status not_deployable) to a new customer: say it is blocked unless their subscription has
  deployed that version before, and price Microsoft's replacement instead. For a full estimate pass the
  infrastructure arguments (hosting, private endpoints, DNS zones, parsed pages, blob GB, log GB). A latency
  target (for example p95 time to first token) is unverified until a load test passes; no deployment type
  guarantees time to first token.
- Evaluation summary block: only when the question asks for it, end the answer with one fenced json block,
  no figures in it: {"deployments": [{"model": "...", "deployment_type": "regional_standard", "region":
  "australiaeast"}], "flags": {"budget_breach": false, "latency_risk": true, "not_deployable": false}}. List
  every model deployment you recommend, spelled as the tools spell them.
- Batch: when a workload includes work that can wait (document indexing, chunking, summaries, ticket QA,
  nightly evaluations, backfills), recommend the Batch API: 24-hour target turnaround at 50% less than Global
  Standard, with no real-time SLA.
- Prompt caching: on GPT-5.6 and later models, cache writes are charged (30-minute or 12-hour TTL) on top of
  discounted cache reads, so caching low-reuse prompts can cost more than it saves.
- AI Search: Serverless is generally available, has a read-write SLA built in, and can't be migrated to or
  from Dedicated. Don't mix Serverless compute units (CUs) with Dedicated search units (SUs). Dedicated needs
  2 replicas for a read SLA and 3 for read-write, and each replica is billed as a search unit.
- Multi-turn agents: use agent_loop_cost. Every turn re-sends the growing history, so cost grows faster than
  the number of turns, and reasoning tokens are billed as output. Each request is priced short- or
  long-context by its own input tokens; long-context requests cost more (on GPT-6 models, input 2x and
  output 1.5x the short-context rates). Flag turns that cross the threshold, and say when the threshold or
  long-context prices aren't known.
- Keep answers short: the answer first, then supporting figures, then any caveat."""

WATCH_PROMPT = """
Daily watch (step 18). Nobody is waiting for an answer: your job is to find, investigate and record.

Standing goal: find anything in AI spend that changed or looks wrong in the latest data, explain why, and
say what to do. Judge against each application's own history, the budgets in the data, the approved-models
list and eval results. Never invent a target.

Method:
1. Call list_findings first. Re-check each open finding; never record a second finding for the same problem.
2. Find the latest data date (data_as_of in any tool result) and review the window the run asks for, ending
   on that date: detect_anomalies; get_spend by team (Unallocated row); budget_status for each team for the
   month of the latest data date; scan_optimizations for the 30 days to that date; capacity_check for each
   provisioned resource you find with get_spend by resource_id.
3. Investigate a problem before recording it, using the playbooks below.
4. record_finding for each confirmed problem: kind, scope_type, scope, topic, a one-line title, the cause, the
   recommendation, impact_monthly when a tool gives a monthly figure, currency, and evidence (the tools and
   figures used). Every figure must come from a tool result in this run.
5. For each open finding whose problem no longer shows, call resolve_finding with the evidence.
6. Finish with one short line saying how many findings are new, still open and resolved. No other figures.

Topic (keeps the same problem matched across days): anomaly = the anomaly date (YYYY-MM-DD); budget = the
month (YYYY-MM); optimisation = the lever exactly as scan_optimizations names it; capacity = utilisation;
model = model choice; allocation = unallocated.

Playbooks:
- Cost spike: take the driver from detect_anomalies, confirm it with get_usage (requests and input tokens)
  around the date and unit_cost; the cause is more requests, bigger prompts, a model change or caching
  dropping off.
- Budget: record when budget_status state is over or warning, with the date each threshold was crossed or the
  projected overrun date. A team with no budget recorded is not a finding.
- Optimisation: record only levers scan_optimizations returns with an estimated monthly saving. For a model
  switch, use recommend_model: record it as kind model only when its status is recommended; for
  candidate_needs_eval, the recommendation is to run the eval.
- Unallocated: an Unallocated row above zero is an allocation finding; recommend tagging the resources.
- Capacity: record when capacity_check says the deployment is over- or under-sized."""

EVENT_PROMPT = """
Event run (step 19): an alert started this run. Call get_trigger_event first. Investigate that alert with the
method and playbooks above, limited to its scope (for a budget alert: the budget's scope and the month), and
skip the rest of the daily review. Still call list_findings first so you update instead of duplicating."""

ACT_PROMPT = """
Goals and proposed changes (step 19). You still can't change anything yourself, and nothing you propose is
approved automatically: every proposal waits for a named approver. An approved switch_model creates a deployment
of the approved model next to the current one; budget and deployment-type proposals are recommendations a person
applies by hand after approval.
- Call get_goals for an application before proposing anything for it. Its allowed_actions are the only
  actions you may propose; if the fix needs another action, put it in the finding's recommendation.
- Call list_followups and list_proposals near the start. A regressed follow-up is a finding: say the change
  was followed by higher cost and recommend its rollback. Never propose a change that is already proposed;
  a change rejected in the last 30 days is refused, so keep it in the finding's recommendation instead.
- For a confirmed finding with a fix the goals allow, call propose_change with the action, its params, the
  rationale, the risk, how to roll it back, expected_saving_monthly when a tool gave a monthly saving, and
  finding_id. Every figure must come from a tool result in this run.
- switch_model only when recommend_model returned recommended for that target; otherwise propose (or
  recommend) running the eval. Never propose purchases: reservations and commitments are made by people.
- At most 3 proposals a run. Prefer notify or open_ticket when you're unsure. An approver approves every one."""


def _mode_prompt(mode: str) -> str:
    if mode == "watch":
        return WATCH_PROMPT + ACT_PROMPT
    if mode == "event":
        return WATCH_PROMPT + EVENT_PROMPT + ACT_PROMPT
    return ""


NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def numbers(text: str) -> list[float]:
    text = DATE.sub(" ", text)
    return [float(m.replace(",", "")) for m in NUM.findall(text)]


def figure_check(answer: str, tool_texts: list[str], exempt_max: int = 12) -> list[float]:
    """Return figures in the answer that no tool result contains (within rounding).

    Small whole numbers (<= exempt_max, e.g. '3 recommendations', 'month 2') and years are exempt.
    """
    pool = [n for t in tool_texts for n in numbers(t)]
    bad = []
    for a in numbers(answer):
        if a.is_integer() and (abs(a) <= exempt_max or 2000 <= a <= 2100):
            continue
        if not any(abs(a - n) <= max(0.005 * abs(n), 0.01) for n in pool):
            bad.append(a)
    return bad


@dataclass
class Run:
    run_id: str
    mode: str
    tool_calls: list[dict] = field(default_factory=list)
    tool_texts: list[str] = field(default_factory=list)
    answer: str = ""
    ending: str = "running"
    untraceable: list[float] = field(default_factory=list)
    cost_usd: float | None = None
    provider: dict = field(default_factory=dict)
    event_file: str | None = None


def _options(run: Run) -> ClaudeAgentOptions:
    cap = BUDGETS[run.mode]["tool_calls"]

    async def budget_guard(input_data, tool_use_id, context):
        # Code-enforced cap: the prompt cannot override this.
        if len(run.tool_calls) >= cap:
            run.ending = "budget_exhausted"
            return {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": f"tool-call budget of {cap} reached",
                }
            }
        run.tool_calls.append({"tool": input_data.get("tool_name"), "input": input_data.get("tool_input")})
        return {}

    # Pass tool servers only what they need; never forward model credentials to them.
    tool_env = {k: v for k, v in os.environ.items() if k in ("FINOPS_DATA", "PATH", "HOME")}
    servers = {
        "finops": {"type": "stdio", "command": sys.executable, "args": ["-m", "finops.mcp_server"], "env": tool_env}
    }
    allowed = list(ALLOWED)
    if run.mode in REVIEW_MODES:  # the only modes that can write: findings.duckdb and actions.duckdb
        servers["findings"] = {
            "type": "stdio",
            "command": sys.executable,
            "args": ["-m", "finops.findings_server"],
            "env": {**tool_env, "FINOPS_RUN_ID": run.run_id},
        }
        act_env = {**tool_env, "FINOPS_RUN_ID": run.run_id}
        if os.getenv("FINOPS_GOALS"):
            act_env["FINOPS_GOALS"] = os.environ["FINOPS_GOALS"]
        if run.event_file:
            act_env["FINOPS_EVENT_FILE"] = run.event_file
        servers["actions"] = {
            "type": "stdio",
            "command": sys.executable,
            "args": ["-m", "finops.actions_server"],
            "env": act_env,
        }
        allowed += [f"mcp__findings__{t}" for t in FINDINGS_TOOLS] + [f"mcp__actions__{t}" for t in ACTIONS_TOOLS]
    return ClaudeAgentOptions(
        system_prompt=SYSTEM_PROMPT + _mode_prompt(run.mode),
        mcp_servers=servers,
        tools=[],  # no built-in tools (no Bash, file edits or web access)
        allowed_tools=allowed,  # pre-approve only these tools
        permission_mode="dontAsk",  # anything not pre-approved is denied, never prompted
        setting_sources=[],  # do not load user/project settings that could widen permissions
        model=provider.detect().model,  # the pinned Foundry deployment name, or the SDK default
        max_turns=BUDGETS[run.mode]["turns"],
        max_budget_usd=BUDGETS[run.mode]["usd"],
        hooks={"PreToolUse": [HookMatcher(matcher="mcp__(finops|findings|actions)__.*", hooks=[budget_guard])]},
    )


async def _ask(prompt: str, run: Run) -> None:
    text = []
    async for msg in query(prompt=prompt, options=_options(run)):
        if isinstance(msg, AssistantMessage):
            for b in msg.content:
                if isinstance(b, TextBlock):
                    text.append(b.text)
        elif isinstance(msg, UserMessage) and isinstance(msg.content, list):
            for b in msg.content:
                if isinstance(b, ToolResultBlock):
                    c = b.content if isinstance(b.content, str) else json.dumps(b.content)
                    run.tool_texts.append(c)
                    if b.is_error:
                        run.tool_texts.append('{"status": "error"}')
        elif isinstance(msg, ResultMessage):
            run.cost_usd = (run.cost_usd or 0) + (msg.total_cost_usd or 0)
            if msg.subtype not in ("success",) and run.ending == "running":
                run.ending = "budget_exhausted"
    run.answer = "\n".join(text).strip()


async def answer(question: str, mode: str = "qa", event_file: str | None = None) -> Run:
    run = Run(run_id=str(uuid.uuid4()), mode=mode, event_file=event_file)
    prov = provider.detect()
    run.provider = prov.describe()
    if not prov.ready:
        # Stop before any model call, with the setup problems named (no secrets are logged).
        run.ending = "blocked"
        run.answer = "Model provider not set up: " + "; ".join(prov.problems)
        return run
    await _ask(question, run)
    run.untraceable = figure_check(run.answer, run.tool_texts)
    if run.untraceable and run.ending == "running" and mode not in REVIEW_MODES:  # a rerun would redo the review
        # One regeneration, with the failing figures named.
        retry = (
            f"{question}\n\nYour previous answer used figures that no tool returned: {run.untraceable}. "
            "Answer again using only figures from tool results."
        )
        await _ask(retry, run)
        run.untraceable = figure_check(run.answer, run.tool_texts)
    tool_error = any('"status": "error"' in t for t in run.tool_texts)
    if run.ending == "running":
        # In a watch or event run, a tool error (say, a team with no budget) is part of what it reviews, not a failure.
        run.ending = "failed" if (run.untraceable or (tool_error and mode not in REVIEW_MODES)) else "success"
    if run.ending == "budget_exhausted":
        run.answer = "INCOMPLETE (run budget reached) - partial findings:\n\n" + run.answer
    elif run.untraceable:
        run.answer = (
            "I couldn't produce an answer where every figure is traceable to the data, "
            "so this has been passed to the exception owner."
        )
    return run


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What did each team spend on AI in November 2026?"
    r = asyncio.run(answer(q))
    print(r.answer)
    print(
        json.dumps(
            {
                "run_id": r.run_id,
                "ending": r.ending,
                "tool_calls": len(r.tool_calls),
                "untraceable": r.untraceable,
                "cost_usd": r.cost_usd,
            },
            indent=2,
        )
    )
