"""Framework guidance for AI infrastructure, model, budget and planning recommendations.

Each practice is paraphrased from the FinOps Foundation (FinOps for AI) or Microsoft (Foundry cost guidance,
Azure Well-Architected Framework, Azure AI cost optimization) and names the tools that put numbers on it.
The agent cites these sources when it recommends; it never invents a practice or a source.

Refresh: re-read each source page, update the paraphrase and CHECKED, and keep sources on the two
publishers below (a test enforces it).
"""

from __future__ import annotations

CHECKED = "2026-12-28"

FF_AI = "https://www.finops.org/wg/finops-for-ai-overview/"
MS_FOUNDRY = "https://learn.microsoft.com/azure/foundry/concepts/manage-costs"
MS_AI_COST = "https://learn.microsoft.com/startups/build/ai/ai-cost-optimization"
MS_WAF_AI = "https://learn.microsoft.com/azure/well-architected/ai/design-principles#cost-optimization"

SOURCES = {
    FF_AI: "FinOps Foundation, FinOps for AI Overview (last updated 2 December 2026)",
    MS_FOUNDRY: "Microsoft Learn, Cost and FinOps in Microsoft Foundry",
    MS_AI_COST: "Microsoft Learn, Optimize cost for AI workloads on Azure",
    MS_WAF_AI: "Microsoft Learn, Azure Well-Architected Framework: design principles for AI workloads",
}

# topic -> practices. Each practice: framework, practice (paraphrased), tools that quantify it, source.
GUIDANCE: dict[str, list[dict]] = {
    "model_selection": [
        {
            "framework": "FinOps Foundation",
            "practice": "Set quality criteria for each task, test candidate models against them, and choose the "
            "cheapest model that meets them; route simple requests to smaller models.",
            "tools": ["recommend_model", "what_if"],
            "source": FF_AI,
        },
        {
            "framework": "Microsoft",
            "practice": "Re-evaluate the model choice regularly, because prices and quality change quickly, and "
            "run the eval set before any prompt, model or routing change.",
            "tools": ["recommend_model"],
            "source": MS_AI_COST,
        },
    ],
    "allocation": [
        {
            "framework": "FinOps Foundation",
            "practice": "Tag training apart from inference and production apart from experiments, and map each "
            "API key to one team, application and cost centre.",
            "tools": ["get_spend", "get_usage"],
            "source": FF_AI,
        },
        {
            "framework": "Microsoft",
            "practice": "Tag every AI resource (for example cost centre, workload, environment and team) and use "
            "Foundry's project, agent and deployment tags to charge cost back.",
            "tools": ["get_spend"],
            "source": MS_FOUNDRY,
        },
    ],
    "unit_economics": [
        {
            "framework": "FinOps Foundation",
            "practice": "Track cost per inference, per user and per successful outcome for each use case, and "
            "report them as distributions rather than single averages.",
            "tools": ["unit_cost"],
            "source": FF_AI,
        },
    ],
    "budgeting": [
        {
            "framework": "FinOps Foundation",
            "practice": "Forecast over shorter windows and revise more often than for other cloud spend, and "
            "agree flexible funding for pilots with Finance.",
            "tools": ["forecast", "budget_plan", "budget_status"],
            "source": FF_AI,
        },
        {
            "framework": "Microsoft",
            "practice": "Azure Cost Management budgets send alerts but don't block requests, and cost data "
            "arrives 8 to 24 hours after usage; to stop spend at a limit, use Foundry cost controls "
            "(preview) or AI gateway token limits.",
            "tools": ["budget_plan", "budget_status"],
            "source": MS_FOUNDRY,
        },
    ],
    "anomalies": [
        {
            "framework": "FinOps Foundation",
            "practice": "Watch token throughput per application, not only daily spend, so runaway usage is "
            "caught early.",
            "tools": ["detect_anomalies", "daily_spend"],
            "source": FF_AI,
        },
    ],
    "capacity": [
        {
            "framework": "FinOps Foundation",
            "practice": "Use commitments or reservations only for predictable workloads, and work out the "
            "break-even utilisation before buying provisioned capacity.",
            "tools": ["ptu_vs_paygo", "traffic_profile", "capacity_check"],
            "source": FF_AI,
        },
        {
            "framework": "Microsoft",
            "practice": "Consider reservations and savings plans once inference spend has been steady for "
            "about 90 days.",
            "tools": ["ptu_vs_paygo"],
            "source": MS_AI_COST,
        },
    ],
    "token_efficiency": [
        {
            "framework": "FinOps Foundation",
            "practice": "Trim system prompts, cap output length, manage conversation history, retrieve only "
            "relevant content, cache stable prompt prefixes and batch work that isn't time-sensitive.",
            "tools": ["rag_cost", "agent_loop_cost", "what_if"],
            "source": FF_AI,
        },
        {
            "framework": "Microsoft",
            "practice": "Send work that can wait up to 24 hours (embeddings, evals, summaries) to the Batch API "
            "at a 50% discount, and keep the start of prompts identical so prompt caching applies.",
            "tools": ["rag_cost"],
            "source": MS_AI_COST,
        },
    ],
    "infrastructure": [
        {
            "framework": "FinOps Foundation",
            "practice": "Use serverless for sporadic load, autoscale and shut down idle compute, tier storage, "
            "and keep data and compute in the same region.",
            "tools": ["rag_cost", "traffic_profile"],
            "source": FF_AI,
        },
        {
            "framework": "Microsoft",
            "practice": "Pay only for what is used: scale down or stop resources that aren't in use, and avoid "
            "load-testing paid inference endpoints (simulate them or use spare provisioned capacity).",
            "tools": ["rag_cost", "capacity_check"],
            "source": MS_WAF_AI,
        },
        {
            "framework": "Microsoft",
            "practice": "Start on serverless or platform services, such as Azure OpenAI and Container Apps "
            "consumption, before self-hosting inference.",
            "tools": ["rag_cost"],
            "source": MS_AI_COST,
        },
    ],
    "governance": [
        {
            "framework": "FinOps Foundation",
            "practice": "Keep approved model lists, quotas, rate limits and budget thresholds, require review "
            "before deploying autonomous agents, name an owner for AI spend, and add cost and quality "
            "checks to deployment pipelines.",
            "tools": ["recommend_model", "budget_status"],
            "source": FF_AI,
        },
    ],
}


def framework_guidance(topic: str | None = None) -> dict:
    """Practices for a topic (or the list of topics), each with its framework, source and quantifying tools."""
    if topic is None:
        return {
            "status": "ok",
            "data": {"topics": sorted(GUIDANCE), "checked": CHECKED, "sources": SOURCES},
        }
    if topic not in GUIDANCE:
        return {"status": "error", "error": f"topic must be one of {sorted(GUIDANCE)} or omitted"}
    items = [{**g, "source_title": SOURCES[g["source"]]} for g in GUIDANCE[topic]]
    return {"status": "ok", "data": {"topic": topic, "checked": CHECKED, "practices": items}}
