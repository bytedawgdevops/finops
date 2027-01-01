"""Step 5: expose the read-only tools over MCP (stdio). Written for the mcp Python SDK 2.x.

With mcp 1.x use: from mcp.server.fastmcp import FastMCP as MCPServer
"""

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from finops import guidance, tools

server = MCPServer(
    name="finops-tools",
    instructions="Read-only AI FinOps tools. Every figure you report must come from a tool result. "
    "Dates are ISO (YYYY-MM-DD). Amounts are in the currency each result reports.",
)
RO = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)


@server.tool(annotations=RO)
def get_spend(start: str, end: str, group_by: str = "team") -> dict:
    """AI spend (effective cost) between start and end, grouped by team, application or resource_id.
    Untagged spend is returned as an 'Unallocated' row."""
    return tools.get_spend(start, end, group_by)


@server.tool(annotations=RO)
def get_usage(start: str, end: str, group_by: str = "application", metric: str = "input_tokens") -> dict:
    """Token or request volumes. metric: input_tokens, output_tokens, cached_input_tokens or requests."""
    return tools.get_usage(start, end, group_by, metric)


@server.tool(annotations=RO)
def daily_spend(start: str, end: str, group_by: str = "team") -> dict:
    """AI spend per day between start and end, split by team, application or resource_id (for trends)."""
    return tools.daily_spend(start, end, group_by)


@server.tool(annotations=RO)
def unit_cost(application: str, metric: str, start: str, end: str) -> dict:
    """Unit economics for one application vs the prior period of equal length.
    metric: cost_per_request, cost_per_1k_tokens or tokens_per_request."""
    return tools.unit_cost(application, metric, start, end)


@server.tool(annotations=RO)
def detect_anomalies(start: str, end: str, group_by: str = "application") -> dict:
    """Cost spikes per day in the window, using a robust z-score against the same weekday
    over the previous 8 weeks. Each anomaly includes its likely driver."""
    return tools.detect_anomalies(start, end, group_by)


@server.tool(annotations=RO)
def capacity_check(resource_id: str, start: str, end: str) -> dict:
    """Peak utilization and fallback share for a provisioned deployment, with a sizing recommendation."""
    return tools.capacity_check(resource_id, start, end)


@server.tool(annotations=RO)
def scan_optimizations(start: str, end: str) -> dict:
    """Ranked optimization opportunities (caching, model right-sizing, token reduction) with
    estimated monthly savings and the quality risk of each."""
    return tools.scan_optimizations(start, end)


@server.tool(annotations=RO)
def forecast(application: str, horizon_months: int = 3, saving_pct: float = 0.0, price_change_pct: float = 0.0) -> dict:
    """Monthly cost forecast with a low-high band. saving_pct = expected saving from approved
    optimizations; price_change_pct = assumed price change (negative for a drop)."""
    return tools.forecast(application, horizon_months, saving_pct, price_change_pct)


@server.tool(annotations=RO)
def recommend_model(
    application: str,
    region: str | None = None,
    data_boundary: str | None = None,
    home_region: str | None = None,
    existing_customer: bool = False,
) -> dict:
    """Which model this application should use: the cheapest approved model that meets its needs
    (tools, API, context, region) and passes its quality bar on its own eval set, priced on its real
    token mix for the last 30 days. data_boundary (none, data_zone or region; default from the app's
    requirements) limits candidates to deployment types that keep processing inside it, priced at that
    type's own rates in home_region. Status: recommended, upgrade_for_quality, candidate_needs_eval,
    move_for_residency (current model can't run inside the boundary), no_compliant_model, keep_current
    or not_applicable (provisioned). Deprecated models are excluded as candidates unless existing_customer (this
    subscription has deployed that model version before); retirement warnings name Microsoft's replacement."""
    return tools.recommend_model(
        application, region=region, data_boundary=data_boundary, home_region=home_region,
        existing_customer=existing_customer,
    )  # fmt: skip


@server.tool(annotations=RO)
def what_if(
    application: str, model: str | None = None, cache_rate: float | None = None, volume_change_pct: float = 0.0
) -> dict:
    """Monthly cost now vs a scenario for one application: another model, a cached share of input
    (0-0.95) and/or a volume change in percent. Includes governance and quality warnings."""
    return tools.what_if(application, model, cache_rate, volume_change_pct)


@server.tool(annotations=RO)
def budget_status(scope_type: str, scope: str, month: str) -> dict:
    """Spend vs budget for a month (YYYY-MM). scope_type: team, application or total (scope ignored).
    Returns alert thresholds crossed with dates, and a month-end projection."""
    return tools.budget_status(scope_type, scope, month)


@server.tool(annotations=RO)
def budget_plan(
    scope_type: str,
    scope: str,
    month: str,
    growth_pct: float = 0.0,
    planned_saving_monthly: float = 0.0,
    apply_recommendations: bool = False,
) -> dict:
    """Suggested budget for a month (YYYY-MM) with P50 and P90, from the last 28 days of spend,
    adjusted for growth and savings. apply_recommendations=true subtracts the savings of current
    model recommendations in the scope."""
    return tools.budget_plan(scope_type, scope, month, growth_pct, planned_saving_monthly, apply_recommendations)


@server.tool(annotations=RO)
def ptu_vs_paygo(
    application: str | None = None,
    input_tokens_month: float | None = None,
    output_tokens_month: float | None = None,
    model: str | None = None,
    cached_share: float = 0.0,
    deployment: str = "global",
    ptus: int | None = None,
    async_share: float = 0.0,
    overrides: dict | None = None,
    region: str | None = None,
    peak_rpm: float | None = None,
    input_tokens_per_request: float | None = None,
    output_tokens_per_request: float | None = None,
) -> dict:
    """Provisioned throughput (PTU) vs pay-as-you-go monthly cost, for an existing application or for given
    monthly input/output tokens and model. deployment: global, data_zone or regional; give region (e.g.
    australiaeast) to price both sides at that deployment type's own rates there. Give peak_rpm with the
    average input and output tokens per request to size the PTUs from Microsoft's sizing table; otherwise
    ptus defaults to the smallest deployment. Returns the break-even utilisation per weighted token.
    async_share = share of traffic that could use Batch (global or data zone only). overrides = prices you
    were given, keyed 'service/sku/meter'. Reports which prices are unverified or missing."""
    return tools.ptu_vs_paygo(
        application,
        input_tokens_month,
        output_tokens_month,
        model,
        cached_share,
        deployment,
        ptus,
        async_share,
        overrides=overrides,
        region=region,
        peak_rpm=peak_rpm,
        input_tokens_per_request=input_tokens_per_request,
        output_tokens_per_request=output_tokens_per_request,
    )


@server.tool(annotations=RO)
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
    overrides: dict | None = None,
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
    hosting_active_hours: float = 730,
    private_endpoints: int = 0,
    private_link_gb_month: float = 0.0,
    private_dns_zones: int = 0,
    parsed_pages_month: int = 0,
    parse_model: str = "layout",
    blob_gb: float = 0.0,
) -> dict:
    """Full monthly cost of a RAG application: model tokens at the deployment type's price (global,
    data_zone or regional) in region, image input tokens (images_month at image_width x image_height),
    Azure Vision image embeddings, text embeddings, AI Search (none, serverless, basic, s1; Dedicated billed
    per replica x partition, priced for region), Redis semantic-cache nodes and Log Analytics, with cost per
    conversation and whether the semantic cache pays for itself. output_tokens_per_request + latency_target_s
    checks generation time against the target. to_currency (e.g. AUD) + gst_rate (0.10 in Australia) return
    the total ex and inc tax. Infrastructure: hosting_replicas x hosting_vcpu / hosting_memory_gib on Container
    Apps (hosting_active_hours busy, the rest idle), private_endpoints, private_link_gb_month, private_dns_zones,
    parsed_pages_month (Document Intelligence layout or read) and blob_gb. Status not_deployable = the model is
    Deprecated and existing_customer is false (new customers can't deploy it; the note names the replacement).
    Missing prices are listed and left out, never filled in."""
    return tools.rag_cost(
        input_tokens_month,
        output_tokens_month,
        model,
        cached_share,
        semantic_cache_hit_rate,
        embedding_tokens_month,
        search_sku,
        search_cu_hours_month,
        search_storage_gb,
        search_replicas,
        search_partitions,
        redis_nodes,
        log_gb_month,
        log_plan,
        conversations_month,
        long_context_share,
        overrides=overrides,
        region=region,
        deployment=deployment,
        images_month=images_month,
        image_width=image_width,
        image_height=image_height,
        image_embeddings_month=image_embeddings_month,
        vision_text_queries_month=vision_text_queries_month,
        output_tokens_per_request=output_tokens_per_request,
        latency_target_s=latency_target_s,
        to_currency=to_currency,
        fx_rate=fx_rate,
        gst_rate=gst_rate,
        existing_customer=existing_customer,
        hosting_replicas=hosting_replicas,
        hosting_vcpu=hosting_vcpu,
        hosting_memory_gib=hosting_memory_gib,
        hosting_active_hours=hosting_active_hours,
        private_endpoints=private_endpoints,
        private_link_gb_month=private_link_gb_month,
        private_dns_zones=private_dns_zones,
        parsed_pages_month=parsed_pages_month,
        parse_model=parse_model,
        blob_gb=blob_gb,
    )


@server.tool(annotations=RO)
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
    to_currency: str | None = None,
    fx_rate: float | None = None,
    gst_rate: float = 0.0,
) -> dict:
    """Cost per request and per month of a multi-turn agent loop, where every turn re-sends the growing
    history (input on turn k = base_tokens + tokens_added_per_turn x k) and reasoning is billed as output.
    turn_models and turn_reasoning_tokens (one entry per turn) model routed designs. Turns whose input
    exceeds the long-context threshold are priced at long-context rates."""
    return tools.agent_loop_cost(
        requests_month,
        turns,
        model,
        base_tokens,
        tokens_added_per_turn,
        output_tokens_per_turn,
        reasoning_tokens_per_turn,
        turn_models,
        turn_reasoning_tokens,
        cached_share,
        long_context_threshold,
        to_currency=to_currency,
        fx_rate=fx_rate,
        gst_rate=gst_rate,
    )


@server.tool(annotations=RO)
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
) -> dict:
    """Requests per minute from monthly volume: business-hours average, peak (peak_factors, default 1.5, 2
    and 3 x the average) and surge (x surge_multiplier), plus the tokens-per-minute quota the highest surge
    needs. With model and tokens per request: normal month, whole month at surge, extra per surge week on a
    30-day and a 4.33-week basis, and a month with surge_weeks of surge, at the deployment type's price in
    region. Use its peak requests per minute for ptu_vs_paygo."""
    return tools.traffic_profile(
        queries_month, business_hours_share, working_days, hours_per_day, peak_factors, surge_multiplier,
        surge_weeks, input_tokens_per_request, output_tokens_per_request, model, deployment, region,
    )  # fmt: skip


@server.tool(annotations=RO)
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
    input_tokens_per_turn: int = 3000,
    output_tokens_per_turn: int = 90,
    cached_share: float = 0.5,
    stt_commitment: str = "none",
    fixed_monthly: float = 0.0,
    customers: int | None = None,
    price_per_customer: float | None = None,
    target_margin: float = 0.70,
    overrides: dict | None = None,
    to_currency: str | None = None,
    fx_rate: float | None = None,
    gst_rate: float = 0.0,
) -> dict:
    """Cost per call and per month of an inbound AI phone agent: carrier minutes and numbers (Twilio, country
    us or au; number_type local, toll_free, or mobile in au), audio streaming, speech-to-text, text-to-speech
    and model tokens; the pipeline is voice_live_standard, voice_live_lite or speech_plus_model (Speech + model,
    stt_commitment none/2k/10k/50k). With customers and price_per_customer: gross margin vs target_margin, the
    price that meets it, included calls per customer and overage price. Missing prices are listed, never filled."""
    return tools.voice_call_cost(
        calls_month, avg_call_minutes, pipeline, country, number_type, phone_numbers, model, agent_talk_share,
        chars_per_second, turns_per_call, input_tokens_per_turn, output_tokens_per_turn, cached_share,
        stt_commitment, fixed_monthly, customers, price_per_customer, target_margin, overrides=overrides,
        to_currency=to_currency, fx_rate=fx_rate, gst_rate=gst_rate,
    )  # fmt: skip


@server.tool(annotations=RO)
def focus_ai_breakdown(start: str, end: str, application: str | None = None) -> dict:
    """AI cost and tokens by model from FOCUS 1.5 billing data: input and output tokens, prompt-cache reads
    and writes, cache hit rate, and cost by principal ID. Returns partial when the billing data has no
    FOCUS 1.5 AI columns (Azure exports FOCUS 1.2-preview today)."""
    return tools.focus_ai_breakdown(start, end, application)


@server.tool(annotations=RO)
def framework_guidance(topic: str | None = None) -> dict:
    """FinOps Foundation (FinOps for AI) and Microsoft (Foundry, Well-Architected) practices for a topic:
    model_selection, allocation, unit_economics, budgeting, anomalies, capacity, token_efficiency,
    infrastructure or governance. Omit topic to list them. Each practice names its source and the tools that
    put numbers on it. Cite the source when you recommend."""
    return guidance.framework_guidance(topic)


if __name__ == "__main__":
    server.run("stdio")
