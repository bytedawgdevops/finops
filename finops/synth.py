"""Step 2: generate synthetic FOCUS-style billing, token logs, rate card and allocation map.

Prices are illustrative only. Replace dim_rate_card with your real rates in step 9.
"""

import json
import os
import random
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

DATA = Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parent.parent / "data"))
START, DAYS = date(2026, 10, 1), 61  # 1 Oct - 30 Nov 2026
ANOMALY_DAY, ANOMALY_APP = date(2026, 11, 20), "intake-classifier"
SEED = 42

CURRENCY = "USD"
# Azure OpenAI Global Standard list prices, USD per 1M tokens, short-context band, as published by
# third-party trackers citing Azure's price sheet (checked 18 Dec 2026). Not your negotiated rates:
# replace this file with your Cost Management price-sheet export for real data (guide step 9).
# Cache-write rates for GPT-6.1/6.2 aren't published yet; 1.25x input is the published GPT-6 ratio.
RATE_CARD = [
    # model, deployment_type, tier, in, cached, cache_write, out
    ("gpt-6.2-sol", "standard", "large", 2.00, 0.10, 2.50, 10.00),
    ("gpt-6.1-terra", "standard", "medium", 1.00, 0.05, 1.25, 5.00),
    ("gpt-6-luna", "standard", "small", 0.10, 0.01, 0.125, 0.50),
    ("gpt-6-luna", "provisioned", "small", 0.00, 0.00, 0.00, 0.00),  # billed hourly instead
]
PTU_HOURLY_COST = 9.00  # illustrative USD per hour for the provisioned deployment (not a published rate)
PTU_CAPACITY_TOKENS_PER_HOUR = 4_000_000

# app, team, model, deployment_type, resource, req/hour, input tok, output tok, cached share, prompt repeat
APPS = [
    ("triage-assistant", "clinical-ops", "gpt-6.2-sol", "standard", "aoai-prod/triage", 120, 6000, 400, 0.0, True),
    ("doc-summariser", "records", "gpt-6.1-terra", "standard", "aoai-prod/summarise", 300, 3500, 600, 0.45, False),
    ("intake-classifier", "intake", "gpt-6.2-sol", "standard", "aoai-prod/classify", 900, 450, 8, 0.10, False),
    ("search-assist", "digital", "gpt-6-luna", "provisioned", "aoai-prod/search-ptu", 150, 2500, 300, 0.30, False),
]
UNTAGGED = ("aoai-dev/sandbox", 9.0)  # resource with no tags, USD per day
# Supporting and non-AI rows, so the scope rules are exercised (see pipeline.py):
#  - AI Search is "Analytics" in the toolkit's Services open data, but is tagged to an AI app -> in scope
#  - the intranet VM is untagged "Compute" -> out of scope
#  - the sandbox row has no ServiceCategory, so it is classified from x_ResourceType via open data -> AI
AI_SEARCH = ("aisearch-triage", 2.50, "Azure AI Search", "Analytics", "microsoft.search/searchservices")
NON_AI_VM = ("vm-intranet-01", 40.0, "Virtual Machines", "Compute", "microsoft.compute/virtualmachines")
AOAI = ("Azure AI Services", "AI and Machine Learning", "microsoft.cognitiveservices/accounts")
CACHE_WRITE_SHARE = 0.03  # share of input written to the prompt cache, for apps that use caching

# --- Model and budget advice (guide step 14) -------------------------------------------------------
# Model catalog: every model the advisor may consider. GPT-6.x prices match RATE_CARD and the published
# list prices noted above (checked 18 Dec 2026). Rows marked "illustrative" (GPT-5.6 cached/cache-write
# prices, its context window, regions, retirement dates and approval flags) are made up for testing:
# replace them with your Azure price sheet, the Foundry model docs and your approved-models list.
PRICE_AS_OF = "2026-12-18"
CATALOG_COLUMNS = [
    "model",
    "tier",
    "price_input_per_1m",
    "price_cached_per_1m",
    "price_cache_write_per_1m",
    "price_output_per_1m",
    "context_window",
    "max_output_tokens",
    "tools_api",  # any = tools on Chat Completions and Responses; responses_only = tools need Responses API
    "regions",
    "retirement_date",
    "approved",
    "source",
    "price_as_of",
    # Long-context requests (input tokens above the model's threshold) are billed at higher rates.
    "price_long_input_per_1m",
    "price_long_cached_per_1m",
    "price_long_output_per_1m",
    "price_cache_write_12h_per_1m",
    "long_context_threshold",  # input tokens per request; published only on the Azure pricing page
]
LIST = "Azure Global Standard list price via third-party trackers"
VERIFIED_ON = "2026-12-24"
RETAIL = "Azure Retail Prices API, Australia East"
RETAIL_GL = RETAIL + " (Std Gl meters)"
# Microsoft Learn (PTU sizing, normalized token weights) gives long-context and 12-hour cache-write prices as
# fixed multiples of each model's short-context input price. Rows below apply those multiples to the base
# price, so they are only as verified as the base price. GPT-6.1 Terra and GPT-5.6 aren't in that table.
WEIGHTS = "; long-context and 12h write = Microsoft Learn weights x base price"
MS_SOL = "Microsoft Learn: GPT-6 Sol Global Standard example prices (verified)"
MODEL_CATALOG = [
    # model, tier, in, cached, 30m write, out, context, max out, tools_api, regions, retires, approved, source,
    # as of, long in, long cached, long out, 12h write, long-context threshold (blank = not known)
    ("gpt-6.2-astra", "frontier", 8.00, 0.40, 10.00, 40.00, 1_050_000, 128_000, "responses_only",
     "australiaeast;eastus2", "", True, LIST + WEIGHTS, PRICE_AS_OF, 16.00, 0.80, 60.00, 20.00, None),
    ("gpt-6-astra", "frontier", 10.00, 1.00, 12.50, 50.00, 1_050_000, 128_000, "responses_only",
     "eastus2", "2028-01-11", False, LIST + "; approval illustrative" + WEIGHTS, PRICE_AS_OF, 20.00, 2.00, 75.00, 25.00,
     None),
    ("gpt-6.2-sol", "large", 2.00, 0.10, 2.50, 10.00, 1_050_000, 128_000, "responses_only",
     "australiaeast;eastus2", "", True, LIST + WEIGHTS, PRICE_AS_OF, 4.00, 0.20, 15.00, 5.00, None),
    ("gpt-6-sol", "large", 2.00, 0.20, 2.50, 10.00, 1_050_000, 128_000, "any",
     "australiaeast;eastus2", "2028-03-11", False, MS_SOL + "; approval illustrative", PRICE_AS_OF, 4.00, 0.40, 15.00,
     5.00, None),
    ("gpt-6.1-terra", "medium", 1.00, 0.05, 1.25, 5.00, 1_050_000, 128_000, "any",
     "australiaeast;eastus2", "2027-10-26", True, LIST, PRICE_AS_OF, None, None, None, None, None),
    ("gpt-6-luna", "small", 0.10, 0.01, 0.125, 0.50, 1_050_000, 128_000, "any",
     "australiaeast;eastus2", "2028-03-11", True, LIST + WEIGHTS, PRICE_AS_OF, 0.20, 0.02, 0.75, 0.25, None),
    ("gpt-5.6-terra", "medium", 2.00, 0.20, 2.50, 12.00, 400_000, 128_000, "any",
     "australiaeast;eastus2", "2028-01-11", True, "input/output list price; rest illustrative", PRICE_AS_OF,
     None, None, None, None, None),
    # Step 20: verified against the Azure Retail Prices API (Australia East, Global Standard meters) and the
    # Microsoft Learn retirement schedule on 2026-12-24. Context window and approval are illustrative.
    ("gpt-5.6-sol", "large", 4.00, 0.40, 5.00, 20.00, 400_000, 128_000, "any",
     "australiaeast;eastus2", "2028-01-11", True, RETAIL_GL + "; context and approval illustrative", VERIFIED_ON,
     8.00, 0.80, 30.00, None, None),
    # gpt-4.1 models don't charge cache writes (charged from GPT-5.6 on). Deprecated: retires 2027-04-14.
    ("gpt-4.1-mini", "small", 0.40, 0.10, 0.0, 1.60, 1_000_000, 32_000, "any",
     "australiaeast;eastus2", "2027-04-14", False, RETAIL_GL + "; deprecated, context illustrative", VERIFIED_ON,
     None, None, None, None, None),
    # gpt-4o 2024-11-20: Legacy (new deployments allowed) until 2027-04-14; Global prices verified 2026-12-24.
    ("gpt-4o", "medium", 2.50, 1.25, 0.0, 10.00, 128_000, 16_384, "any",
     "australiaeast;eastus2", "2027-04-14", False, RETAIL_GL + "; version 2024-11-20; context per Microsoft Learn",
     VERIFIED_ON, None, None, None, None, None),
]  # fmt: skip

# Step 20: where each model can run, by deployment type and region, with that deployment's own token prices.
# Data residency depends on the deployment type, not on the region the resource sits in:
#   global_*      processed in any region where the model runs
#   data_zone_*   processed anywhere in the data zone (us, eu or apac; apac spans several countries)
#   regional_*    processed only in the deployment's region
# Prices are per 1M tokens (short context). A row without prices records availability only: the tools
# report the price as missing instead of borrowing another deployment type's price.
DEPLOYMENT_COLUMNS = [
    "model", "deployment_type", "region", "data_zone", "price_input_per_1m", "price_cached_per_1m",
    "price_cache_write_per_1m", "price_output_per_1m", "source", "verified", "price_as_of",
]  # fmt: skip
AVAIL = "Microsoft Learn region availability, checked 2026-12-24"
MODEL_DEPLOYMENTS = [
    ("gpt-5.6-sol", "global_standard", "australiaeast", "", 4.00, 0.40, 5.00, 20.00, RETAIL_GL, True, VERIFIED_ON),
    ("gpt-5.6-sol", "data_zone_standard", "australiaeast", "apac", 4.80, 0.48, 6.00, 24.00,
     RETAIL + " (Std DZ meters)", True, VERIFIED_ON),
    ("gpt-5.6-sol", "regional_standard", "australiaeast", "", 5.00, 0.50, 6.25, 25.00,
     RETAIL + " (Std Rg meters)", True, VERIFIED_ON),
    ("gpt-4.1-mini", "global_standard", "australiaeast", "", 0.40, 0.10, 0.0, 1.60, RETAIL_GL, True, VERIFIED_ON),
    ("gpt-4.1-mini", "regional_standard", "australiaeast", "", 0.44, 0.11, 0.0, 1.76,
     RETAIL + " (regnl meters)", True, VERIFIED_ON),
    ("gpt-4o", "global_standard", "australiaeast", "", 2.50, 1.25, 0.0, 10.00, RETAIL_GL, True, VERIFIED_ON),
    ("gpt-4o", "regional_standard", "australiaeast", "", 2.75, 1.375, 0.0, 11.00,
     RETAIL + " (gpt 4o 1120 regnl meters)", True, VERIFIED_ON),
    *[(m, "data_zone_standard", "australiaeast", "apac", None, None, None, None, AVAIL, True, VERIFIED_ON)
      for m in ("gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna")],
    *[(m, "regional_provisioned", "australiaeast", "", None, None, None, None, AVAIL, True, VERIFIED_ON)
      for m in ("gpt-5.6-sol", "gpt-5.4", "gpt-5.4-mini", "gpt-5.2", "gpt-5.1", "gpt-5", "gpt-5-mini",
                "gpt-4.1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini")],
]  # fmt: skip

# Model lifecycle (Microsoft Learn "Model retirement schedule" and "Foundry Models lifecycle and support policy",
# checked 2026-12-24). Deprecated = existing customers only: a subscription that has never deployed that model
# version can't create a deployment. Legacy = still open to new deployments. Replacements are Microsoft's.
LIFECYCLE_COLUMNS = [
    "model", "version", "lifecycle", "retirement_date", "regional_replacement", "global_replacement", "source",
    "verified", "as_of",
]  # fmt: skip
SCHEDULE = "Microsoft Learn model retirement schedule, checked 2026-12-24"
MODEL_LIFECYCLE = [
    ("gpt-4.1-mini", "2025-04-14", "Deprecated", "2027-04-14", "gpt-5-mini", "gpt-6-luna", SCHEDULE, True, VERIFIED_ON),
    ("gpt-4.1", "2025-04-14", "Deprecated", "2027-04-14", "", "", SCHEDULE, True, VERIFIED_ON),
    ("gpt-4.1-nano", "2025-04-14", "Deprecated", "2027-04-14", "", "", SCHEDULE, True, VERIFIED_ON),
    ("gpt-4o-mini", "2024-07-18", "Deprecated", "2027-04-14", "gpt-5-mini", "gpt-6-luna", SCHEDULE, True, VERIFIED_ON),
    ("gpt-4o", "2024-11-20", "Legacy", "2027-04-14", "gpt-5.1", "gpt-6-luna", SCHEDULE, True, VERIFIED_ON),
    ("gpt-5.6-sol", "2026-07-09", "GA", "2028-01-11", "", "", SCHEDULE, True, VERIFIED_ON),
    ("gpt-5.6-luna", "2026-07-09", "GA", "2028-01-11", "", "", SCHEDULE, True, VERIFIED_ON),
    ("gpt-5.6-terra", "2026-07-09", "GA", "2028-01-11", "", "", SCHEDULE, True, VERIFIED_ON),
    ("gpt-6-astra", "2026-09-03", "GA", "2028-01-11", "", "", SCHEDULE, True, VERIFIED_ON),
    ("gpt-6-luna", "2026-09-22", "GA", "2028-03-11", "", "", SCHEDULE, True, VERIFIED_ON),
    ("gpt-6-sol", "2026-09-22", "GA", "2028-03-11", "", "", SCHEDULE, True, VERIFIED_ON),
    ("gpt-6.1-sol", "2026-09-29", "GA", "2028-03-11", "", "", SCHEDULE, True, VERIFIED_ON),
    ("gpt-6.1-terra", "2026-10-26", "GA", "2027-10-26", "", "", SCHEDULE, True, VERIFIED_ON),
]  # fmt: skip

# Step 20: provisioned throughput sizing, from Microsoft Learn "Determine PTU sizing for a workload"
# (checked 2026-12-24). input_tpm_per_ptu = input tokens a minute one PTU serves; output_weight = how many
# input tokens one output token counts as. GPT-6 models use normalized token weights; their short-output
# weight equals the output/input Global Standard price ratio (5 for GPT-6 Sol on Microsoft Learn).
PTU_SPEC_COLUMNS = [
    "model", "input_tpm_per_ptu", "output_weight", "gdz_min", "gdz_step", "regional_min", "regional_step",
    "latency_target", "source", "verified", "as_of",
]  # fmt: skip
SIZING = "Microsoft Learn PTU sizing table, checked 2026-12-24"
PTU_SPECS = [
    ("gpt-6.2-sol", 2950, 5, 15, 5, 25, 25, "99% > 50 TPS", SIZING + "; weight = price ratio", True, VERIFIED_ON),
    ("gpt-6.1-sol", 3000, 5, 15, 5, 25, 25, "99% > 50 TPS", SIZING + "; weight = price ratio", True, VERIFIED_ON),
    ("gpt-6-sol", 3000, 5, 15, 5, 15, 5, "99% > 80 TPS", SIZING, True, VERIFIED_ON),
    ("gpt-6-luna", 59400, 5, 15, 5, 15, 5, "99% > 100 TPS", SIZING + "; weight = price ratio", True, VERIFIED_ON),
    ("gpt-5.6-terra", 3000, 6, 15, 5, 15, 5, "99% > 70 TPS", SIZING, True, VERIFIED_ON),
    ("gpt-5.6-sol", 1200, 6, 15, 5, 15, 5, "99% > 80 TPS", SIZING, True, VERIFIED_ON),
    ("gpt-5.4", 2400, 6, 15, 5, 50, 50, "99% > 50 TPS", SIZING, True, VERIFIED_ON),
    ("gpt-5.4-mini", 7900, 6, 15, 5, 25, 25, "99% > 100 TPS", SIZING, True, VERIFIED_ON),
    ("gpt-5.1", 4750, 8, 15, 5, 50, 50, "99% > 50 TPS", SIZING, True, VERIFIED_ON),
    ("gpt-5-mini", 23750, 8, 15, 5, 25, 25, "99% > 80 TPS", SIZING, True, VERIFIED_ON),
    ("gpt-4.1", 3000, 4, 15, 5, 50, 50, "99% > 80 TPS", SIZING, True, VERIFIED_ON),
    ("gpt-4.1-mini", 14900, 4, 15, 5, 25, 25, "99% > 90 TPS", SIZING, True, VERIFIED_ON),
]  # fmt: skip

# What each app needs from a model. quality_bar = minimum eval pass rate to accept a model.
APP_REQUIREMENTS = [
    # application, needs_tools, api, min_context_tokens, quality_bar, data_boundary, home_region
    # data_boundary: none (any deployment type), data_zone (processing within the home region's data zone)
    # or region (processing only in home_region, so Regional deployments only).
    ("triage-assistant", True, "responses", 32_000, 0.92, "none", ""),
    ("doc-summariser", False, "chat", 16_000, 0.90, "none", ""),
    ("intake-classifier", False, "chat", 4_000, 0.95, "none", ""),
    ("search-assist", False, "chat", 8_000, 0.90, "none", ""),
]
APP_REQUIREMENT_COLUMNS = [
    "application", "needs_tools", "api", "min_context_tokens", "quality_bar", "data_boundary", "home_region",
]  # fmt: skip

# Offline eval results (pass rate on each app's own test set). Illustrative numbers: run your own evals.
MODEL_EVALS = [
    # application, model, eval_set, cases, pass_rate, eval_date
    ("triage-assistant", "gpt-6.2-sol", "triage-golden-v3", 200, 0.96, "2026-12-01"),
    ("triage-assistant", "gpt-6.1-terra", "triage-golden-v3", 200, 0.94, "2026-12-01"),
    ("triage-assistant", "gpt-6-luna", "triage-golden-v3", 200, 0.81, "2026-12-01"),
    ("doc-summariser", "gpt-6.1-terra", "summaries-v2", 150, 0.93, "2026-11-15"),
    ("doc-summariser", "gpt-6-luna", "summaries-v2", 150, 0.86, "2026-11-15"),
    ("intake-classifier", "gpt-6.2-sol", "intake-labels-v1", 500, 0.98, "2026-10-20"),
]

# Monthly budgets (illustrative): scope_type is team or application; amounts in BillingCurrency.
BUDGETS = [
    # scope_type, scope, month, amount, alert_pcts
    ("team", "clinical-ops", "2026-11", 800.00, "80;100"),
    ("team", "records", "2026-11", 450.00, "80;100"),
    ("team", "intake", "2026-11", 400.00, "80;100"),
    ("team", "digital", "2026-11", 6_600.00, "80;100"),
    ("team", "clinical-ops", "2026-12", 800.00, "80;100"),
    ("team", "records", "2026-12", 450.00, "80;100"),
    ("team", "intake", "2026-12", 400.00, "80;100"),
    ("team", "digital", "2026-12", 6_600.00, "80;100"),
]


# Non-model service prices (guide step 16). Every row says where its price came from and whether it was
# checked against Microsoft's own documentation. Only the Batch discount was: Microsoft's pricing pages load
# prices dynamically, so the dollar figures are third-party or reported. Region is the one each price is for.
# A blank price means "not known": the tools report it as missing and never fill it in. Replace these with
# Azure pricing calculator or Retail Prices API figures for your region, and set verified to True for those.
TRACKER = "third-party pricing tracker, Dec 2026"
REPORTED = "reported in review feedback, Dec 2026; not found on a Microsoft page"
RETAIL_US = "Azure Retail Prices API, US East (Azure Speech)"
RETAIL_US2 = "Azure Retail Prices API, US East 2 (Voice Live API meters)"
RETAIL_VL = "Azure Retail Prices API, Australia East (Voice Live API meters)"
RETAIL_SP = "Azure Retail Prices API, Australia East (Azure Speech)"
TWILIO_US = "Twilio US voice pricing page (twilio.com/en-us/voice/pricing/us)"
TWILIO_AU = "Twilio Australia voice pricing page; shows $ without naming the currency, read as USD"
SERVICE_PRICE_COLUMNS = ["service", "sku", "meter", "unit", "price", "region", "source", "verified", "price_as_of"]
SERVICE_PRICES = [
    # Provisioned throughput: Azure Retail Prices API, Australia East, checked 2026-12-24 (step 20).
    ("aoai_ptu", "global", "hourly", "PTU-hour", 1.00, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("aoai_ptu", "data_zone", "hourly", "PTU-hour", 1.20, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("aoai_ptu", "regional", "hourly", "PTU-hour", 2.28, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("aoai_ptu", "global", "reservation_1m", "PTU-month", 260.00, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("aoai_ptu", "data_zone", "reservation_1m", "PTU-month", 312.00, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("aoai_ptu", "regional", "reservation_1m", "PTU-month", 326.00, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("aoai_ptu", "global", "reservation_1y", "PTU-year", 2652.00, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("aoai_ptu", "data_zone", "reservation_1y", "PTU-year", 3180.00, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("aoai_ptu", "regional", "reservation_1y", "PTU-year", 3324.00, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("aoai_batch", "global", "discount", "fraction", 0.50, "global",
     "Microsoft Learn, Global Batch: 50% less than Global Standard, 24-hour target", True, PRICE_AS_OF),
    ("ai_search", "serverless", "compute", "CU-hour", 0.2712, "eastus", REPORTED, False, PRICE_AS_OF),
    ("ai_search", "serverless", "storage", "GB-month", 0.246, "eastus", REPORTED, False, PRICE_AS_OF),
    ("ai_search", "basic", "search_unit", "SU-month", 73.73, "eastus", REPORTED, False, PRICE_AS_OF),
    ("ai_search", "s1", "search_unit", "SU-month", 245.28, "eastus", REPORTED, False, PRICE_AS_OF),
    # Australia East, Azure Retail Prices API, checked 2026-12-24 (hourly rate x 730 hours).
    ("ai_search", "serverless", "compute", "CU-hour", 0.287619, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("ai_search", "serverless", "storage", "GB-month", 0.289, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("ai_search", "basic", "search_unit", "SU-month", 97.09, "australiaeast", RETAIL + " ($0.133/hour)", True,
     VERIFIED_ON),
    ("ai_search", "s1", "search_unit", "SU-month", 324.12, "australiaeast", RETAIL + " ($0.444/hour)", True,
     VERIFIED_ON),
    ("vision", "multimodal", "vectorize_image", "1K images", 0.10, "australiaeast", RETAIL + " (Azure Vision)",
     True, VERIFIED_ON),
    ("vision", "multimodal", "vectorize_text", "1K requests", 0.014, "australiaeast", RETAIL + " (Azure Vision)",
     True, VERIFIED_ON),
    ("fx", "usd", "aud", "AUD per USD", 1.5068, "global",
     "implied by Azure Retail Prices rows listed in both USD and AUD (e.g. D4as v7 $0.291 / A$0.4385)", True,
     VERIFIED_ON),
    ("redis", "managed", "node", "node-hour", None, "", "fill from the Azure pricing calculator", False,
     PRICE_AS_OF),
    ("log_analytics", "analytics", "ingestion", "GB", 3.34, "australiaeast", RETAIL + " (above the free allowance)",
     True, VERIFIED_ON),
    ("log_analytics", "analytics", "free", "GB-month", 5.0, "australiaeast", RETAIL + " (first 5 GB at $0)", True,
     VERIFIED_ON),
    ("log_analytics", "analytics", "retention", "GB-month", 0.15, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("container_apps", "consumption", "vcpu_active", "vCPU-second", 0.000034, "australiaeast", RETAIL, True,
     VERIFIED_ON),
    ("container_apps", "consumption", "vcpu_idle", "vCPU-second", 0.000004, "australiaeast", RETAIL, True,
     VERIFIED_ON),
    ("container_apps", "consumption", "memory", "GiB-second", 0.000004, "australiaeast", RETAIL + " (active and idle)",
     True, VERIFIED_ON),
    ("private_link", "standard", "endpoint", "endpoint-hour", 0.01, "global",
     "Azure Retail Prices API (region-neutral)", True, VERIFIED_ON),
    ("private_link", "standard", "data_processed", "GB", 0.01, "global",
     "Azure Retail Prices API (region-neutral; first 1 PB, each direction)", True, VERIFIED_ON),
    ("dns", "private", "zone", "zone-month", 0.50, "global", "Azure Retail Prices API (first 25 zones)", True,
     VERIFIED_ON),
    ("document_intelligence", "s0", "layout", "1K pages", 10.0, "australiaeast", RETAIL, True, VERIFIED_ON),
    ("document_intelligence", "s0", "read", "1K pages", 1.5, "australiaeast", RETAIL + " (first 1M pages)", True,
     VERIFIED_ON),
    ("blob", "hot_lrs", "stored", "GB-month", 0.02, "australiaeast", RETAIL + " (first 50 TB)", True, VERIFIED_ON),
    ("log_analytics", "analytics", "ingestion", "GB", None, "", "fill from the Azure pricing calculator", False,
     PRICE_AS_OF),
    ("log_analytics", "basic", "ingestion", "GB", None, "", "fill from the Azure pricing calculator", False,
     PRICE_AS_OF),
    ("embeddings", "text-embedding-3-small", "tokens", "1M tokens", 0.022, "australiaeast",
     RETAIL + " (regional meter)", True, VERIFIED_ON),
    # Voice agents (voice_call_cost), checked 2026-12-24. Phone lines come from a carrier: Azure Communication
    # Services stopped taking new customers for phone numbers on 2026-10-23 (retires 2028-09-30).
    ("phone", "twilio_us_local", "inbound", "minute", 0.0085, "us", TWILIO_US, True, VERIFIED_ON),
    ("phone", "twilio_us_local", "number", "number-month", 1.15, "us", TWILIO_US, True, VERIFIED_ON),
    ("phone", "twilio_us_toll_free", "inbound", "minute", 0.0220, "us", TWILIO_US, True, VERIFIED_ON),
    ("phone", "twilio_us_toll_free", "number", "number-month", 2.15, "us", TWILIO_US, True, VERIFIED_ON),
    ("phone", "twilio_au_local", "inbound", "minute", 0.0100, "au", TWILIO_AU, True, VERIFIED_ON),
    ("phone", "twilio_au_local", "number", "number-month", 3.00, "au", TWILIO_AU, True, VERIFIED_ON),
    ("phone", "twilio_au_mobile", "inbound", "minute", 0.0100, "au", TWILIO_AU, True, VERIFIED_ON),
    ("phone", "twilio_au_mobile", "number", "number-month", 8.25, "au", TWILIO_AU, True, VERIFIED_ON),
    ("phone", "twilio_au_toll_free", "inbound", "minute", 0.0500, "au", TWILIO_AU, True, VERIFIED_ON),
    ("phone", "twilio_au_toll_free", "number", "number-month", 20.00, "au", TWILIO_AU, True, VERIFIED_ON),
    ("phone", "twilio", "media_streams", "minute", 0.0044, "global", TWILIO_US + "; same on the AU page", True,
     VERIFIED_ON),
    ("voice_live", "standard", "text_input", "1M tokens", 0.66, "eastus2", RETAIL_US2, True, VERIFIED_ON),
    ("voice_live", "standard", "text_cached", "1M tokens", 0.10, "eastus2", RETAIL_US2, True, VERIFIED_ON),
    ("voice_live", "standard", "text_output", "1M tokens", 2.64, "eastus2", RETAIL_US2, True, VERIFIED_ON),
    ("voice_live", "standard", "speech_audio_input", "1M tokens", 15.00, "eastus2", RETAIL_US2, True, VERIFIED_ON),
    ("voice_live", "standard", "speech_audio_output", "1M tokens", 26.00, "eastus2", RETAIL_US2, True, VERIFIED_ON),
    ("voice_live", "lite", "text_input", "1M tokens", 0.11, "eastus2", RETAIL_US2, True, VERIFIED_ON),
    ("voice_live", "lite", "text_cached", "1M tokens", 0.04, "eastus2", RETAIL_US2, True, VERIFIED_ON),
    ("voice_live", "lite", "text_output", "1M tokens", 0.44, "eastus2", RETAIL_US2, True, VERIFIED_ON),
    ("voice_live", "lite", "speech_audio_input", "1M tokens", 15.00, "eastus2", RETAIL_US2, True, VERIFIED_ON),
    ("voice_live", "lite", "speech_audio_output", "1M tokens", 25.00, "eastus2", RETAIL_US2, True, VERIFIED_ON),
    ("speech", "s1", "speech_to_text", "audio-hour", 1.00, "eastus", RETAIL_US, True, VERIFIED_ON),
    ("speech", "s1", "neural_tts", "1M characters", 15.00, "eastus", RETAIL_US, True, VERIFIED_ON),
    ("speech", "commit_2k", "monthly", "month (2,000 audio-hours)", 1600.00, "eastus", RETAIL_US, True, VERIFIED_ON),
    ("speech", "commit_2k", "overage", "audio-hour", 0.80, "eastus", RETAIL_US, True, VERIFIED_ON),
    ("speech", "commit_10k", "monthly", "month (10,000 audio-hours)", 6500.00, "eastus", RETAIL_US, True,
     VERIFIED_ON),
    ("speech", "commit_10k", "overage", "audio-hour", 0.65, "eastus", RETAIL_US, True, VERIFIED_ON),
    ("speech", "commit_50k", "monthly", "month (50,000 audio-hours)", 25000.00, "eastus", RETAIL_US, True,
     VERIFIED_ON),
    ("speech", "commit_50k", "overage", "audio-hour", 0.50, "eastus", RETAIL_US, True, VERIFIED_ON),
    # Australia East: the same list prices as US East / US East 2, checked 2026-12-24.
    ("voice_live", "standard", "text_input", "1M tokens", 0.66, "australiaeast", RETAIL_VL, True, VERIFIED_ON),
    ("voice_live", "standard", "text_cached", "1M tokens", 0.10, "australiaeast", RETAIL_VL, True, VERIFIED_ON),
    ("voice_live", "standard", "text_output", "1M tokens", 2.64, "australiaeast", RETAIL_VL, True, VERIFIED_ON),
    ("voice_live", "standard", "speech_audio_input", "1M tokens", 15.00, "australiaeast", RETAIL_VL, True,
     VERIFIED_ON),
    ("voice_live", "standard", "speech_audio_output", "1M tokens", 26.00, "australiaeast", RETAIL_VL, True,
     VERIFIED_ON),
    ("voice_live", "lite", "text_input", "1M tokens", 0.11, "australiaeast", RETAIL_VL, True, VERIFIED_ON),
    ("voice_live", "lite", "text_cached", "1M tokens", 0.04, "australiaeast", RETAIL_VL, True, VERIFIED_ON),
    ("voice_live", "lite", "text_output", "1M tokens", 0.44, "australiaeast", RETAIL_VL, True, VERIFIED_ON),
    ("voice_live", "lite", "speech_audio_input", "1M tokens", 15.00, "australiaeast", RETAIL_VL, True, VERIFIED_ON),
    ("voice_live", "lite", "speech_audio_output", "1M tokens", 25.00, "australiaeast", RETAIL_VL, True,
     VERIFIED_ON),
    ("speech", "s1", "speech_to_text", "audio-hour", 1.00, "australiaeast", RETAIL_SP, True, VERIFIED_ON),
    ("speech", "s1", "neural_tts", "1M characters", 15.00, "australiaeast", RETAIL_SP, True, VERIFIED_ON),
    ("speech", "commit_2k", "monthly", "month (2,000 audio-hours)", 1600.00, "australiaeast", RETAIL_SP, True,
     VERIFIED_ON),
    ("speech", "commit_2k", "overage", "audio-hour", 0.80, "australiaeast", RETAIL_SP, True, VERIFIED_ON),
    ("speech", "commit_10k", "monthly", "month (10,000 audio-hours)", 6500.00, "australiaeast", RETAIL_SP, True,
     VERIFIED_ON),
    ("speech", "commit_10k", "overage", "audio-hour", 0.65, "australiaeast", RETAIL_SP, True, VERIFIED_ON),
    ("speech", "commit_50k", "monthly", "month (50,000 audio-hours)", 25000.00, "australiaeast", RETAIL_SP, True,
     VERIFIED_ON),
    ("speech", "commit_50k", "overage", "audio-hour", 0.50, "australiaeast", RETAIL_SP, True, VERIFIED_ON),
]  # fmt: skip


def hourly_factor(ts: datetime) -> float:
    """Business-hours shape with quiet weekends."""
    base = 1.0 if 8 <= ts.hour < 18 else 0.25
    return base * (0.35 if ts.weekday() >= 5 else 1.0)


def main() -> None:
    # Seeded pseudo-random numbers for synthetic test data; not used for security.
    rng = random.Random(SEED)  # noqa: S311  # nosec B311
    DATA.mkdir(exist_ok=True)
    rate = {(m, d): (pi, pc, pw, po) for m, d, _tier, pi, pc, pw, po in RATE_CARD}

    requests, billing = [], []
    for day_i in range(DAYS):
        day = START + timedelta(days=day_i)
        daily_cost = {}
        for app, team, model, dtype, res, rph, tin, tout, cached, repeat in APPS:
            for hour in range(24):
                ts = datetime(day.year, day.month, day.day, hour)
                n = max(0, int(rph * hourly_factor(ts) * rng.uniform(0.85, 1.15)))
                if app == ANOMALY_APP and day == ANOMALY_DAY:
                    n *= 5  # seeded spike
                if n == 0:
                    continue
                t_in = int(n * tin * rng.uniform(0.9, 1.1))
                t_out = int(n * tout * rng.uniform(0.9, 1.1))
                t_cached = int(t_in * cached)
                t_write = int(t_in * CACHE_WRITE_SHARE) if cached else 0
                requests.append(
                    {
                        "ts": ts.isoformat(),
                        "application": app,
                        "team": team,
                        "model": model,
                        "deployment_type": dtype,
                        "resource_id": res,
                        "requests": n,
                        "input_tokens": t_in,
                        "output_tokens": t_out,
                        "cached_input_tokens": t_cached,
                        "cache_write_tokens": t_write,
                        "prompt_hash_repeat_share": 0.95 if repeat else round(rng.uniform(0.0, 0.2), 2),
                        "fallback_to_shared": 0,
                        "latency_ms": int(rng.uniform(400, 2500)),
                    }
                )
                pi, pc, pw, po = rate[(model, dtype)]
                cost = ((t_in - t_cached - t_write) * pi + t_cached * pc + t_write * pw + t_out * po) / 1e6
                daily_cost[(res, app, team, dtype)] = daily_cost.get((res, app, team, dtype), 0.0) + cost

        for (res, app, team, dtype), cost in daily_cost.items():
            if dtype == "provisioned":
                cost = PTU_HOURLY_COST * 24
            billing.append(focus_row(day, res, cost, {"app": app, "team": team}, *AOAI))
        billing.append(focus_row(day, UNTAGGED[0], UNTAGGED[1] * rng.uniform(0.9, 1.1), {}, AOAI[0], "", AOAI[2]))
        name, daily, service, category, rtype = AI_SEARCH
        billing.append(
            focus_row(day, name, daily, {"app": "triage-assistant", "team": "clinical-ops"}, service, category, rtype)
        )
        name, daily, service, category, rtype = NON_AI_VM
        billing.append(focus_row(day, name, daily, {}, service, category, rtype))

    pd.DataFrame(requests).to_csv(DATA / "llm_requests.csv", index=False)
    pd.DataFrame(billing).to_csv(DATA / "focus_billing.csv", index=False)
    pd.DataFrame(
        RATE_CARD,
        columns=[
            "model",
            "deployment_type",
            "tier",
            "price_input_per_1m",
            "price_cached_per_1m",
            "price_cache_write_per_1m",
            "price_output_per_1m",
        ],
    ).to_csv(DATA / "rate_card.csv", index=False)
    pd.DataFrame(
        [
            {"tag_app": a, "team": t, "application": a, "cost_centre": f"CC-{i + 100}"}
            for i, (a, t, *_rest) in enumerate(APPS)
        ]
    ).to_csv(DATA / "allocation_map.csv", index=False)
    pd.DataFrame(
        [{"resource_id": "aoai-prod/search-ptu", "capacity_tokens_per_hour": PTU_CAPACITY_TOKENS_PER_HOUR}]
    ).to_csv(DATA / "capacity.csv", index=False)
    pd.DataFrame(MODEL_CATALOG, columns=CATALOG_COLUMNS).to_csv(DATA / "model_catalog.csv", index=False)
    pd.DataFrame(APP_REQUIREMENTS, columns=APP_REQUIREMENT_COLUMNS).to_csv(DATA / "app_requirements.csv", index=False)
    pd.DataFrame(MODEL_DEPLOYMENTS, columns=DEPLOYMENT_COLUMNS).to_csv(DATA / "model_deployments.csv", index=False)
    pd.DataFrame(PTU_SPECS, columns=PTU_SPEC_COLUMNS).to_csv(DATA / "ptu_specs.csv", index=False)
    pd.DataFrame(MODEL_LIFECYCLE, columns=LIFECYCLE_COLUMNS).to_csv(DATA / "model_lifecycle.csv", index=False)
    pd.DataFrame(MODEL_EVALS, columns=["application", "model", "eval_set", "cases", "pass_rate", "eval_date"]).to_csv(
        DATA / "model_evals.csv", index=False
    )
    pd.DataFrame(BUDGETS, columns=["scope_type", "scope", "month", "amount", "alert_pcts"]).to_csv(
        DATA / "budgets.csv", index=False
    )
    pd.DataFrame(SERVICE_PRICES, columns=SERVICE_PRICE_COLUMNS).to_csv(DATA / "service_prices.csv", index=False)
    print(f"wrote {len(requests)} request rows and {len(billing)} billing rows to {DATA}")


def focus_row(
    day: date, resource: str, cost: float, tags: dict, service: str, category: str, resource_type: str
) -> dict:
    """A subset of FOCUS columns, named as in the FOCUS spec."""
    return {
        "ChargePeriodStart": f"{day.isoformat()}T00:00:00Z",
        "ChargePeriodEnd": f"{(day + timedelta(days=1)).isoformat()}T00:00:00Z",
        "ServiceName": service,
        "ServiceCategory": category,
        "x_ResourceType": resource_type,
        "ResourceId": resource,
        "BilledCost": round(cost, 4),
        "EffectiveCost": round(cost, 4),
        "BillingCurrency": CURRENCY,
        "ChargeCategory": "Usage",
        "Tags": json.dumps(tags),
    }


if __name__ == "__main__":
    main()
