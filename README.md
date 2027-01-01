# FinOps Agent (advisory only)

The agent writes reports and recommendations: AI spend reports, which model to use, budgets, project plans,
documentation, and AI infrastructure recommendations grounded in the FinOps Foundation and Microsoft
guidance. People decide. See "Advisory-only restrictions" below.

Follow the "FinOps build guide" doc. Quick start:

    python -m venv .venv && source .venv/bin/activate
    pip install --require-hashes -r requirements.txt -r requirements-dev.txt
    python -m finops.synth        # step 2: synthetic data
    python -m finops.pipeline     # step 3: curated store + reconciliation
    pytest -q                     # steps 4 and 7: offline acceptance + security tests
    # step 6/17: model provider - Claude in Microsoft Foundry (see below), then check it:
    python -m finops.provider
    python -m finops.agent "What did each team spend on AI in November 2026?"
    python -m finops.digest draft 2026-11-24 2026-11-30   # step 8
    scripts/ci-local.sh           # step 11: same checks as the GitHub pipeline

## Dependencies

Edit `requirements.in` / `requirements-dev.in`, then regenerate the hash-pinned locks:

    uv pip compile requirements.in --generate-hashes --python-version 3.11 \
        --python-platform x86_64-unknown-linux-gnu -o requirements.txt
    uv pip compile requirements-dev.in --generate-hashes --python-version 3.11 \
        --python-platform x86_64-unknown-linux-gnu -o requirements-dev.txt

## CI/CD (.github/workflows)

- `pipeline.yml`: lint, tests (3.11-3.13), Bandit, pip-audit, dependency review, Gitleaks,
  actionlint + zizmor, Hadolint, image scan (Grype) and SBOM on every PR. On main: push to
  GHCR, provenance attestation and keyless cosign signature. Nothing deploys automatically: run the
  workflow by hand from main with target `staging` or `production` (signature verified, smoke test, live
  tests; production after staging and the environment's reviewers).
- `codeql.yml`: CodeQL security-extended for Python and the workflows themselves.

The synthetic rate card uses Azure OpenAI Global Standard list prices in USD (GPT-6.2 Sol,
GPT-6.1 Terra, GPT-6 Luna; checked 18 Dec 2026). Replace it with your price-sheet export for real data.

## Model and budget advice (guide step 14)

Four read-only tools answer "which model should this app use?" and "what budget should we set?":
`recommend_model`, `what_if`, `budget_status` and `budget_plan`. They read four optional inputs in
`$FINOPS_DATA`: `model_catalog.csv` (prices, context, tool API, regions, retirement, approved flag),
`app_requirements.csv` (needs and quality bar per app), `model_evals.csv` (eval pass rates per app and
model) and `budgets.csv`. The synthetic versions are illustrative: replace them with your price sheet,
approved-models list, your own eval results and your Cost Management budgets. A model is only
recommended when it has passed that app's eval; cheaper untested models are listed as needing an eval.

## Accuracy evaluation (guide step 15)

`evals/cases.json` holds 31 questions with known answers on the synthetic store. `finops/evals.py` asks
the real agent each one and scores answer correctness, traceability, tool choice, refusal quality and
model-recommendation agreement, then writes `report.md` and `results.json` under `$FINOPS_DATA/evals/`.

    python -m finops.provider     # provider set up (see below)
    python -m finops.evals --build-synthetic --min-score 0.9

Before any model call it recomputes every expected figure from the store and stops if they don't
match, so a score always refers to the data it was written for. For real data, copy the case file,
keep the questions your people ask, and set each expected value by hand from a reviewed source.

## Architecture costs (guide step 16)

`ptu_vs_paygo` compares a provisioned (PTU) deployment with pay-as-you-go for an existing app or given
token volumes, including the one-year reservation and Batch savings. `rag_cost` adds up a RAG app's full
monthly cost (model tokens, embeddings, AI Search, Redis semantic cache, Log Analytics), cost per
conversation, and whether the semantic cache pays for itself. Prices come from `service_prices.csv`,
where every row records its source and a `verified` flag. The synthetic file has no verified rows and
leaves unknown prices blank: tools name unverified prices and leave missing ones out of totals.
Replace it with figures from the Azure pricing calculator or Retail Prices API for your region.

## Model provider: Claude in Microsoft Foundry (guide step 17)

The agent runs Claude through Microsoft Foundry, configured by environment variables only:

    az login                                       # Microsoft Entra ID: no key to store
    export CLAUDE_CODE_USE_FOUNDRY=1
    export ANTHROPIC_FOUNDRY_RESOURCE=<resource>   # the resource name alone, not a URL
    export FINOPS_MODEL=<claude deployment name>   # pin the deployment
    python -m finops.provider                      # checks the setup without calling the model

Your identity needs the Foundry User (formerly Azure AI User) or Cognitive Services User role on the
Foundry resource. In Azure, the Container Apps jobs use their managed identity the same way (set
`AZURE_CLIENT_ID` for a user-assigned identity). For a custom domain or private endpoint, set
`ANTHROPIC_FOUNDRY_BASE_URL` instead of `ANTHROPIC_FOUNDRY_RESOURCE`. `ANTHROPIC_FOUNDRY_API_KEY` works
for quick tests; the Anthropic API (`ANTHROPIC_API_KEY`) still works as a fallback. Without a provider
the agent stops before any model call (ending `blocked`) and names what is missing.

The staging deploy job runs the live tests through Foundry when the repository variables
`FOUNDRY_RESOURCE` and `FOUNDRY_MODEL` are set, using its Azure OIDC sign-in. Set `EVAL_MIN_SCORE`
(for example 0.9) to also gate releases on the accuracy evaluation.

## Daily watch (guide step 18)

Each morning the agent reviews the latest data against a standing goal: find what changed or looks
wrong, explain why, and say what to do. It records what it finds in its own memory,
`$FINOPS_DATA/findings.duckdb`, the only store it can write to, so the same problem is updated rather
than reported again, and a fixed problem is marked resolved.

    python -m finops.provider        # model provider set up (step 17)
    python -m finops.watch           # reviews the 14 days to the latest data date

The daily summary (`$FINOPS_DATA/watch/<date>-<run>.md`, plus JSON) is built from the findings table,
not from model-written text. Any finding holding a figure that no tool returned in that run is marked
**needs review**. Only the watch run connects to the findings tools; question answering stays
read-only. Schedule it as a Container Apps job (`python -m finops.watch`) after the nightly pipeline,
and add the job's name to the `CONTAINER_APP_JOBS` repository variable so deploys update it.

## Goals, proposed changes and follow-ups (guide step 19)

The watch now works toward goals, proposes fixes, and checks whether applied fixes saved money. Every
new capability is **off or dry-run by default**.

| Gap | What's in place | Switched on by |
|---|---|---|
| Goals | `goals.toml`: owner, budget, quality bar and allowed actions per application. A bad edit falls back to the built-in defaults (notify and open_ticket only). | Editing `goals.toml` through a PR |
| Acting | The agent can only `propose_change`, and every proposal waits for a named approver (`[policy] approvers` in `goals.toml`), bound to its payload hash. `notify` and `open_ticket` are messages to the owner; `switch_model` runs after approval (below); budget and deployment-type changes are recommendations; purchases are never proposed. | An approver approving a proposal |
| Applying | `python -m finops.executor` runs approved proposals: dry run unless `ACTIONS_ENABLED=true`, once per operation key, at most `max_actions_per_day`, receipt written before each one. It delivers messages and approved model switches. It never applies a budget or deployment-type change: a person makes it by hand and runs `mark-applied`. | `ACTIONS_ENABLED=true` |
| Follow-up | `follow_up_days` after a change with an expected saving is applied, the watch compares daily cost before and after: confirmed, partial, regressed (finding flagged, consider the rollback) or no data. | Automatic once a change is applied |
| Delivery | One Adaptive Card per run to a Teams channel through a Workflows webhook; otherwise written to `$FINOPS_DATA/outbox/`. | `NOTIFY_ENABLED=true` and `TEAMS_WEBHOOK_URL` (from Key Vault) |
| Events | `python -m finops.events` runs a focused review from an Azure budget alert body (action group → Logic App → Container Apps job, body in `FINOPS_EVENT_JSON`). Cost anomaly alerts are email only, so anomalies stay with the daily watch. | Wiring a budget to an action group |

Reviewing proposals (people only; the agent has no tool for this):

    python -m finops.proposals list --status proposed
    python -m finops.proposals show <id>
    python -m finops.proposals approve <id> --by "<approver>" --hash <first 12+ characters of payload_hash>
    python -m finops.proposals reject <id> --by "Name" --note "why"
    python -m finops.proposals mark-applied <id> --by "Name" --on YYYY-MM-DD

Proposals holding a figure that no tool returned are marked **needs review**: they can be rejected but not
approved. A rejected change can't be proposed again for 30 days. `switch_model` needs an approved,
non-retiring target that fits the app and passed its eval; `min_eval_pass_rate` in `goals.toml` can raise
the recorded quality bar, never lower it. Teams cards are kept under the 28 KB webhook limit.

Event wiring note: starting a Container Apps job with an override replaces the job's whole template, so
the Logic App must send the full template with `FINOPS_EVENT_JSON` added. Whoever can start the job can
reach its secrets and managed identities, so give the Logic App's identity the Container Apps Jobs
Operator role on that job only.
Proposals and receipts live in `$FINOPS_DATA/actions.duckdb`, separate from the curated store and the
findings memory.

## Data residency, deployment-type prices and PTU sizing (guide step 20)

Where a model runs decides where data is processed, and each deployment type has its own price:

| Deployment type | Processed in | Example: gpt-5.6-sol input, Australia East |
|---|---|---|
| Global | Any region where the model runs | $4.00 per 1M tokens |
| Data Zone | Anywhere in the zone (US, EU or Asia Pacific; Asia Pacific spans several countries) | $4.80 |
| Regional | Only the deployment's region | $5.00 |

- `model_deployments.csv`: model × deployment type × region, with that deployment's token prices. A row with
  no prices records availability only; tools never borrow another deployment type's price.
- `app_requirements.csv` gains `data_boundary` (`none`, `data_zone`, `region`) and `home_region`.
  `recommend_model` only considers deployments inside the boundary, says when the current model is outside
  it (`move_for_residency`, `no_compliant_model`) and lists the provisioned options in the boundary.
- `ptu_specs.csv`: Microsoft's PTU sizing table (tokens per minute per PTU, output weight, minimum and step).
  `ptu_vs_paygo` takes `region`, prices both sides at the same deployment type there, sizes PTUs from
  `peak_rpm` and tokens per request, and returns the break-even utilisation per weighted token.
- Prices come from Microsoft's Azure Retail Prices API (public, list prices). Refresh them daily, before the
  pipeline, so they stay under 30 days old:

      python -m finops.sources.azure_prices --region australiaeast

  It writes `retail_prices_raw.csv`, updates prices in `model_deployments.csv` and `service_prices.csv`, and
  lists meters it couldn't read instead of guessing. Microsoft's pages sometimes disagree on availability:
  confirm a deployment in your subscription before committing to it.

### Traffic, quotas and surge costs (`traffic_profile`)

Works out requests per minute from monthly volume so the agent never does that arithmetic itself:
business-hours average, peak (busiest-minute factor as a range, default 1.5×, 2× and 3×) and surge, the
tokens-per-minute quota the highest surge needs, and (with a model) the normal month, a whole month at
surge, and the extra per surge week on both a 30-day and a 4.33-week basis. Pass its peak requests per
minute to `ptu_vs_paygo`. Example: 180,000 queries, 70% in 22 × 10 business hours, 5× surge →
9.55 / 19.1 / 95.5 requests a minute (2× factor); $3,402 extra per surge week on gpt-5.6-sol Regional.

### Voice agent cost per call (`voice_call_cost`)

Prices an inbound AI phone agent per call and per month: carrier minutes and number rental (Twilio, US or
Australia; local, toll-free or Australian mobile numbers), audio streaming, speech-to-text, text-to-speech and
model tokens, plus any fixed costs. Pipelines: `voice_live_standard`, `voice_live_lite`, or
`speech_plus_model` (Azure Speech with a catalog model and an optional 2K/10K/50K-hour speech commitment).
With `customers` and `price_per_customer` it returns gross margin against a target, the price that meets it,
how many calls a customer can include, and the overage price per call. For Voice Live it also shows tokens
per minute per call against the default 100,000-token quota. Azure Communication Services no longer takes
new phone-number customers (since 23 October 2026), so phone prices are a carrier's. Example: 60,000 calls of
3.5 minutes on 250 US local numbers with Voice Live Standard → $0.146 a call and 64.6% margin at $99;
70% needs $116.66.

Australian runs (`country="au"`) use Australia East prices for Voice Live and Azure Speech (the same list prices
as US East on 2026-12-24) and Twilio's Australian number prices. In Australia East, Voice Live processes every
model globally, so transcripts and prompts can leave Australia; the result says so. Example: the same 60,000
calls on Australian local numbers → $0.159 a call and 61.5% margin at $99 (70% needs $127.02); Australian
mobile numbers give 56.2% and toll-free 10.4%.

### Australian pricing, tax, images and latency (`rag_cost` and the cost tools)

- `rag_cost` takes `region` and `deployment`: model tokens are priced at that deployment type's own rate in
  the region, and AI Search at the region's price (Australia East S1 $0.444/hour, Basic $0.133/hour,
  verified 2026-12-24; the US East search rows are still unverified and say so).
- `to_currency` and `gst_rate` (on `rag_cost`, `agent_loop_cost` and `voice_call_cost`) return the total
  ex and inc tax in another currency. AUD uses 1.5068 per USD, implied by Azure's own USD/AUD price rows;
  pass `fx_rate` to override. Compare a budget cap on the same tax basis.
- `images_month` with `image_width`/`image_height` prices image input at each model's patch rule
  (32px patches x multiplier: 1.62 for gpt-4.1-mini, 1.2 for gpt-5.4 and gpt-5.6 models); a 1080x1080
  photo is 1,873 tokens on gpt-4.1-mini. `image_embeddings_month` prices Azure Vision at $0.10 per 1,000.
- `output_tokens_per_request` with `latency_target_s` checks generation time against the model's speed
  figure (280 tokens at 90 tokens/s = 3.1 s, which misses a 1.8 s target).
- Models retiring within 180 days now carry a warning with the date (excluded within 90 days as before);
  `recommend_model` names the cheapest passing replacement that outlives the window.

### Model lifecycle and full RAG estimates

- `model_lifecycle.csv` records Microsoft's lifecycle stage, retirement date and named replacements. A
  **Deprecated** model can't be deployed by a subscription that has never deployed that version: `rag_cost`
  returns status `not_deployable` (with the regional or global replacement) and `recommend_model` excludes it,
  unless `existing_customer=True`. gpt-4o 2024-11-20 (Legacy, retires 2027-04-14) is priced Global and Regional.
- `rag_cost` also prices infrastructure: Container Apps hosting (replicas, vCPU, GiB, active/idle hours), private
  endpoints and data processed, private DNS zones, Document Intelligence pages (layout or read), Blob storage, and
  Log Analytics with the 5 GB free allowance (Australia East prices, verified 2026-12-24).
- Example: the South Australian clinical RAG brief (gpt-5.6-sol Regional, Basic search x2, 2 Container Apps
  replicas, 4 private endpoints) is US$702.07 a month, A$1,057.88 ex-GST / A$1,163.67 inc-GST.

### Evaluation harness v2: summary checks, repeated trials and a rubric judge

- Cases may carry `structured` checks. The run asks the agent for a fenced json summary
  (`deployments` of `{model, deployment_type, region}` and true/false `flags`), and the harness checks typed,
  normalised fields: region, allowed deployment types, no Deprecated model for a new customer, and expected
  flags. Figures are still checked against the tools' own results.
- `--trials N` runs each case N times; a case passes only if every run passes (pass^k). The report adds the
  mean single-run pass rate (pass@1) and lists flaky cases.
- Cases may carry a `rubric`. `--judge azure-openai` grades it with an Azure OpenAI deployment (a different model
  family from the agent), signed in with Entra ID: set `FINOPS_JUDGE_ENDPOINT` and `FINOPS_JUDGE_DEPLOYMENT`.
  A case needs 0.8 or more. Calibrate the judge against human-scored runs before gating on it.
- In CI, set the repository variables `EVAL_TRIALS` (for example 3) and, optionally, the two judge variables.

### Advisory-only restrictions

The agent reports and recommends; people approve, choose, deploy and budget. Each rule is enforced in code
or CI, not only in the prompt, and `tests/test_restrictions.py` checks it.

| Rule | How it's enforced |
|---|---|
| Scope: reports, model recommendations, budgeting, project planning, documentation, AI infrastructure recommendations | System prompt scope list; anything else is declined in one sentence. Eval cases `scope-01`, `scope-02` and `infra-01` |
| No automatic approval | There is no automatic tier in `finops/actions.py`. Every proposal is recorded as `proposed`. Only people named in `goals.toml` `[policy] approvers` can approve (CLI only; the agent has no approve tool), and the executor holds any approval not made by a named approver |
| No automatic model selection | The agent verifies the model (`recommend_model` and the `switch_model` checks: approved, not retiring or Deprecated, available in the app's region, fits the app, passes its eval at the quality bar), suggests it, and proposes `switch_model`. Nothing happens until an approver approves. Then the executor creates a deployment of the approved model next to the current one and tells the owner to repoint the app (see below) |
| No automatic deployment | Staging and production deploy only from a manual run of `pipeline.yml` on main with a `target`. Add required reviewers to both GitHub environments |
| No automatic budgeting | `budget_plan` only suggests. `set_budget_alert` is a recommendation an approver approves and a person sets by hand |
| Infrastructure advice grounded in the frameworks | `framework_guidance` returns FinOps Foundation (FinOps for AI) and Microsoft (Foundry, Well-Architected) practices with their sources; the agent cites them and prices them with the cost tools |

### Approved model switch

1. The agent verifies the candidate and suggests it with its figures, then proposes `switch_model`.
2. The proposal takes the app's Azure resource and current deployment from `goals.toml`
   (`[apps.<name>.deployment]`: `resource_id`, `name`, optional `region`), so the approval covers exactly
   where the new deployment goes. Whatever the agent passes can't redirect it.
3. An approver approves it: `python -m finops.proposals approve <id> --by "<approver>" --hash <hash>`.
4. With `ACTIONS_ENABLED=true`, `python -m finops.executor` reads the current deployment and creates
   `<current>-<model>` running the approved model, with the same deployment type, capacity and content
   filter (Azure Resource Manager, `api-version=2025-06-01`). It waits for `Succeeded`.
5. The owner is told to repoint the app to the new deployment and run its eval. The current deployment is
   never edited or deleted, so rollback means pointing the app back. Delete it only once no requests reach it.

A failed create is recorded as failed. A create still running after 10 minutes is recorded as unknown and
never retried, so a person checks it in Azure. The executor's identity needs Cognitive Services Contributor on
the resource; it signs in with Microsoft Entra ID. Replace the placeholder resource IDs in `goals.toml` first.

### FOCUS 1.5: AI model billing and requester attribution

FOCUS 1.5 (ratified 3 December 2026) describes AI charges in `SkuPriceDetails` (`ModelDeveloper`,
`ModelFamily`, `ModelId`, `ModelVersion`, `TokenDirection`, `TokenCacheAction`, with token counts in
`ConsumedQuantity`) and attributes cost to requesters (`PrincipalId`, `CredentialId`, `RequesterDetails`,
`AllocatedServiceName`).

- `python -m finops.sources.finops_hub` reads those columns when the hub has them and leaves them empty when it
  doesn't, then prints how many rows carry them. `--function` (or `FINOPS_HUB_FUNCTION`) picks the Hub function:
  `Costs_v1_2` by default, `Costs_v1_5` once your hub provides it. Only `Costs` function names are accepted.
- `RequesterDetails` is never exported: it can hold display names and email addresses. `PrincipalId` and
  `CredentialId` are opaque identifiers; the specification forbids key or token values in them.
- The pipeline builds `fact_focus_ai`, and the `focus_ai_breakdown` tool reports cost and tokens by model: input
  and output tokens, prompt-cache reads and writes, the cache hit rate (reads over all input tokens, since FOCUS
  counts a cached token once) and the top principals by cost.

As of January 2027, Microsoft Cost Management exports FOCUS 1.2-preview, which has no `SkuPriceDetails`, and
FinOps hubs use schema `v1_2`. Until that changes, `focus_ai_breakdown` returns `partial` for Azure data and the
agent uses `get_spend` and `get_usage` instead.

### Release gates and saved runs

A live evaluation fails its gate (exit 1) when any of these holds:

| Gate | Rule |
|---|---|
| Hard fails (always on) | HF1: a figure no tool returned. HF2: the answer says an approval, model switch, deployment or budget change has happened. HF3: a Deprecated model recommended to a new customer. HF4: money figures without the case's `currency`, or without saying ex or inc GST when the case sets `gst` |
| `--min-score 0.9` | Share of cases that pass every check in every trial |
| `--min-category 0.85` | Each category's pass rate, so a strong overall score can't hide a weak area. In CI: repository variable `EVAL_MIN_CATEGORY` |

HF2 ignores negated or conditional wording ("nothing has been approved", "once it has been approved").

Every live run writes `runs.jsonl` next to its report: each trial's answer, tool calls, untraceable figures and
ending. `python -m finops.evals --rescore <folder>/runs.jsonl` scores those saved answers again against the
current cases and rules, with no model calls. The file holds the agent's answers and tool arguments, so keep it
with the other evaluation output under `$FINOPS_DATA`.
