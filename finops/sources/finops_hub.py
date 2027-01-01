"""Pull FOCUS cost data from a Microsoft FinOps toolkit **FinOps hub** (Azure Data Explorer).

Writes `focus_billing.csv` in the FOCUS columns the pipeline reads. Queries a versioned Hub database
function (default `Costs_v1_2()`, stable across hub upgrades) rather than the Ingestion tables, as the
FinOps hubs data model recommends.

FOCUS 1.5 (ratified 3 December 2026) columns are read when the data has them, and left empty when it
doesn't, so the same query works on today's data and on later hub versions:
  - AI model billing: the ModelDeveloper, ModelFamily, ModelId, ModelVersion, TokenDirection and
    TokenCacheAction properties of SkuPriceDetails, with ConsumedQuantity and ConsumedUnit (token counts);
  - requester attribution: PrincipalId and CredentialId (opaque identifiers), and AllocatedServiceName.
RequesterDetails is deliberately not exported: it can carry display names and email addresses.
As of January 2027, Cost Management exports FOCUS 1.2-preview without SkuPriceDetails and FinOps hubs
use schema v1_2, so these columns stay empty for Azure data until Microsoft adds them. Pass
--function Costs_v1_5 (or a later version) once your hub provides it.

  python -m finops.sources.finops_hub --cluster https://<name>.<region>.kusto.windows.net \
      --start 2026-11-01 --end 2026-12-01

Authentication uses DefaultAzureCredential (managed identity in Azure, your `az login` locally).
The identity needs only the "Viewer" role on the Hub database: read-only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from datetime import date
from pathlib import Path

DATA = Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parents[2] / "data"))
AI_CATEGORY = "AI and Machine Learning"
COLUMNS = [
    "ChargePeriodStart",
    "ChargePeriodEnd",
    "ServiceName",
    "ServiceCategory",
    "x_ResourceType",
    "ResourceId",
    "BilledCost",
    "EffectiveCost",
    "BillingCurrency",
    "ChargeCategory",
    "Tags",
]
# FOCUS 1.5 AI model billing and requester attribution. Empty when the source doesn't provide them.
AI_COLUMNS = [
    "ConsumedQuantity",
    "ConsumedUnit",
    "ModelDeveloper",
    "ModelFamily",
    "ModelId",
    "ModelVersion",
    "TokenDirection",
    "TokenCacheAction",
    "PrincipalId",
    "CredentialId",
    "AllocatedServiceName",
]
COLUMNS = COLUMNS + AI_COLUMNS
FUNCTION = re.compile(r"^Costs(_v\d+_\d+(r\d+)?)?$")  # versioned hub functions only; checked, never free text

# Dates arrive as declared query parameters, never pasted into the query text (no KQL injection).
# Scope matches pipeline.py: AI service category, or anything tagged with an app (supporting infra).
# column_ifexists keeps the query valid on schemas without the FOCUS 1.5 columns.
QUERY = """
declare query_parameters(start_date:datetime, end_date:datetime, ai_category:string);
{function}()
| where ChargePeriodStart >= start_date and ChargePeriodStart < end_date
| where ServiceCategory == ai_category or isnotempty(tostring(Tags["app"]))
| extend spd = todynamic(tostring(column_ifexists("SkuPriceDetails", "")))
| summarize BilledCost = sum(BilledCost), EffectiveCost = sum(EffectiveCost),
    ConsumedQuantity = sum(todouble(column_ifexists("ConsumedQuantity", real(null))))
    by ChargePeriodStart = startofday(ChargePeriodStart), ServiceName, ServiceCategory,
       x_ResourceType = tolower(x_ResourceType), ResourceId, BillingCurrency, ChargeCategory,
       Tags = tostring(Tags),
       ConsumedUnit = tostring(column_ifexists("ConsumedUnit", "")),
       ModelDeveloper = tostring(spd.ModelDeveloper), ModelFamily = tostring(spd.ModelFamily),
       ModelId = tostring(spd.ModelId), ModelVersion = tostring(spd.ModelVersion),
       TokenDirection = tostring(spd.TokenDirection), TokenCacheAction = tostring(spd.TokenCacheAction),
       PrincipalId = tostring(column_ifexists("PrincipalId", "")),
       CredentialId = tostring(column_ifexists("CredentialId", "")),
       AllocatedServiceName = tostring(column_ifexists("AllocatedServiceName", ""))
| extend ChargePeriodEnd = ChargePeriodStart + 1d
"""


def query(function: str = "Costs_v1_2") -> str:
    """The hub query for a versioned Costs function. Only names matching FUNCTION are accepted."""
    if not FUNCTION.match(function):
        raise ValueError("function must be a Hub Costs function such as Costs_v1_2 or Costs_v1_5")
    return QUERY.replace("{function}", function)


def connect(cluster: str):
    """Kusto client with Entra ID auth. Imported lazily so tests and CSV-only setups don't need it."""
    from azure.identity import DefaultAzureCredential
    from azure.kusto.data import KustoClient, KustoConnectionStringBuilder

    kcsb = KustoConnectionStringBuilder.with_azure_token_credential(cluster, DefaultAzureCredential())
    return KustoClient(kcsb)


def fetch(client, start: date, end: date, database: str = "Hub", function: str = "Costs_v1_2") -> list[dict]:
    """Run the parameterised query and return FOCUS rows as dicts."""
    from azure.kusto.data import ClientRequestProperties

    props = ClientRequestProperties()
    props.set_parameter("start_date", f"datetime({start.isoformat()})")
    props.set_parameter("end_date", f"datetime({end.isoformat()})")
    props.set_parameter("ai_category", AI_CATEGORY)
    props.application = "finops"
    result = client.execute(database, query(function), props)
    return [row.to_dict() for row in result.primary_results[0].rows]


def write_csv(rows: list[dict], out: Path) -> int:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            row = {k: (None if r.get(k) == "" else r.get(k)) for k in COLUMNS}
            for k in ("ChargePeriodStart", "ChargePeriodEnd"):
                v = row[k]
                row[k] = v.strftime("%Y-%m-%dT%H:%M:%SZ") if hasattr(v, "strftime") else v
            if not isinstance(row["Tags"], str):
                row["Tags"] = json.dumps(row["Tags"] or {})
            w.writerow(row)
    return len(rows)


def coverage(rows: list[dict]) -> dict:
    """How many rows carry FOCUS 1.5 AI model and requester columns."""
    return {
        "rows": len(rows),
        "with_model": sum(1 for r in rows if r.get("ModelId")),
        "with_token_direction": sum(1 for r in rows if r.get("TokenDirection")),
        "with_principal": sum(1 for r in rows if r.get("PrincipalId")),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Export AI-scoped FOCUS costs from a FinOps hub.")
    p.add_argument("--cluster", default=os.getenv("FINOPS_HUB_CLUSTER"), help="Data Explorer cluster URI")
    p.add_argument("--database", default=os.getenv("FINOPS_HUB_DATABASE", "Hub"))
    p.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    p.add_argument("--end", required=True, help="day after the last day, YYYY-MM-DD")
    p.add_argument("--out", default=str(DATA / "focus_billing.csv"))
    p.add_argument("--function", default=os.getenv("FINOPS_HUB_FUNCTION", "Costs_v1_2"), help="Hub Costs function")
    a = p.parse_args()
    if not a.cluster or not a.cluster.startswith("https://"):
        raise SystemExit("Set --cluster (or FINOPS_HUB_CLUSTER) to the hub's https:// Data Explorer URI.")
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    if end <= start:
        raise SystemExit("--end must be after --start")
    if not FUNCTION.match(a.function):
        raise SystemExit("--function must be a Hub Costs function such as Costs_v1_2 or Costs_v1_5")
    rows = fetch(connect(a.cluster), start, end, a.database, a.function)
    n = write_csv(rows, Path(a.out))
    c = coverage(rows)
    print(f"wrote {n} FOCUS rows from {a.cluster} ({a.database}, {a.function}) to {a.out}")
    print(
        f"FOCUS 1.5 columns: model on {c['with_model']} rows, token direction on {c['with_token_direction']}, "
        f"principal on {c['with_principal']}"
        + ("" if c["with_model"] else " (the source has no FOCUS 1.5 AI columns yet)")
    )


if __name__ == "__main__":
    main()
