"""Step 20: refresh model and provisioned-throughput prices from Microsoft's Azure Retail Prices API.

The API is public (no sign-in) and is Microsoft's own price list, so prices it returns are stored as
verified, with the meter name, region and the date they were fetched. It returns list prices, not your
negotiated rates.

    python -m finops.sources.azure_prices --region australiaeast

What it does:
1. Fetches the region's Azure OpenAI token meters and provisioned-throughput (PTU) prices, following
   NextPageLink, and saves them all to $FINOPS_DATA/retail_prices_raw.csv.
2. Reads each meter name ("56 sol ShortCo Inp Std Rg 1M Tokens", "gpt 4.1 mini Outp regnl Tokens") into model,
   deployment type and token kind. Meters it can't read are listed, never guessed.
3. Updates prices in model_deployments.csv (short-context standard and batch meters) and service_prices.csv
   (PTU hourly and reservation prices). Availability rows and anything it didn't find are left as they are.
Run it daily before the pipeline so prices stay under 30 days old.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path

API = "https://prices.azure.com/api/retail/prices"
SOURCE = "Azure Retail Prices API"
MAX_PAGES = 50
TIMEOUT_S = 30
DATA = Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parents[2] / "data"))

SCOPE = {"gl": "global", "glbl": "global", "dz": "data_zone", "datazone": "data_zone", "rg": "regional",
         "regnl": "regional", "regional": "regional"}  # fmt: skip
TIER = {"std": "standard", "batch": "batch"}  # priority processing (PP) and Flex are skipped
KIND = [("cd inp", "cached"), ("cached inp", "cached"), ("cd wr", "cache_write"), ("inp", "input"),
        ("opt", "output"), ("outp", "output")]  # fmt: skip
TOKEN_METER = re.compile(
    r"^(?P<model>.+?)\s+(?:(?P<ctx>shortco|longco)\s+)?(?P<kind>cd inp|cached inp|cd wr|inp|opt|outp)"
    r"(?:\s+(?P<tier>std|pp|flex|batch))?\s+(?P<scope>gl|glbl|dz|datazone|rg|regnl|regional)"
    r"(?:\s+1m)?\s+tokens$"
)
EMBED_METER = re.compile(r"^(?P<model>text-embedding-3-(?:small|large))-(?P<scope>regional|glbl)\s+tokens$")
PTU_SKU = {"provisioned managed global": "global", "provisioned managed data zone": "data_zone",
           "provisioned managed regional": "regional"}  # fmt: skip
# Data zone of each region, for Data Zone rows (Microsoft Learn: US, EU and Asia Pacific zones).
ZONE_PREFIXES = {"apac": ("australia", "japan", "korea", "southeastasia", "southindia", "centralindia",
                          "westindia", "eastasia"),
                 "us": ("eastus", "westus", "centralus", "northcentralus", "southcentralus", "westcentralus"),
                 "eu": ("swedencentral", "westeurope", "northeurope", "francecentral", "germanywestcentral",
                        "italynorth", "polandcentral", "spaincentral")}  # fmt: skip
PRICE_FIELDS = {"input": "price_input_per_1m", "cached": "price_cached_per_1m",
                "cache_write": "price_cache_write_per_1m", "output": "price_output_per_1m"}  # fmt: skip


def model_name(raw: str) -> str:
    """'56 sol' -> gpt-5.6-sol, '6-luna' -> gpt-6-luna, 'gpt 4.1 mini' -> gpt-4.1-mini."""
    name = re.sub(r"^gpt[\s-]+", "", raw.strip().lower())
    name = re.sub(r"^(\d)(\d)(?=\D)", r"\1.\2", name)  # meters sometimes drop the dot: 56 sol, 61 terra
    return "gpt-" + re.sub(r"\s+", "-", name)


def parse(item: dict) -> dict | None:
    """One price list item -> a normalised row, or None when the meter isn't one we read."""
    meter = (item.get("meterName") or "").strip().lower()
    price, unit = item.get("retailPrice"), (item.get("unitOfMeasure") or "").upper()
    region = (item.get("armRegionName") or "").lower()
    if price is None:
        return None
    sku = (item.get("skuName") or "").strip().lower()
    product = (item.get("productName") or "").lower()
    if sku in PTU_SKU and "provisioned" in meter:
        if "openai" not in product and "provisioned throughput reservation" not in product:
            return None  # partner models (Llama, DeepSeek...) share these SKU names
        term = (item.get("reservationTerm") or "").lower()
        meter_key = {"": "hourly", "1 month": "reservation_1m", "1 year": "reservation_1y"}.get(term)
        if meter_key is None or (term == "" and item.get("type") != "Consumption"):
            return None
        unit_label = {"hourly": "PTU-hour", "reservation_1m": "PTU-month", "reservation_1y": "PTU-year"}[meter_key]
        return {"kind": "ptu", "deployment": PTU_SKU[sku], "meter": meter_key, "unit": unit_label,
                "price": float(price), "region": region, "meter_name": item.get("meterName")}  # fmt: skip
    per_1m = float(price) * (1000 if unit == "1K" else 1) if unit in ("1K", "1M") else None
    if per_1m is None:
        return None
    if m := EMBED_METER.match(meter):
        scope = SCOPE[m["scope"]]
        return {"kind": "embedding", "model": m["model"], "deployment": scope, "price": per_1m, "region": region,
                "meter_name": item.get("meterName")}  # fmt: skip
    m = TOKEN_METER.match(meter)
    if not m or (m["ctx"] or "shortco") != "shortco":
        return None
    raw_model, tier_word = m["model"], m["tier"] or "std"
    if raw_model.endswith(" batch"):  # "gpt 4.1 mini Batch Outp glbl"
        raw_model, tier_word = raw_model[: -len(" batch")], "batch"
    if re.search(r"\b(pp|ft|dev|training)\b", raw_model):
        return None  # priority processing and fine-tuning meters
    tier = TIER.get(tier_word)
    if tier is None:
        return None
    return {
        "kind": "token",
        "model": model_name(raw_model),
        "deployment_type": f"{SCOPE[m['scope']]}_{tier}",
        "token_kind": dict(KIND)[m["kind"]],
        "price": per_1m,
        "region": region,
        "meter_name": item.get("meterName"),
    }


def fetch(region: str, opener=None) -> list[dict]:
    """All Azure OpenAI and provisioned-throughput price items for a region, following NextPageLink."""
    opener = opener or urllib.request.urlopen
    filters = [
        f"armRegionName eq '{region}' and contains(productName, 'OpenAI')",
        f"armRegionName eq '{region}' and contains(skuName, 'Provisioned Managed')",
    ]
    items: list[dict] = []
    for flt in filters:
        url: str | None = f"{API}?{urllib.parse.urlencode({'$filter': flt})}"
        for _ in range(MAX_PAGES):
            if not url or not url.startswith(API):
                break  # only ever follow links back to the price API
            with opener(url, timeout=TIMEOUT_S) as resp:  # noqa: S310  # nosec B310 - fixed https API host
                page = json.load(resp)
            items += page.get("Items", [])
            url = page.get("NextPageLink")
    return items


def zone_of(region: str) -> str:
    return next((z for z, prefixes in ZONE_PREFIXES.items() if region.startswith(prefixes)), "")


def _read(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def _write(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def apply(items: list[dict], data: Path = DATA, today: date | None = None) -> dict:
    """Write the raw items and update the two price files. Returns counts and the meters it couldn't read."""
    today_s = (today or date.today()).isoformat()
    parsed, unread = [], []
    # Prices already in effect only, oldest first, so the newest price for a meter wins.
    items = sorted(
        (it for it in items if (it.get("effectiveStartDate") or "")[:10] <= today_s),
        key=lambda it: it.get("effectiveStartDate") or "",
    )
    for it in items:
        p = parse(it)
        (parsed if p else unread).append(p or it.get("meterName"))
    raw_fields = ["armRegionName", "productName", "skuName", "meterName", "unitOfMeasure", "retailPrice", "type",
                  "reservationTerm", "effectiveStartDate", "effectiveEndDate"]  # fmt: skip
    _write(data / "retail_prices_raw.csv", raw_fields, [{k: it.get(k) for k in raw_fields} for it in items])

    # Prices per 1M tokens update model_deployments.csv: one row per model, deployment type and region.
    dep_path = data / "model_deployments.csv"
    fields, rows = _read(dep_path) if dep_path.exists() else ([], [])
    fields = fields or ["model", "deployment_type", "region", "data_zone", *PRICE_FIELDS.values(), "source",
                        "verified", "price_as_of"]  # fmt: skip
    index = {(r["model"], r["deployment_type"], r["region"]): r for r in rows}
    updated = set()
    for p in (x for x in parsed if x["kind"] == "token"):
        key = (p["model"], p["deployment_type"], p["region"])
        row = index.get(key)
        if row is None:
            row = {f: "" for f in fields} | {"model": key[0], "deployment_type": key[1], "region": key[2]}
            if key[1].startswith("data_zone"):
                row["data_zone"] = zone_of(key[2])
            index[key] = row
            rows.append(row)
        row[PRICE_FIELDS[p["token_kind"]]] = p["price"]
        row.update({"source": SOURCE, "verified": "True", "price_as_of": today_s})
        updated.add(key)
    _write(dep_path, fields, rows)

    # PTU and embedding prices -> service_prices.csv, keyed service/sku/meter + region.
    svc_path = data / "service_prices.csv"
    sfields, srows = _read(svc_path) if svc_path.exists() else ([], [])
    sfields = sfields or ["service", "sku", "meter", "unit", "price", "region", "source", "verified", "price_as_of"]
    sindex = {(r["service"], r["sku"], r["meter"], r["region"]): r for r in srows}
    service_updates = 0
    for p in parsed:
        if p["kind"] == "ptu":
            key = ("aoai_ptu", p["deployment"], p["meter"], p["region"])
            unit = p["unit"]
        elif p["kind"] == "embedding" and p["deployment"] == "regional":
            key, unit = ("embeddings", p["model"], "tokens", p["region"]), "1M tokens"
        else:
            continue
        row = sindex.get(key)
        if row is None:
            row = {f: "" for f in sfields} | dict(zip(("service", "sku", "meter", "region"), key, strict=True))
            sindex[key] = row
            srows.append(row)
        row.update({"unit": unit, "price": p["price"], "source": SOURCE, "verified": "True", "price_as_of": today_s})
        service_updates += 1
    _write(svc_path, sfields, srows)
    return {"items": len(items), "token_rows_updated": len(updated), "service_prices_updated": service_updates,
            "unread_meters": sorted({u for u in unread if u})[:200]}  # fmt: skip


def main(argv: list[str] | None = None, opener=None) -> int:
    ap = argparse.ArgumentParser(description="Refresh prices from the Azure Retail Prices API.")
    ap.add_argument("--region", default="australiaeast", help="Azure region name, e.g. australiaeast")
    a = ap.parse_args(argv)
    if not re.fullmatch(r"[a-z0-9]+", a.region):
        print("region must be an Azure region name such as australiaeast")
        return 2
    result = apply(fetch(a.region, opener))
    print(json.dumps({k: v for k, v in result.items() if k != "unread_meters"}, indent=1))
    print(f"{len(result['unread_meters'])} meters not read (priority, flex, long-context or other services)")
    return 0 if result["items"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
