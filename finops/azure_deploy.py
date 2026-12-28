"""Approved model switch: create a deployment of the approved model next to the current one.

This is the only code that changes Azure, and it runs only from the executor for a switch_model proposal that a
named approver approved, with ACTIONS_ENABLED=true. It follows Microsoft's multi-deployment migration path:

  1. read the app's current deployment (its deployment type, capacity and content filter are copied);
  2. create a new deployment of the approved model on the same resource
     (PUT .../accounts/{account}/deployments/{name}, api-version 2025-06-01);
  3. wait until its provisioning state is Succeeded.

It never edits or deletes the current deployment, so the app keeps working and rollback is simply not
repointing. Repointing the app to the new deployment is left to its owner, who is told the deployment name.
Sign-in is Microsoft Entra ID (DefaultAzureCredential); the identity needs Cognitive Services Contributor
on the resource. No keys.
"""

from __future__ import annotations

import re
import time

API_VERSION = "2025-06-01"
ARM = "https://management.azure.com"
RESOURCE_ID = re.compile(
    r"^/subscriptions/[0-9a-fA-F-]{36}/resourceGroups/[\w.()-]{1,90}"
    r"/providers/Microsoft\.CognitiveServices/accounts/[A-Za-z0-9][\w-]{1,63}$"
)
DEPLOYMENT = re.compile(r"^[A-Za-z0-9][\w.-]{1,63}$")
WAIT_SECONDS = 600


def new_deployment_name(current: str, to_model: str) -> str:
    """Name for the new deployment: the current name plus the target model, within Azure's 64 characters."""
    return re.sub(r"[^\w.-]", "-", f"{current}-{to_model}")[:64]


def target_problem(target: dict | None) -> str | None:
    """Why a goals.toml deployment target can't be used, or None."""
    if not isinstance(target, dict):
        return "goals.toml has no deployment for this application; add [apps.<name>.deployment]"
    extra = set(target) - {"resource_id", "name", "region"}
    if extra:
        return f"deployment: unknown field(s) {sorted(extra)}"
    if not RESOURCE_ID.match(str(target.get("resource_id", ""))):
        return "deployment.resource_id must be a Microsoft.CognitiveServices/accounts resource ID"
    if not DEPLOYMENT.match(str(target.get("name", ""))):
        return "deployment.name must be an Azure OpenAI deployment name"
    return None


def _session():  # pragma: no cover - needs Azure; replaced in tests
    import requests
    from azure.identity import DefaultAzureCredential

    bearer = DefaultAzureCredential().get_token(f"{ARM}/.default").token
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {bearer}", "Content-Type": "application/json"})
    return s


def create_switch_deployment(
    resource_id: str,
    current: str,
    new_name: str,
    to_model: str,
    version: str | None,
    session=None,
    sleep=None,
) -> dict:
    """Create `new_name` running `to_model`, copying the current deployment's type, capacity and filter.

    Returns {"status": "ok" | "failed" | "unknown", ...}. Never touches the current deployment.
    """
    if target_problem({"resource_id": resource_id, "name": current}) or not DEPLOYMENT.match(new_name):
        return {"status": "failed", "error": "invalid resource or deployment name"}
    s = session or _session()
    sleep = sleep or time.sleep  # looked up at call time
    base = f"{ARM}{resource_id}/deployments"
    q = {"api-version": API_VERSION}
    cur = s.get(f"{base}/{current}", params=q, timeout=30)
    if cur.status_code != 200:
        return {"status": "failed", "error": f"couldn't read deployment {current}: HTTP {cur.status_code}"}
    cur = cur.json()
    if s.get(f"{base}/{new_name}", params=q, timeout=30).status_code == 200:
        return {"status": "failed", "error": f"deployment {new_name} already exists; nothing changed"}
    model = {"format": cur.get("properties", {}).get("model", {}).get("format", "OpenAI"), "name": to_model}
    if version:
        model["version"] = version
    props = {"model": model, "versionUpgradeOption": "OnceCurrentVersionExpired"}
    if rai := cur.get("properties", {}).get("raiPolicyName"):
        props["raiPolicyName"] = rai
    body = {"sku": cur["sku"], "properties": props}
    r = s.put(f"{base}/{new_name}", params=q, json=body, timeout=60)
    if r.status_code not in (200, 201):
        return {"status": "failed", "error": f"create failed: HTTP {r.status_code}", "detail": r.text[:300]}
    waited = 0
    while waited <= WAIT_SECONDS:
        got = s.get(f"{base}/{new_name}", params=q, timeout=30)
        state = got.json().get("properties", {}).get("provisioningState") if got.status_code == 200 else None
        if state == "Succeeded":
            return {
                "status": "ok",
                "deployment": new_name,
                "model": to_model,
                "version": version,
                "sku": cur["sku"],
                "kept": current,
            }
        if state in ("Failed", "Canceled"):
            return {"status": "failed", "error": f"deployment {new_name} ended {state}"}
        sleep(15)
        waited += 15
    # It may still finish: unknown, never retried, so a person checks it in Azure.
    return {"status": "unknown", "error": f"deployment {new_name} not ready after {WAIT_SECONDS} s; check it in Azure"}
