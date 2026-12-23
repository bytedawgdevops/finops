"""Step 19: deliver messages to Microsoft Teams through a Workflows webhook.

Office 365 connector webhooks were retired in May 2026; Teams now takes webhook posts through the Workflows
app ("Send webhook alerts to a channel" template, or the "When a Teams webhook request is received" trigger).
We post an Adaptive Card: {"type": "message", "attachments": [{"contentType":
"application/vnd.microsoft.card.adaptive", "content": <card>}]}.

Off by default. Messages go to $FINOPS_DATA/outbox/ unless NOTIFY_ENABLED=true and TEAMS_WEBHOOK_URL is set.
The webhook URL carries a signature, so keep it in Key Vault and never log it.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

CARD = "application/vnd.microsoft.card.adaptive"
MAX_LINES = 25
MAX_LINE_CHARS = 300
MAX_BYTES = 24_000  # Teams rejects webhook messages over 28 KB
TIMEOUT_S = 10


def outbox() -> Path:
    return Path(os.getenv("FINOPS_DATA", Path(__file__).resolve().parent.parent / "data")) / "outbox"


def card(title: str, lines: list[str], facts: dict | None = None) -> dict:
    body = [{"type": "TextBlock", "text": title, "weight": "Bolder", "size": "Medium", "wrap": True}]
    if facts:
        body.append({"type": "FactSet", "facts": [{"title": str(k), "value": str(v)} for k, v in facts.items()]})
    shown = [ln if len(ln) <= MAX_LINE_CHARS else ln[: MAX_LINE_CHARS - 3] + "..." for ln in lines[:MAX_LINES]]
    body += [{"type": "TextBlock", "text": ln, "wrap": True, "spacing": "Small"} for ln in shown]
    if len(lines) > MAX_LINES:
        body.append({"type": "TextBlock", "text": f"...and {len(lines) - MAX_LINES} more", "isSubtle": True})
    return {
        "type": "message",
        "attachments": [
            {
                "contentType": CARD,
                "content": {
                    "$schema": "http://adaptivecards.io/schemas/adaptive-card.json",
                    "type": "AdaptiveCard",
                    "version": "1.4",
                    "body": body,
                },
            }
        ],
    }


def enabled() -> bool:
    return os.getenv("NOTIFY_ENABLED", "").lower() == "true" and bool(os.getenv("TEAMS_WEBHOOK_URL"))


def send(title: str, lines: list[str], facts: dict | None = None, opener=None) -> dict:
    """Post to Teams when enabled; otherwise write the card to the outbox. Never raises on delivery errors."""
    msg = card(title, lines, facts)
    n = len(lines)
    while len(json.dumps(msg).encode()) > MAX_BYTES and n > 1:  # keep under the Teams size limit
        n //= 2
        msg = card(title, lines[:n] + [f"...{len(lines) - n} more lines in the run report"], facts)
    if not enabled():
        out = outbox()
        out.mkdir(parents=True, exist_ok=True)
        slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] or "message"
        f = out / f"{datetime.now(UTC):%Y%m%dT%H%M%S%f}-{slug}.json"
        f.write_text(json.dumps(msg, indent=1))
        return {"status": "ok", "mode": "outbox", "file": str(f)}
    url = os.environ["TEAMS_WEBHOOK_URL"]
    if not url.startswith("https://"):
        return {"status": "error", "mode": "teams", "message": "TEAMS_WEBHOOK_URL must be an https URL"}
    req = urllib.request.Request(  # noqa: S310 - https only, checked above
        url, data=json.dumps(msg).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with (opener or urllib.request.urlopen)(req, timeout=TIMEOUT_S) as resp:  # nosec B310 - https checked
            return {"status": "ok", "mode": "teams", "http_status": resp.status}
    except Exception as e:  # noqa: BLE001 - delivery must not fail the run; never echo the URL
        return {"status": "error", "mode": "teams", "message": type(e).__name__}
