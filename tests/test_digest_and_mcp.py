"""Approval gate for the weekly digest, and an MCP server smoke test."""

import asyncio
import json
import os
import sys
from datetime import UTC, datetime, timedelta

import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from finops import digest


def test_pending_digest_is_never_sent():
    rec = digest.draft("2026-11-24", "2026-11-30")
    with pytest.raises(SystemExit, match="pending"):
        digest.send(rec["id"])


def test_approved_digest_is_sent_exactly_once():
    rec = digest.draft("2026-11-24", "2026-11-30")
    with pytest.raises(SystemExit, match="not an approver"):
        digest.decide(rec["id"], approved=True, by="Test Owner")
    digest.decide(rec["id"], approved=True, by="bytedawgdevops")
    first = digest.send(rec["id"])["sent"]
    assert digest.send(rec["id"])["sent"] == first


def test_rejected_digest_is_never_sent():
    rec = digest.draft("2026-11-24", "2026-11-30")
    digest.decide(rec["id"], approved=False, by="Test Owner", reason="figures look wrong")
    with pytest.raises(SystemExit, match="rejected"):
        digest.send(rec["id"])


def test_stale_pending_digest_expires():
    rec = digest.draft("2026-11-24", "2026-11-30")
    rec["created"] = (datetime.now(UTC) - timedelta(days=digest.APPROVAL_DAYS + 1)).isoformat()
    digest._save(rec)
    with pytest.raises(SystemExit, match="expired"):
        digest.send(rec["id"])


def test_digest_numbers_come_from_tools():
    body = digest.draft_report("2026-11-24", "2026-11-30")
    assert "1,919.80" in body and "prompt caching" in body


def test_mcp_server_lists_and_calls_tools():
    async def run():
        # stdio servers get a minimal environment by default, so pass the data location explicitly.
        env = {"FINOPS_DATA": os.environ["FINOPS_DATA"], "PATH": os.environ.get("PATH", "")}
        params = StdioServerParameters(command=sys.executable, args=["-m", "finops.mcp_server"], env=env)
        async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            res = await s.call_tool("get_spend", {"start": "2026-11-01", "end": "2026-11-30"})
            return names, res

    names, res = asyncio.run(run())
    assert len(names) == 18 and {"get_spend", "daily_spend"} <= names
    assert not res.is_error
    assert json.loads(res.content[0].text)["status"] == "ok"
