import asyncio
import json

import pytest

pytest.importorskip("mcp")

from deltarag.mcp_server import build_server  # noqa: E402

from .conftest import V2022, V2023, V2024  # noqa: E402


def call(server, name, **args):
    result = asyncio.run(server.call_tool(name, args))
    assert not result.is_error, result.content
    return json.loads(result.content[0].text) if result.content else None


def tool_names(server):
    return {t.name for t in asyncio.run(server.list_tools())}


def test_read_only_by_default(acme):
    server = build_server(acme)
    names = tool_names(server)
    assert {"list_documents", "search", "new_since", "diff", "history", "fact_timeline", "stats"} <= names
    assert "ingest" not in names


def test_tools(acme):
    server = build_server(acme)
    assert call(server, "list_documents") == {"doc_id": "acme", "versions": [2022, 2023, 2024]}

    hits = call(server, "search", query="semiconductor suppliers in Asia", k=1)
    assert "suppliers in Asia" in hits["text"]
    assert hits["sources"][0]["version"] == 2024

    new = call(server, "new_since", doc_id="acme", since=2022, query="warehouse robots", k=1)
    assert "Beta Robotics" in new["text"] and new["first_seen"] == 2024

    d = call(server, "diff", doc_id="acme", old_version=2022, new_version=2023)
    assert d["summary"] == {"new": 1, "modified": 2, "removed": 1, "unchanged": 2}
    assert all(c["status"] != "unchanged" for c in d["changes"])

    h = call(server, "history", passage="materially reduce our revenue")
    assert h["first_seen"] == 2022 and h["quote_first_seen"] == 2023
    assert [s["status"] for s in h["steps"]] == ["new", "modified", "unchanged"]


def test_ingest_tool(corpus):
    server = build_server(corpus, allow_ingest=True)
    r = call(server, "ingest", doc_id="acme", version=2022, text="\n\n".join(V2022))
    assert r["paragraphs"] == 5 and r["embedded"] == 5
    r = call(server, "ingest", doc_id="acme", version=2023, text="\n\n".join(V2023))
    assert r["reused"] == 2
    assert corpus.versions("acme") == [2022, 2023]


def test_errors_are_reported_to_the_agent(acme):
    from deltarag.mcp_server import _tool_error_class

    server = build_server(acme)
    # ToolError messages are sent to the client; other exceptions are hidden as crashes.
    with pytest.raises(_tool_error_class(), match="no committed version 1999"):
        asyncio.run(server.call_tool("diff", {"doc_id": "acme", "old_version": 1999}))
