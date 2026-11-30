"""An MCP server exposing a deltarag corpus as tools for AI agents.

    deltarag-mcp --db filings.sqlite                  # read-only tools
    deltarag-mcp --db filings.sqlite --allow-ingest   # also lets the agent add versions

Add it to Claude Code with:

    claude mcp add deltarag -- deltarag-mcp --db /path/to/filings.sqlite

Requires the ``mcp`` package (``pip install 'deltarag[mcp]'``).
"""

from __future__ import annotations

import argparse
import functools
from collections.abc import Callable
from typing import Any

from .corpus import DeltaRagError, VersionedCorpus
from .types import Change, Hit, LineageStep

Version = int | str

INSTRUCTIONS = (
    "deltarag holds documents that have several versions (for example yearly reports). "
    "Use list_documents first to see documents and their versions. Use search for normal "
    "questions, new_since to find what was added or edited after a version, diff to compare "
    "two versions, and history to see when a passage first appeared and how it changed. "
    "Cite results by doc_id and version."
)


def _server_class():
    try:
        from mcp.server import MCPServer  # mcp >= 2

        return MCPServer
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP  # mcp 1.x

            return FastMCP
        except ImportError as exc:  # pragma: no cover
            raise ImportError("the MCP server needs the mcp package: pip install 'deltarag[mcp]'") from exc


def _tool_error_class() -> type[Exception]:
    try:
        from mcp.server.mcpserver.exceptions import ToolError  # mcp >= 2
    except ImportError:
        from mcp.server.fastmcp.exceptions import ToolError  # mcp 1.x
    return ToolError


def _reported(fn: Callable) -> Callable:
    """Turns deltarag's own errors (unknown version, bad arguments) into messages the agent sees."""
    tool_error = _tool_error_class()

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except (DeltaRagError, ValueError, TypeError) as exc:
            raise tool_error(str(exc)) from exc

    return wrapper


def _hit(h: Hit) -> dict[str, Any]:
    return {
        "text": h.text,
        "score": round(h.score, 4),
        "sources": [
            {"doc_id": s.doc_id, "version": s.version, "position": s.position, "status": s.status}
            for s in h.sources
        ],
    }


def _change(c: Change) -> dict[str, Any]:
    out: dict[str, Any] = {"status": c.status, "position": c.position}
    if c.text is not None:
        out["text"] = c.text
    if c.old_text is not None:
        out["old_text"] = c.old_text
    if c.status == "removed":
        out["old_position"] = c.old_position
    if c.similarity is not None and c.status == "modified":
        out["similarity"] = c.similarity
    if c.first_seen is not None:
        out["first_seen"] = c.first_seen
    if c.score is not None:
        out["score"] = round(c.score, 4)
    return out


def _step(s: LineageStep) -> dict[str, Any]:
    return {"version": s.version, "status": s.status, "text": s.text}


def build_server(corpus: VersionedCorpus, *, allow_ingest: bool = False):
    """Returns an MCP server whose tools call ``corpus``."""
    server = _server_class()("deltarag", instructions=INSTRUCTIONS)

    @server.tool()
    @_reported
    def list_documents() -> list[dict[str, Any]]:
        """Lists every document with its committed versions, oldest first."""
        return [{"doc_id": d, "versions": corpus.versions(d)} for d in corpus.documents()]

    @server.tool()
    @_reported
    def search(
        query: str,
        k: int = 5,
        doc_ids: list[str] | None = None,
        version: Version | None = None,
        all_versions: bool = False,
    ) -> list[dict[str, Any]]:
        """Semantic search. By default searches the latest version of each document.

        Set `version` to search one version label, or `all_versions` to search every
        version. Identical text found in several places is returned once, with all
        of its sources.
        """
        return [_hit(h) for h in corpus.search(query, k, doc_ids=doc_ids, version=version, all_versions=all_versions)]

    @server.tool()
    @_reported
    def new_since(
        doc_id: str,
        since: Version,
        query: str | None = None,
        k: int = 10,
        include_modified: bool = True,
    ) -> list[dict[str, Any]]:
        """Paragraphs in the latest version of a document that were not in `since`.

        Each result has `status` (new or modified) and `first_seen` (the first
        version containing that exact text). With `query`, results are ranked by
        relevance to it.
        """
        return [
            _change(c)
            for c in corpus.new_since(doc_id, since, query, k=k, include_modified=include_modified)
        ]

    @server.tool()
    @_reported
    def diff(
        doc_id: str,
        old_version: Version,
        new_version: Version | None = None,
        include_unchanged: bool = False,
    ) -> dict[str, Any]:
        """Paragraph-level diff between two versions (new_version defaults to the latest)."""
        d = corpus.diff(doc_id, old_version, new_version)
        changes = [c for c in d.changes if include_unchanged or c.status != "unchanged"]
        return {
            "doc_id": doc_id,
            "old_version": d.old_version,
            "new_version": d.new_version,
            "summary": d.summary(),
            "changes": [_change(c) for c in changes],
        }

    @server.tool()
    @_reported
    def history(passage: str, doc_ids: list[str] | None = None) -> list[dict[str, Any]]:
        """When a passage first appeared, every version it was edited in, and whether it is still there.

        Accepts a whole paragraph or a quote from one.
        """
        return [
            {
                "doc_id": h.doc_id,
                "first_seen": h.first_seen,
                "last_seen": h.last_seen,
                "in_latest": h.in_latest,
                "quote_first_seen": h.first_containing(passage),
                "steps": [_step(s) for s in h.steps],
            }
            for h in corpus.history(passage, doc_ids=doc_ids)
        ]

    @server.tool()
    @_reported
    def fact_timeline(doc_id: str, subject: str | None = None) -> list[dict[str, Any]]:
        """Knowledge-graph facts extracted from a document, with the versions each fact appears in."""
        return [
            {
                "subject": f.subject,
                "relation": f.relation,
                "object": f.object,
                "first_seen": f.first_seen,
                "last_seen": f.last_seen,
                "in_latest": f.in_latest,
            }
            for f in corpus.fact_timeline(doc_id, subject=subject)
        ]

    @server.tool()
    @_reported
    def stats() -> dict[str, int]:
        """Corpus counters: versions, stored texts, embedding calls, cache hits."""
        return corpus.stats()

    if allow_ingest:

        @server.tool()
        @_reported
        def ingest(doc_id: str, version: Version, text: str) -> dict[str, Any]:
            """Adds a new version of a document. Paragraphs are separated by blank lines.

            Versions of a document must be added oldest first, and are immutable.
            """
            r = corpus.ingest(doc_id, version, text)
            return {
                "doc_id": r.doc_id,
                "version": r.version,
                "paragraphs": r.paragraphs,
                "embedded": r.embedded,
                "reused": r.reused,
                "changes": r.changes,
                "skipped": r.skipped,
            }

    return server


def _make_embedder(name: str):
    if name == "hash":
        from .embedders import HashEmbedder

        return HashEmbedder(dim=384)
    if name == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model="text-embedding-3-small")
    if name == "hf":
        from langchain_huggingface import HuggingFaceEmbeddings

        return HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
    raise SystemExit(f"unknown embedder {name!r}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="deltarag-mcp", description="Serve a deltarag corpus over MCP (stdio).")
    ap.add_argument("--db", required=True, help="SQLite database file")
    ap.add_argument(
        "--embedder",
        default="hash",
        choices=["hash", "openai", "hf"],
        help="must match the embedder the database was built with",
    )
    ap.add_argument("--backend", default="auto", choices=["auto", "numpy", "int8"])
    ap.add_argument("--allow-ingest", action="store_true", help="expose the ingest tool")
    args = ap.parse_args(argv)
    corpus = VersionedCorpus(args.db, embedder=_make_embedder(args.embedder), backend=args.backend)
    build_server(corpus, allow_ingest=args.allow_ingest).run()


if __name__ == "__main__":
    main()
