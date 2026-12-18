"""MCP server exposing the knowledge base to MCP clients (Claude Desktop, Claude Code, ...).
It acts as the user named in MCP_USER (default: the single-user owner), so it only sees that user's documents.

stdio:  python -m app.mcp.server        HTTP:  python -m app.mcp.server --http
"""
import sys
from pathlib import Path

try:  # MCP SDK 1.x
    from mcp.server.fastmcp import FastMCP
except ImportError:  # MCP SDK 2.x renamed it; the decorator/run API is the same
    from mcp.server.mcpserver import MCPServer as FastMCP

from app import config
from app.rag import graph, ingest, rerank, retriever

OWNER = config.MCP_USER
mcp = FastMCP("rag-knowledge-base")


@mcp.tool()
def search_documents(query: str, top_k: int = 5) -> list[dict]:
    """Hybrid (semantic + keyword) search with reranking. Returns cited excerpts, no LLM needed."""
    k = max(1, min(top_k, 20))
    hits = retriever.retrieve(query, k=config.CANDIDATES, owner=OWNER)
    if config.RERANK:
        hits, _ = rerank.rerank(query, hits, k)
    return [{k_: v for k_, v in h.items() if k_ != "_full"} for h in hits[:k]]


@mcp.tool()
def ask_question(question: str, provider: str = "", model: str = "") -> dict:
    """Run the full RAG graph (rewrite, retrieve, rerank, grade, generate) and return a cited answer."""
    return graph.run(question, provider=provider or None, model=model or None, owner=OWNER)


@mcp.tool()
def list_documents() -> list[dict]:
    """List indexed documents with chunk counts and version hashes."""
    return ingest.list_documents(OWNER)


@mcp.tool()
def add_document(filename: str, content: str) -> str:
    """Add a .txt or .md document from raw text."""
    name = Path(filename).name
    if Path(name).suffix.lower() not in {".txt", ".md"}:
        return "Only .txt and .md can be added as raw text."
    path = ingest.owner_dir(OWNER) / name
    path.write_text(content, encoding="utf-8")
    return f"Indexed {name} ({ingest.ingest_file(path, OWNER)} chunks)."


@mcp.tool()
def delete_document(filename: str) -> str:
    """Remove a document from the knowledge base."""
    ingest.delete_document(Path(filename).name, owner=OWNER)
    return f"Deleted {filename}."


@mcp.resource("kb://documents")
def documents_resource() -> str:
    return "\n".join(d["name"] for d in ingest.list_documents(OWNER)) or "(empty)"


if __name__ == "__main__":
    ingest.ensure_index_synced()
    mcp.run(transport="streamable-http") if "--http" in sys.argv else mcp.run()
