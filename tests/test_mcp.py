import asyncio

import pytest

pytest.importorskip("mcp")


def test_mcp_server_works_on_installed_sdk(kb):
    from app.mcp import server
    tools = asyncio.run(server.mcp.list_tools())
    names = {t.name for t in (tools if isinstance(tools, list) else tools.tools)}
    assert names == {"search_documents", "ask_question", "list_documents", "add_document", "delete_document"}
    assert "Indexed note.md" in server.add_document("note.md", "# Vault\nThe vault code is ZX-4401.")
    hits = server.search_documents("ZX-4401")
    assert hits[0]["source"] == "note.md" and "_full" not in hits[0]
    assert [d["name"] for d in server.list_documents()] == ["note.md"]
    assert server.add_document("../evil.exe", "x").startswith("Only .txt")
    server.delete_document("note.md")
    assert server.list_documents() == []
