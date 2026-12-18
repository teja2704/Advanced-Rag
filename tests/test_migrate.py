import pytest

from app import config
from app.rag import ingest, keyword, retriever, store
from app import migrate as mg


def make_legacy(kb):
    """Recreate what earlier versions left on disk: flat files, chunks with no owner metadata, ids 'name:i'."""
    col = store.get_collection()
    (kb / "documents" / "policy.txt").write_text("Refunds are accepted within thirty days of purchase.")
    (kb / "documents" / "catalog.md").write_text("# Parts\nProduct code XK-7731 is the 12V charger.")
    col.add(ids=["policy.txt:0"], documents=["Refunds are accepted within thirty days of purchase."],
            metadatas=[{"source": "policy.txt", "chunk": 0}])                              # first-version metadata
    col.add(ids=["catalog.md:0"], documents=["[catalog.md | Parts]\nProduct code XK-7731 is the 12V charger."],
            metadatas=[{"source": "catalog.md", "page": 0, "heading": "Parts", "chunk": 0, "doc_hash": "abc"}])
    col.add(ids=["gone.txt:0"], documents=["Warranty lasts twelve months."],              # its file was deleted long ago
            metadatas=[{"source": "gone.txt", "chunk": 0}])
    return col


def test_existing_data_is_invisible_before_migration_and_complete_after(kb):
    make_legacy(kb)
    assert retriever.retrieve("refund purchase", mode="bm25") == []        # the problem you flagged

    report = mg.migrate()
    assert report["backup"] and (kb / report["backup"].split("/")[-1] / "documents" / "policy.txt").exists()
    assert sorted(report["moved"]) == ["catalog.md", "policy.txt"]
    assert set(report["reindexed"]) == {"policy.txt", "catalog.md"} and report["adopted"] == {"gone.txt": 1}

    for q, src in [("refund purchase", "policy.txt"), ("XK-7731", "catalog.md"), ("warranty months", "gone.txt")]:
        assert retriever.retrieve(q, mode="hybrid")[0]["source"] == src
    assert retriever.retrieve("XK-7731", mode="bm25")[0]["heading"] == "Parts"
    assert (config.DOCS_DIR / "default" / "policy.txt").exists() and not (config.DOCS_DIR / "policy.txt").exists()

    ids = store.get_collection().get(include=[])["ids"]
    assert "policy.txt:0" not in ids and "catalog.md:0" not in ids          # superseded chunks removed
    assert "gone.txt:0" in ids                                                 # orphan kept, not lost
    assert keyword.count() == store.get_collection().count()
    assert {d["name"] for d in ingest.list_documents()} == {"policy.txt", "catalog.md", "gone.txt"}


def test_migration_is_idempotent(kb):
    make_legacy(kb)
    mg.migrate()
    before = sorted(store.get_collection().get(include=[])["ids"])
    again = mg.migrate()
    assert again["sources"] == [] and sorted(store.get_collection().get(include=[])["ids"]) == before


def test_dry_run_changes_nothing(kb):
    col = make_legacy(kb)
    r = mg.migrate(dry_run=True)
    assert set(r["sources"]) == {"policy.txt", "catalog.md", "gone.txt"} and r["backup"] is None
    assert (config.DOCS_DIR / "policy.txt").exists() and col.count() == 3 and keyword.count() == 0
    assert not list(config.DATA_DIR.glob("backup-*"))


def test_unreadable_file_keeps_its_old_chunks(kb):
    col = store.get_collection()
    (kb / "documents" / "scan.txt").write_text("   ")        # indexing this now yields no text
    col.add(ids=["scan.txt:0"], documents=["Scanned memo about the annual picnic."],
            metadatas=[{"source": "scan.txt", "chunk": 0}])
    r = mg.migrate()
    assert "scan.txt" in r["failed"] and r["adopted"] == {"scan.txt": 1}
    assert retriever.retrieve("annual picnic", mode="bm25")[0]["source"] == "scan.txt"


def test_old_documents_can_go_to_a_specific_user(kb):
    make_legacy(kb)
    mg.migrate(owner="alice")
    assert retriever.retrieve("refund purchase", owner="alice") and not retriever.retrieve("refund purchase", owner="bob")
    assert (config.DOCS_DIR / "alice" / "policy.txt").exists()


def test_reuploading_after_migration_replaces_adopted_chunks(kb):
    make_legacy(kb)
    mg.migrate()
    (kb / "gone.txt").write_text("Warranty now lasts twenty four months.")
    ingest.ingest_file(kb / "gone.txt")
    hits = retriever.retrieve("warranty", mode="bm25")
    assert len(hits) == 1 and "twenty four" in hits[0]["text"]


# ------------------------------------------------------------------ .env translation
SECRET = "sk-super-secret-123"


@pytest.mark.parametrize("old,provider,expected", [
    ("LLM_PROVIDER=openai_compat\nLLM_BASE_URL=http://localhost:11434/v1\nLLM_API_KEY=ollama\nLLM_MODEL=llama3.2\nTOP_K=4",
     "ollama", ["OLLAMA_BASE_URL=http://localhost:11434/v1", "OLLAMA_MODEL=llama3.2"]),
    (f"LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/\nLLM_API_KEY={SECRET}\nLLM_MODEL=gemini-x",
     "gemini", [f"GEMINI_API_KEY={SECRET}", "GEMINI_MODEL=gemini-x"]),
    (f"LLM_BASE_URL=https://api.groq.com/openai/v1\nLLM_API_KEY={SECRET}\nLLM_MODEL=m",
     "groq", [f"GROQ_API_KEY={SECRET}", "GROQ_MODEL=m"]),
    (f"LLM_BASE_URL=https://example.org/v1\nLLM_API_KEY={SECRET}\nLLM_MODEL=m",
     "custom", ["CUSTOM_BASE_URL=https://example.org/v1", f"CUSTOM_API_KEY={SECRET}", "CUSTOM_MODEL=m"]),
    (f"LLM_PROVIDER=anthropic\nANTHROPIC_API_KEY={SECRET}\nCLAUDE_MODEL=c", "anthropic", [])])
def test_env_translation(old, provider, expected):
    new, notes = mg.migrate_env_text(old)
    assert f"DEFAULT_PROVIDER={provider}" in new
    for line in expected:
        assert line in new.splitlines()
    assert all(not l.startswith("LLM_") for l in new.splitlines() if not l.startswith("#"))
    assert "ANTHROPIC_API_KEY=" not in "".join(notes) and SECRET not in "\n".join(notes)   # secrets never printed
    if "TOP_K=4" in old:
        assert "TOP_K=4" in new.splitlines()                                                   # other settings untouched


def test_env_already_current_is_left_alone():
    text = "DEFAULT_PROVIDER=gemini\nGEMINI_API_KEY=abc\n"
    assert mg.migrate_env_text(text)[0] == text


def test_env_file_roundtrip_and_backup(tmp_path):
    f = tmp_path / ".env"
    f.write_text("LLM_PROVIDER=openai_compat\nLLM_BASE_URL=http://ollama:11434/v1\nLLM_MODEL=llama3.2\n")
    mg.migrate_env(f, write=False)
    assert (tmp_path / ".env.migrated").exists() and "LLM_MODEL=llama3.2" in f.read_text()   # original untouched
    mg.migrate_env(f, write=True)
    assert (tmp_path / ".env.bak").read_text().startswith("LLM_PROVIDER") and "OLLAMA_MODEL=llama3.2" in f.read_text()
