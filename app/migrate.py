"""Safe migration from earlier versions of this project (flat documents folder, chunks without an owner).

  python -m app.migrate --dry-run            # show what would happen, change nothing
  python -m app.migrate                      # back up, move files, re-index, clean up
  python -m app.migrate --owner alice        # give the old documents to a specific user
  python -m app.migrate --env [.env] [--write]   # translate old .env variable names (never prints secrets)

Stop the app before migrating. The migration is idempotent: running it twice is harmless, and if it is interrupted
you can simply run it again. Old chunks are deleted only AFTER their document was re-indexed successfully; chunks
whose file is missing or unreadable are kept and adopted in place, so nothing is lost.
"""
import argparse
import datetime
import hashlib
import logging
import re
import shutil
from pathlib import Path

from app import config
from app.rag import ingest, keyword, store

log = logging.getLogger("migrate")
BATCH = 500


# ------------------------------------------------------------------ data
def _legacy_chunks(col) -> dict[str, list[str]]:
    """source -> ids of chunks that have no owner metadata (written by older versions)."""
    data = col.get(include=["metadatas"])
    legacy: dict[str, list[str]] = {}
    for i, m in zip(data["ids"], data["metadatas"]):
        if "owner" not in m:
            legacy.setdefault(m["source"], []).append(i)
    return legacy


def _flat_files() -> list[Path]:
    return sorted(p for p in config.DOCS_DIR.iterdir()
                  if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS)


def _backup() -> Path:
    dest = config.DATA_DIR / f"backup-{datetime.datetime.now():%Y%m%d-%H%M%S-%f}"
    dest.mkdir(parents=True)
    for sub in ("chroma", "documents"):
        src = config.DATA_DIR / sub
        if src.exists():
            shutil.copytree(src, dest / sub)
    return dest


def migrate(owner: str = config.DEFAULT_OWNER, dry_run: bool = False, make_backup: bool = True) -> dict:
    # A preview should not create a Chroma collection or database file.
    db_file = config.CHROMA_DIR / "chroma.sqlite3"
    col = store.get_collection() if db_file.exists() else None
    legacy = _legacy_chunks(col) if col is not None else {}
    files = _flat_files()
    folder = config.DOCS_DIR / owner
    owner_files = sorted(p for p in folder.iterdir()
                         if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS) if folder.exists() else []
    indexed_hashes: dict[str, str] = {}
    if col is not None:
        data = col.get(where={"owner": owner}, include=["metadatas"])
        for meta in data["metadatas"]:
            indexed_hashes[meta["source"]] = meta.get("doc_hash", "")
    pending_owner_files = {
        p.name for p in owner_files
        if not indexed_hashes.get(p.name)
        or indexed_hashes[p.name] != hashlib.sha256(p.read_bytes()).hexdigest()[:12]
    }
    sources = sorted(set(legacy) | {f.name for f in files} | pending_owner_files)
    report = {"sources": sources, "moved": [], "reindexed": {}, "adopted": {}, "failed": {},
              "backup": None, "dry_run": dry_run}
    if not sources:
        return report
    if dry_run:
        return report

    if make_backup:
        report["backup"] = str(_backup())
    folder = ingest.owner_dir(owner)
    if col is None:
        col = store.get_collection()

    for f in files:  # 1. move flat files into the owner's folder
        dest = folder / f.name
        if dest.exists():
            log.warning("%s already exists in %s; leaving the old copy where it is", f.name, folder)
            continue
        shutil.move(str(f), str(dest))
        report["moved"].append(f.name)

    for name in sources:  # 2. re-index each document with the current pipeline
        path = folder / name
        ids = legacy.get(name, [])
        if path.exists():
            try:
                n = ingest.ingest_file(path, owner=owner, name=name)
                report["reindexed"][name] = n
                for i in range(0, len(ids), BATCH):  # 3. only now remove the superseded chunks
                    col.delete(ids=ids[i:i + BATCH])
                continue
            except ingest.IngestError as e:
                report["failed"][name] = str(e)
        if ids:  # no file, or it can't be re-read: keep the existing chunks and give them an owner
            for i in range(0, len(ids), BATCH):
                batch = ids[i:i + BATCH]
                metas = col.get(ids=batch, include=["metadatas"])["metadatas"]
                col.update(ids=batch, metadatas=[{**m, "owner": owner, "page": m.get("page", 0),
                                                  "heading": m.get("heading", "")} for m in metas])
            report["adopted"][name] = len(ids)

    data = col.get(include=["documents", "metadatas"])  # 4. keyword index always mirrors Chroma afterwards
    keyword.rebuild(data["ids"], data["documents"], data["metadatas"])
    return report


# ------------------------------------------------------------------ .env
_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def _clean(v: str) -> str:
    v = re.sub(r"\s+#.*$", "", v).strip()
    return v[1:-1] if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'" else v


def migrate_env_text(text: str) -> tuple[str, list[str]]:
    """Translate the old single-provider variables (LLM_*) to the new per-provider ones.
    Returns (new file text, human-readable notes without any secret values)."""
    old: dict[str, str] = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m and not line.lstrip().startswith("#"):
            old[m.group(1)] = _clean(m.group(2))
    legacy_keys = [k for k in ("LLM_PROVIDER", "LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL") if k in old]
    if not legacy_keys:
        return text, ["Nothing to translate: no old LLM_* variables found."]

    provider, base = old.get("LLM_PROVIDER", "").lower(), old.get("LLM_BASE_URL", "")
    key, model = old.get("LLM_API_KEY", ""), old.get("LLM_MODEL", "")
    add: dict[str, str] = {}
    if provider == "anthropic":
        name = "anthropic"
    elif not base or "11434" in base or "ollama" in base:
        name = "ollama"
        if base:
            add["OLLAMA_BASE_URL"] = base
        if model:
            add["OLLAMA_MODEL"] = model
    else:
        table = [("generativelanguage.googleapis.com", "gemini", "GEMINI_API_KEY", "GEMINI_MODEL"),
                 ("groq.com", "groq", "GROQ_API_KEY", "GROQ_MODEL"),
                 ("openrouter.ai", "openrouter", "OPENROUTER_API_KEY", "OPENROUTER_MODEL"),
                 ("huggingface.co", "huggingface", "HF_TOKEN", "HF_MODEL")]
        for needle, name, k_env, m_env in table:
            if needle in base:
                if key:
                    add[k_env] = key
                if model:
                    add[m_env] = model
                break
        else:
            name = "custom"
            add.update({"CUSTOM_BASE_URL": base, "CUSTOM_API_KEY": key, "CUSTOM_MODEL": model})
    add = {k: v for k, v in add.items() if v and k not in old}
    add["DEFAULT_PROVIDER"] = old.get("DEFAULT_PROVIDER", name)

    lines = [f"# (migrated) {l}" if _LINE.match(l) and _LINE.match(l).group(1) in legacy_keys
             and not l.lstrip().startswith("#") else l for l in text.splitlines()]
    out = "\n".join(lines).rstrip("\n") + "\n\n# --- added by python -m app.migrate --env ---\n"
    out += "".join(f"{k}={v}\n" for k, v in add.items())
    notes = [f"Detected provider: {name}", f"Commented out old variables: {', '.join(legacy_keys)}",
             f"Added: {', '.join(add)}"]
    return out, notes


def migrate_env(path: Path, write: bool) -> list[str]:
    new_text, notes = migrate_env_text(path.read_text(encoding="utf-8"))
    if write:
        backup = path.with_name(path.name + ".bak")
        if backup.exists():
            backup = path.with_name(path.name + f".{datetime.datetime.now():%Y%m%d-%H%M%S-%f}.bak")
        shutil.copy2(path, backup)
        path.write_text(new_text, encoding="utf-8")
        notes.append(f"Updated {path} (original saved as {backup.name})")
    else:
        target = path.with_name(path.name + ".migrated")
        if target.exists():
            target = path.with_name(path.name + f".{datetime.datetime.now():%Y%m%d-%H%M%S-%f}.migrated")
        target.write_text(new_text, encoding="utf-8")
        notes.append(f"Wrote {target}. Review it, then rerun with --write (or rename it to {path.name}).")
    return notes


# ------------------------------------------------------------------ CLI
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner", default=config.DEFAULT_OWNER, help="user who will own the old documents")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--env", nargs="?", const=".env", metavar="PATH", help="translate an old .env file instead")
    ap.add_argument("--write", action="store_true", help="with --env: replace the file (original kept as .bak)")
    a = ap.parse_args()

    if a.env:
        for note in migrate_env(Path(a.env), a.write):
            print(note)
        return
    if config.EMBEDDING_MODEL:
        print("Note: EMBEDDING_MODEL is set, so old chunks (made with the default model) live in a different "
              "collection. Documents are re-indexed from their files; chunks without files are not carried over.")
    r = migrate(a.owner, a.dry_run, not a.no_backup)
    if not r["sources"]:
        print("Nothing to migrate: no legacy documents or chunks found.")
        return
    print(("DRY RUN, nothing changed. " if r["dry_run"] else "") + f"Documents found: {', '.join(r['sources'])}")
    if r["dry_run"]:
        return
    print(f"Backup: {r['backup']}\nMoved files: {len(r['moved'])}")
    for n, c in r["reindexed"].items():
        print(f"  re-indexed {n}: {c} chunks")
    for n, c in r["adopted"].items():
        print(f"  kept existing {n}: {c} chunks (file missing or unreadable)")
    for n, why in r["failed"].items():
        print(f"  note on {n}: {why}")
    print("Done. Start the app and check that your documents appear.")


if __name__ == "__main__":
    main()
