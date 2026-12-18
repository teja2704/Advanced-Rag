"""Chunk, embed and index documents (owner-scoped, stable IDs, safe re-ingest)."""
import argparse
import hashlib
import logging
from pathlib import Path

from app import config
from app.rag import keyword, loaders, store
from app.rag.loaders import IngestError  # noqa: F401  (re-exported)

log = logging.getLogger(__name__)
BATCH = 500


def owner_dir(owner: str) -> Path:
    if (not owner or owner in {".", ".."} or Path(owner).name != owner
            or "/" in owner or "\\" in owner):
        raise ValueError("Owner must be a single safe directory name")
    d = config.DOCS_DIR / owner
    d.mkdir(parents=True, exist_ok=True)
    return d


def chunk_text(text: str, size: int | None = None, overlap: int | None = None) -> list[str]:
    """Fixed-size windows that prefer to end on a sentence boundary."""
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    text = " ".join(text.split())
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            floor = start + int(size * 0.6)
            cut = max(text.rfind(s, floor, end) for s in (". ", "? ", "! "))
            if cut != -1:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def ingest_file(path: Path, owner: str = config.DEFAULT_OWNER, name: str | None = None) -> int:
    """Index one file for `owner`, replacing any earlier version of `name`. Returns the chunk count."""
    name = name or path.name
    if path.suffix.lower() not in config.SUPPORTED_EXTENSIONS:
        raise IngestError(f"Unsupported file type: {path.suffix}")
    doc_hash = hashlib.sha256(path.read_bytes()).hexdigest()[:12]

    ids, docs, metas = [], [], []
    for sec in loaders.load_sections(path):
        header = " | ".join([name]
                            + ([f"p.{sec['page']}"] if sec["page"] else [])
                            + ([sec["heading"]] if sec["heading"] else []))
        for chunk in chunk_text(sec["text"]):
            ids.append(f"{owner}:{name}:{len(ids)}")
            docs.append(f"[{header}]\n{chunk}")  # contextualised chunk: header is embedded and keyword-indexed
            metas.append({"owner": owner, "source": name, "page": sec["page"], "heading": sec["heading"],
                          "chunk": len(metas), "doc_hash": doc_hash})
    if not ids:
        raise IngestError("No text could be extracted from this file.")

    col = store.get_collection()
    existing = set(col.get(where=store.where(owner, [name]), include=[])["ids"])
    for i in range(0, len(ids), BATCH):  # upsert first, prune after: a failed embed never loses the old version
        col.upsert(ids=ids[i:i + BATCH], documents=docs[i:i + BATCH], metadatas=metas[i:i + BATCH])
    stale = list(existing - set(ids))
    for i in range(0, len(stale), BATCH):
        col.delete(ids=stale[i:i + BATCH])
    keyword.add(owner, name, ids, docs)
    return len(ids)


def ingest_directory(owner: str = config.DEFAULT_OWNER) -> dict[str, int]:
    results = {}
    for p in sorted(owner_dir(owner).iterdir()):
        if p.is_file() and p.suffix.lower() in config.SUPPORTED_EXTENSIONS:
            try:
                results[p.name] = ingest_file(p, owner)
            except IngestError as e:
                log.warning("Skipped %s: %s", p.name, e)
                results[p.name] = 0
    return results


def list_documents(owner: str = config.DEFAULT_OWNER) -> list[dict]:
    data = store.get_collection().get(where={"owner": owner}, include=["metadatas"])
    docs: dict[str, dict] = {}
    for m in data["metadatas"]:
        d = docs.setdefault(m["source"], {"name": m["source"], "chunks": 0, "version": m.get("doc_hash", "")})
        d["chunks"] += 1
    return sorted(docs.values(), key=lambda d: d["name"])


def delete_document(name: str, owner: str = config.DEFAULT_OWNER) -> None:
    name = Path(name).name
    store.get_collection().delete(where=store.where(owner, [name]))
    keyword.remove(owner, name)
    f = owner_dir(owner) / name
    if f.exists():
        f.unlink()


def ensure_index_synced() -> None:
    """Rebuild the keyword index from Chroma if the two ever disagree (first run, crash, legacy data)."""
    col = store.get_collection()
    if keyword.count() != col.count():
        log.info("Rebuilding keyword index (%d vs %d chunks)", keyword.count(), col.count())
        data = col.get(include=["documents", "metadatas"])
        keyword.rebuild(data["ids"], data["documents"], data["metadatas"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="(Re)index documents stored under data/documents/<owner>/")
    ap.add_argument("--owner", default=config.DEFAULT_OWNER)
    ap.add_argument("--all", action="store_true", help="every owner folder (use after changing EMBEDDING_MODEL)")
    a = ap.parse_args()
    owners = [d.name for d in config.DOCS_DIR.iterdir() if d.is_dir()] if a.all else [a.owner]
    for o in owners:
        for n, c in ingest_directory(o).items():
            print(f"[{o}] {n}: {c} chunks")
