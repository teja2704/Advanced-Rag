"""Persistent Chroma collection. Every chunk carries an `owner` so users never see each other's data."""
import re

from app import config

_client = None
_client_path = None
_ef = None


def set_embedding_function(ef) -> None:
    """Override the embedding function (used by tests)."""
    global _ef
    _ef = ef


def reset() -> None:
    global _client, _client_path
    _client = _client_path = None


def _collection_name() -> str:
    if config.EMBEDDING_MODEL:  # separate collection per model: vector spaces must never be mixed
        slug = re.sub(r"[^A-Za-z0-9]+", "_", config.EMBEDDING_MODEL).strip("_")[:50]
        return f"documents_{slug}"
    return "documents"


def get_collection():
    global _client, _client_path
    if _client is None or _client_path != config.CHROMA_DIR:
        import chromadb
        _client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        _client_path = config.CHROMA_DIR
    ef = _ef
    if ef is None and config.EMBEDDING_MODEL:
        from app.rag import embeddings
        ef = embeddings.get()
    kwargs = {"embedding_function": ef} if ef is not None else {}
    return _client.get_or_create_collection(
        _collection_name(), metadata={"hnsw:space": "cosine"}, **kwargs)


def where(owner: str, sources: list[str] | None = None) -> dict:
    """Metadata filter: always scoped to the owner, optionally to specific documents."""
    if sources:
        return {"$and": [{"owner": owner}, {"source": {"$in": list(sources)}}]}
    return {"owner": owner}
