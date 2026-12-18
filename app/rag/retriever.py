"""Hybrid retrieval: dense (Chroma) + BM25 (SQLite FTS5), fused with Reciprocal Rank Fusion.
Every query is scoped to an owner and optionally to specific documents."""
from app import config
from app.rag import keyword, store

RRF_K = 60


def _body(text: str) -> str:
    """Strip the '[file | p.3 | heading]' context line added at ingest time."""
    return text.split("\n", 1)[1] if text.startswith("[") and "\n" in text else text


def is_empty(owner: str = config.DEFAULT_OWNER) -> bool:
    return not store.get_collection().get(where={"owner": owner}, limit=1, include=[])["ids"]


def is_small(owner: str = config.DEFAULT_OWNER) -> bool:
    """True if this owner has fewer than SMALL_KB_CHUNKS chunks (cheap: reads at most that many ids).
    Scoped to the owner so other users' documents never change how strict grading is for you."""
    ids = store.get_collection().get(where={"owner": owner}, limit=config.SMALL_KB_CHUNKS, include=[])["ids"]
    return len(ids) < config.SMALL_KB_CHUNKS


def dense_search(query: str, k: int, owner: str = config.DEFAULT_OWNER,
                 sources: list[str] | None = None) -> list[dict]:
    col = store.get_collection()
    n = col.count()
    if n == 0:
        return []
    res = col.query(query_texts=[query], n_results=min(k, n), where=store.where(owner, sources))
    return [{"id": i, "text": d, "meta": m, "score": 1 - dist}
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                     res["metadatas"][0], res["distances"][0])]


def bm25_search(query: str, k: int, owner: str = config.DEFAULT_OWNER,
                sources: list[str] | None = None) -> list[dict]:
    rows = keyword.search(query, owner, k, sources)
    if not rows:
        return []
    data = store.get_collection().get(ids=[i for i, _ in rows], include=["documents", "metadatas"])
    by_id = {i: (d, m) for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])}
    return [{"id": i, "text": by_id[i][0], "meta": by_id[i][1], "score": s} for i, s in rows if i in by_id]


def retrieve(query: str, k: int | None = None, mode: str | None = None,
             owner: str = config.DEFAULT_OWNER, sources: list[str] | None = None) -> list[dict]:
    k = k or config.CANDIDATES
    mode = mode or config.RETRIEVAL_MODE
    lists = []
    if mode in ("dense", "hybrid"):
        lists.append(("dense", dense_search(query, k, owner, sources)))
    if mode in ("bm25", "hybrid"):
        lists.append(("bm25", bm25_search(query, k, owner, sources)))

    fused: dict[str, dict] = {}
    for name, results in lists:
        for rank, r in enumerate(results):
            m = r["meta"]
            e = fused.setdefault(r["id"], {
                "id": r["id"], "text": _body(r["text"]), "_full": r["text"],
                "source": m["source"], "page": m.get("page", 0), "heading": m.get("heading", ""),
                "chunk": m.get("chunk", 0), "dense_score": None, "bm25_score": 0.0, "rrf_score": 0.0})
            e[f"{name}_score"] = round(r["score"], 6)
            e["rrf_score"] += 1 / (RRF_K + rank + 1)
    return sorted(fused.values(), key=lambda h: -h["rrf_score"])[:k]
