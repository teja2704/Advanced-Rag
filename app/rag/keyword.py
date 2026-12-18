"""Keyword (BM25) search on SQLite FTS5: persistent, scales far beyond in-memory indexes, and
filters by owner/document inside the query. Stemming handles 'refund' vs 'refunds'."""
import re
import sqlite3
from contextlib import closing

from app import config

_STOP = set("a an the of to in on for and or is are was were be been it its this that with as at by from "
            "what which who how why when where do does did can could should would i you we they my your".split())


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"\w+", text.lower()) if t not in _STOP]


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(config.FTS_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS chunks USING fts5("
                 "id UNINDEXED, owner UNINDEXED, source UNINDEXED, text, "
                 "tokenize='porter unicode61 remove_diacritics 2')")
    return conn


def _match_expr(query: str) -> str | None:
    """Build a safe FTS5 expression: every term OR'd, plus exact phrases for codes like XK-7731."""
    terms = list(dict.fromkeys(tokens(query)))
    for w in query.split():
        w = w.strip(".,;:!?()[]{}\"'")
        if re.search(r"[-_/]", w) and re.search(r"\w", w):
            terms.append(w.lower())
    terms = list(dict.fromkeys(terms))
    return " OR ".join('"' + t.replace('"', '""') + '"' for t in terms) if terms else None


def add(owner: str, source: str, ids: list[str], texts: list[str]) -> None:
    with closing(_connect()) as c, c:
        c.execute("DELETE FROM chunks WHERE owner = ? AND source = ?", (owner, source))
        c.executemany("INSERT INTO chunks(id, owner, source, text) VALUES (?, ?, ?, ?)",
                      [(i, owner, source, t) for i, t in zip(ids, texts)])


def remove(owner: str, source: str) -> None:
    with closing(_connect()) as c, c:
        c.execute("DELETE FROM chunks WHERE owner = ? AND source = ?", (owner, source))


def search(query: str, owner: str, k: int, sources: list[str] | None = None) -> list[tuple[str, float]]:
    expr = _match_expr(query)
    if not expr:
        return []
    sql = "SELECT id, bm25(chunks) FROM chunks WHERE chunks MATCH ? AND owner = ?"
    params: list = [expr, owner]
    if sources:
        sql += f" AND source IN ({','.join('?' * len(sources))})"
        params += list(sources)
    sql += " ORDER BY bm25(chunks) LIMIT ?"
    params.append(k)
    with closing(_connect()) as c:
        return [(i, -float(s)) for i, s in c.execute(sql, params)]  # FTS5 bm25: lower (more negative) = better


def count() -> int:
    with closing(_connect()) as c:
        return c.execute("SELECT count(*) FROM chunks").fetchone()[0]


def rebuild(ids: list[str], texts: list[str], metas: list[dict]) -> None:
    """Recreate the whole index from Chroma's contents (startup repair / legacy data)."""
    with closing(_connect()) as c, c:
        c.execute("DELETE FROM chunks")
        c.executemany("INSERT INTO chunks(id, owner, source, text) VALUES (?, ?, ?, ?)",
                      [(i, m.get("owner", config.DEFAULT_OWNER), m["source"], t)
                       for i, t, m in zip(ids, texts, metas)])
