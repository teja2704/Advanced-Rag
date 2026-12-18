"""Retrieval evaluation + threshold calibration (no LLM needed).

  python -m evaluation.run_eval evaluation/questions.json [--owner NAME] [-k 5]

Each question: {"question": ..., "expected_sources": [files], "expected_page": optional int}.
Questions with an empty expected_sources are *unanswerable* and are used to calibrate when the bot should decline.

1. Compares dense / bm25 / hybrid / hybrid+rerank (hit@k and MRR) on your own documents.
2. Suggests MIN_DENSE_SCORE and MIN_BM25_SCORE values that best separate answerable from unanswerable questions.
"""
import argparse
import json
import sys

from app import config
from app.rag import rerank, retriever

MODES = ["dense", "bm25", "hybrid", "hybrid+rerank"]


def load_questions(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def retrieval_report(questions: list[dict], owner: str, k: int) -> list[tuple[str, float, float]]:
    answerable = [q for q in questions if q.get("expected_sources")]
    rows = []
    for mode in MODES:
        hits_n, rr = 0, 0.0
        for q in answerable:
            base = "hybrid" if mode == "hybrid+rerank" else mode
            hits = retriever.retrieve(q["question"], k=config.CANDIDATES, mode=base, owner=owner)
            hits = rerank.rerank(q["question"], hits, k)[0] if mode == "hybrid+rerank" else hits[:k]
            exp, page = set(q["expected_sources"]), q.get("expected_page")
            rank = next((i for i, h in enumerate(hits, 1)
                         if h["source"] in exp and (not page or h["page"] == page)), None)
            hits_n += rank is not None
            rr += 1 / rank if rank else 0
        rows.append((mode, hits_n / len(answerable), rr / len(answerable)))
    return rows


def best_thresholds(answerable: list[tuple[float, float]], unanswerable: list[tuple[float, float]]) -> dict:
    """Each item is (top dense score, top bm25 score) for one question. A question is predicted answerable if
    dense >= td OR bm25 >= tb. Pick (td, tb) maximising balanced accuracy; ties favour recall (never refuse
    answerable questions needlessly), then lower thresholds."""
    ds = sorted({0.0, *(round(d, 3) for d, _ in answerable + unanswerable)})
    bs = sorted({round(b, 3) for _, b in answerable + unanswerable} | {float("inf")})
    best = None
    for td in ds:
        for tb in bs:
            tpr = sum(d >= td or b >= tb for d, b in answerable) / len(answerable)
            tnr = sum(not (d >= td or b >= tb) for d, b in unanswerable) / len(unanswerable)
            key = ((tpr + tnr) / 2, tpr, -td, -(tb if tb != float("inf") else 1e9))
            if best is None or key > best[0]:
                best = (key, {"MIN_DENSE_SCORE": td, "MIN_BM25_SCORE": None if tb == float("inf") else tb,
                              "balanced_accuracy": round((tpr + tnr) / 2, 3), "recall": round(tpr, 3),
                              "refusal_rate": round(tnr, 3)})
    return best[1]


def calibrate(questions: list[dict], owner: str) -> dict | None:
    ans, unans = [], []
    for q in questions:
        d = retriever.dense_search(q["question"], 1, owner)
        b = retriever.bm25_search(q["question"], 1, owner)
        (ans if q.get("expected_sources") else unans).append((d[0]["score"] if d else 0.0,
                                                              b[0]["score"] if b else 0.0))
    if not ans or not unans:
        return None
    return best_thresholds(ans, unans)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="evaluation/questions.json")
    ap.add_argument("--owner", default=config.DEFAULT_OWNER)
    ap.add_argument("-k", type=int, default=config.TOP_K)
    a = ap.parse_args()
    questions = load_questions(a.path)
    if not any(q.get("expected_sources") for q in questions):
        sys.exit("Need at least one answerable question (non-empty expected_sources).")

    print(f"Retrieval quality (k={a.k})\n{'mode':16}{'hit@k':>8}{'MRR':>8}")
    for mode, hit, mrr in retrieval_report(questions, a.owner, a.k):
        print(f"{mode:16}{hit:8.2f}{mrr:8.2f}")

    cal = calibrate(questions, a.owner)
    if cal is None:
        print("\nThreshold calibration skipped: add some unanswerable questions (empty expected_sources).")
        return
    print("\nSuggested decline thresholds (set in .env):")
    print(f"  MIN_DENSE_SCORE={cal['MIN_DENSE_SCORE']}")
    print(f"  MIN_BM25_SCORE={cal['MIN_BM25_SCORE'] if cal['MIN_BM25_SCORE'] is not None else 'unused (dense alone is best)'}")
    print(f"  -> answers {cal['recall']:.0%} of answerable questions, declines {cal['refusal_rate']:.0%} of unanswerable ones")
    print("  (needs both kinds of question; more questions = more reliable thresholds)")


if __name__ == "__main__":
    main()
