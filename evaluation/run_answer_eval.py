"""End-to-end answer quality: runs the full pipeline on your questions, then checks
  - refusal correctness (answers answerable questions, declines unanswerable ones)
  - source hit (the expected document was retrieved) and that the answer cites something
  - must_include phrases (exact facts the answer has to contain)
  - LLM-as-judge: faithfulness (supported by the excerpts), relevance and completeness (1-5)

  python -m evaluation.run_answer_eval evaluation/questions.json --provider gemini --judge-provider gemini

Use a strong model as judge; a weak local judge gives noisy scores.
"""
import argparse
import json
import re

from app import config
from app.llm import complete
from app.rag import graph

JUDGE_SYSTEM = ("You are a strict evaluator of retrieval-augmented answers. Judge ONLY against the excerpts "
                "provided. Reply with a single JSON object and nothing else.")
JUDGE_PROMPT = """Question: {question}

Excerpts:
{excerpts}

Answer to evaluate:
{answer}

Return JSON: {{"faithful": true/false (every claim is supported by the excerpts), "relevance": 1-5 (answers the question),
"completeness": 1-5 (covers what the excerpts allow), "reason": "one short sentence"}}"""
REFUSALS = (graph.NO_INFO, graph.NO_DOCS)
REFUSAL_PHRASES = ("don't have enough information", "do not have enough information", "not enough information")


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        return None


def is_refusal(answer: str) -> bool:
    low = answer.lower()
    return answer in REFUSALS or any(p in low for p in REFUSAL_PHRASES)


def check_answer(q: dict, result: dict) -> dict:
    expected = set(q.get("expected_sources", []))
    answerable = bool(expected)
    refused = is_refusal(result["answer"])
    return {
        "question": q["question"], "answerable": answerable,
        "refusal_ok": refused != answerable,
        "source_hit": (any(s["source"] in expected for s in result["sources"]) if answerable else None),
        "cited": (any(s["cited"] for s in result["sources"]) if answerable and not refused else None),
        "must_include_ok": (all(t.lower() in result["answer"].lower() for t in q["must_include"])
                            if q.get("must_include") else None),
    }


def judge(q: dict, result: dict, provider: str | None, model: str | None) -> dict | None:
    excerpts = "\n\n".join(f"[{s['id']}] ({s['source']}) {s['text']}" for s in result["sources"])
    out = complete(JUDGE_SYSTEM, [{"role": "user", "content": JUDGE_PROMPT.format(
        question=q["question"], excerpts=excerpts, answer=result["answer"])}],
        provider=provider, model=model, max_tokens=300, temperature=0)
    return parse_json(out)


def summarize(rows: list[dict]) -> dict:
    def rate(key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    def mean(key):
        vals = [r["judge"][key] for r in rows if r.get("judge") and isinstance(r["judge"].get(key), (int, float))]
        return round(sum(vals) / len(vals), 2) if vals else None

    faithful = [r["judge"]["faithful"] for r in rows if r.get("judge") and "faithful" in r["judge"]]
    return {"questions": len(rows), "refusal_correct": rate("refusal_ok"), "source_hit": rate("source_hit"),
            "cited": rate("cited"), "must_include": rate("must_include_ok"),
            "faithful": round(sum(bool(f) for f in faithful) / len(faithful), 3) if faithful else None,
            "relevance_avg": mean("relevance"), "completeness_avg": mean("completeness")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?", default="evaluation/questions.json")
    ap.add_argument("--owner", default=config.DEFAULT_OWNER)
    ap.add_argument("--provider")
    ap.add_argument("--model")
    ap.add_argument("--judge-provider")
    ap.add_argument("--judge-model")
    ap.add_argument("--no-judge", action="store_true")
    a = ap.parse_args()

    rows = []
    for q in json.load(open(a.path, encoding="utf-8")):
        result = graph.run(q["question"], provider=a.provider, model=a.model, owner=a.owner)
        row = check_answer(q, result)
        if not a.no_judge and row["answerable"] and not is_refusal(result["answer"]):
            row["judge"] = judge(q, result, a.judge_provider or a.provider, a.judge_model or a.model)
        rows.append(row)
        flags = [k for k in ("refusal_ok", "source_hit", "cited", "must_include_ok") if row.get(k) is False]
        print(f"{'FAIL' if flags else 'ok  '} {q['question'][:70]}  {('-> ' + ', '.join(flags)) if flags else ''}"
              f"{'  judge=' + json.dumps(row['judge']) if row.get('judge') else ''}")
    print("\nSummary:", json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()
