from evaluation import run_answer_eval as ae
from evaluation import run_eval as ev
from app.rag import graph, ingest


def test_threshold_calibration_separates_classes():
    answerable = [(0.62, 0.0), (0.55, 0.0), (0.31, 0.0), (0.12, 4.2)]   # last one only has a keyword hit
    unanswerable = [(0.18, 0.0), (0.22, 0.1), (0.05, 0.0)]
    cal = ev.best_thresholds(answerable, unanswerable)
    assert cal["balanced_accuracy"] == 1.0 and 0.22 < cal["MIN_DENSE_SCORE"] <= 0.31
    assert cal["MIN_BM25_SCORE"] is not None and 0.1 < cal["MIN_BM25_SCORE"] <= 4.2


def test_retrieval_report_runs_on_real_index(kb):
    (kb / "a.txt").write_text("Refunds are accepted within 30 days.")
    (kb / "b.txt").write_text("Shipping takes five working days.")
    (kb / "c.txt").write_text("Our office is in Hyderabad.")
    for n in ("a.txt", "b.txt", "c.txt"):
        ingest.ingest_file(kb / n)
    rows = ev.retrieval_report([{"question": "refund within days", "expected_sources": ["a.txt"]}], "default", 3)
    assert [r[0] for r in rows] == ev.MODES and rows[2][1] == 1.0
    cal = ev.calibrate([{"question": "refund within days", "expected_sources": ["a.txt"]},
                        {"question": "capital of France", "expected_sources": []}], "default")
    assert cal and cal["balanced_accuracy"] == 1.0


def test_answer_checks_and_summary():
    q = {"question": "refund window?", "expected_sources": ["a.txt"], "must_include": ["30 days"]}
    good = {"answer": "It is 30 days [1].", "sources": [{"source": "a.txt", "cited": True}]}
    row = ae.check_answer(q, good)
    assert row["refusal_ok"] and row["source_hit"] and row["cited"] and row["must_include_ok"]
    refused = ae.check_answer(q, {"answer": graph.NO_INFO, "sources": []})
    assert refused["refusal_ok"] is False and refused["source_hit"] is False
    unans = ae.check_answer({"question": "x", "expected_sources": []}, {"answer": graph.NO_INFO, "sources": []})
    assert unans["refusal_ok"] is True

    rows = [{**row, "judge": {"faithful": True, "relevance": 5, "completeness": 4}},
            {**refused, "judge": {"faithful": False, "relevance": 3, "completeness": 2}}]
    s = ae.summarize(rows)
    assert s["faithful"] == 0.5 and s["relevance_avg"] == 4.0 and s["refusal_correct"] == 0.5


def test_judge_json_parsing_is_forgiving():
    assert ae.parse_json('Sure!\n```json\n{"faithful": true, "relevance": 5}\n```') == {"faithful": True, "relevance": 5}
    assert ae.parse_json("no json here") is None
    assert ae.parse_json("{broken") is None
