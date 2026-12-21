"""Unit tests for Markdown summary output in eval/run_eval.py."""

from eval.run_eval import format_markdown_summary


def test_format_markdown_summary_passing():
    metrics = {
        "total_cases": 10.0,
        "retrieval_hit_rate": 0.9,
        "answer_faithfulness": 0.85,
        "refusal_accuracy": 1.0,
    }
    table = format_markdown_summary(metrics, min_hit_rate=0.80, min_faithfulness=0.80)
    assert "### RAG Evaluation Summary (10 cases)" in table
    assert "| Metric | Score | Threshold | Status |" in table
    assert "| Retrieval Hit Rate | 90.00% | >= 80.00% | PASS |" in table
    assert "| Answer Faithfulness | 85.00% | >= 80.00% | PASS |" in table
    assert "| Refusal Accuracy | 100.00% | >= 100.00% | PASS |" in table


def test_format_markdown_summary_marks_failing_metrics():
    metrics = {
        "total_cases": 4.0,
        "retrieval_hit_rate": 0.5,
        "answer_faithfulness": 0.9,
        "refusal_accuracy": 0.75,
    }
    table = format_markdown_summary(metrics, min_hit_rate=0.80, min_faithfulness=0.80)
    assert "| Retrieval Hit Rate | 50.00% | >= 80.00% | FAIL |" in table
    assert "| Answer Faithfulness | 90.00% | >= 80.00% | PASS |" in table
    assert "| Refusal Accuracy | 75.00% | >= 100.00% | FAIL |" in table
