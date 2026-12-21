"""Run ground-truth retrieval hit-rate, refusal accuracy, and faithfulness regression checks."""

import argparse
import json
from pathlib import Path
import sys

from src.config import settings
from src.rag_service import RagService

ROOT = Path(__file__).resolve().parent.parent
GROUND_TRUTH_PATH = ROOT / "eval" / "ground_truth.jsonl"
SAMPLE_DATA_DIR = ROOT / "sample_data"

GROUP_MAP = {
    "hr_remote_work_policy.md": "all_employees",
    "finance_expense_policy.md": "finance",
    "security_access_policy.md": "engineering",
}


def compute_metrics(service: RagService, dataset_path: Path) -> dict[str, float]:
    rows = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    answerable = [r for r in rows if not r["should_refuse"]]
    unanswerable = [r for r in rows if r["should_refuse"]]

    hits = 0
    faithful = 0
    for item in answerable:
        resp = service.answer(item["question"], user_groups=item["user_groups"])
        sources = {c.source for c in resp.citations}
        if item["expected_source"] in sources:
            hits += 1
        answer_lower = resp.answer.lower()
        if (not resp.refused) and all(kw.lower() in answer_lower for kw in item["expected_keywords"]):
            faithful += 1

    refusal_correct = 0
    for item in unanswerable:
        resp = service.answer(item["question"], user_groups=item["user_groups"])
        if resp.refused:
            refusal_correct += 1

    hit_rate = hits / len(answerable) if answerable else 1.0
    faithfulness = faithful / len(answerable) if answerable else 1.0
    refusal_accuracy = refusal_correct / len(unanswerable) if unanswerable else 1.0

    return {
        "total_cases": float(len(rows)),
        "retrieval_hit_rate": round(hit_rate, 4),
        "answer_faithfulness": round(faithfulness, 4),
        "refusal_accuracy": round(refusal_accuracy, 4),
    }


def format_markdown_summary(
    metrics: dict[str, float],
    *,
    min_hit_rate: float = 0.80,
    min_faithfulness: float = 0.80,
) -> str:
    """Format evaluation metrics as a Markdown table for CI logs or PR comments."""
    rows = [
        (
            "Retrieval Hit Rate",
            f"{metrics['retrieval_hit_rate']:.2%}",
            f">= {min_hit_rate:.2%}",
            "PASS" if metrics["retrieval_hit_rate"] >= min_hit_rate else "FAIL",
        ),
        (
            "Answer Faithfulness",
            f"{metrics['answer_faithfulness']:.2%}",
            f">= {min_faithfulness:.2%}",
            "PASS" if metrics["answer_faithfulness"] >= min_faithfulness else "FAIL",
        ),
        (
            "Refusal Accuracy",
            f"{metrics['refusal_accuracy']:.2%}",
            ">= 100.00%",
            "PASS" if metrics["refusal_accuracy"] >= 1.0 else "FAIL",
        ),
    ]
    lines = [
        f"### RAG Evaluation Summary ({int(metrics['total_cases'])} cases)",
        "",
        "| Metric | Score | Threshold | Status |",
        "| --- | ---: | ---: | :---: |",
    ]
    for name, score, threshold, status in rows:
        lines.append(f"| {name} | {score} | {threshold} | {status} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and grounding quality.")
    parser.add_argument("--min-hit-rate", type=float, default=0.80)
    parser.add_argument("--min-faithfulness", type=float, default=0.80)
    parser.add_argument(
        "--format",
        choices=("json", "markdown"),
        default="json",
        help="Output format for evaluation metrics (default: json).",
    )
    args = parser.parse_args(argv)

    service = RagService(settings=settings)
    service.ingest_directory(SAMPLE_DATA_DIR, group_map=GROUP_MAP)

    metrics = compute_metrics(service, GROUND_TRUTH_PATH)
    if args.format == "markdown":
        print(
            format_markdown_summary(
                metrics,
                min_hit_rate=args.min_hit_rate,
                min_faithfulness=args.min_faithfulness,
            )
        )
    else:
        print(json.dumps(metrics, indent=2))

    if (
        metrics["retrieval_hit_rate"] < args.min_hit_rate
        or metrics["answer_faithfulness"] < args.min_faithfulness
        or metrics["refusal_accuracy"] < 1.0
    ):
        print("FAILED: Evaluation metrics below regression threshold.", file=sys.stderr)
        return 1

    print("PASSED: All RAG regression thresholds met.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
