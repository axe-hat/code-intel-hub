#!/usr/bin/env python3
"""Run evaluation pipeline across all curated questions.

By default this scores retrieval only, so it runs with no LLM available.
Pass --with-answers to generate an answer per question and additionally score
groundedness (faithfulness) and citation rate.
"""

import argparse
import json
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.config import DATA_DIR
from src.evaluation.eval_dataset import EVAL_QUESTIONS
from src.evaluation.metrics import evaluate_question

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-answers", action="store_true",
                        help="generate answers via the QA chain and score "
                             "groundedness + citation rate (requires an LLM)")
    args = parser.parse_args()

    print("=" * 60)
    print("Step 5: Running evaluation"
          + (" (with generated answers)" if args.with_answers else ""))
    print("=" * 60)

    if args.with_answers:
        from src.generation.qa_chain import answer_question

    results = []
    for i, q in enumerate(EVAL_QUESTIONS):
        print(f"\n[{i+1}/{len(EVAL_QUESTIONS)}] {q['question'][:60]}...")
        answer = None
        if args.with_answers:
            answer = answer_question(q["question"], repo=q.get("repo"))["answer"]
        result = evaluate_question(
            question=q["question"],
            expected_keywords=q["expected_keywords"],
            expected_files=q["expected_files"],
            expected_category=q["category"],
            repo=q.get("repo"),
            answer=answer,
        )
        results.append(result)
        print(f"  keyword_recall={result['keyword_recall']:.2f}  "
              f"file_coverage={result['file_coverage']:.2f}  "
              f"routing={'OK' if result['routing_correct'] else 'MISS'}  "
              f"diversity={result['diversity']:.2f}  "
              f"latency={result['latency_ms']:.0f}ms")

    # Summary
    avg_recall = sum(r["keyword_recall"] for r in results) / len(results)
    avg_coverage = sum(r["file_coverage"] for r in results) / len(results)
    routing_acc = sum(1 for r in results if r["routing_correct"]) / len(results)
    avg_diversity = sum(r["diversity"] for r in results) / len(results)
    avg_latency = sum(r["latency_ms"] for r in results) / len(results)

    report = {
        "questions_evaluated": len(results),
        "scored_against": results[0]["scored_against"] if results else "n/a",
        "avg_keyword_recall": round(avg_recall, 3),
        "avg_file_coverage": round(avg_coverage, 3),
        "routing_accuracy": round(routing_acc, 3),
        "avg_retrieval_diversity": round(avg_diversity, 3),
        "avg_latency_ms": round(avg_latency, 1),
        "details": results,
    }

    if args.with_answers:
        report["avg_groundedness"] = round(
            sum(r["groundedness"] for r in results) / len(results), 3)
        report["citation_rate"] = round(
            sum(1 for r in results if r["has_citation"]) / len(results), 3)

    out_path = DATA_DIR / "eval_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Keyword Recall:    {avg_recall:.1%}")
    print(f"File Coverage:     {avg_coverage:.1%}")
    print(f"Routing Accuracy:  {routing_acc:.1%}")
    print(f"Retrieval Diversity: {avg_diversity:.2f}")
    if args.with_answers:
        print(f"Groundedness:      {report['avg_groundedness']:.1%}")
        print(f"Citation Rate:     {report['citation_rate']:.1%}")
    print(f"Avg Latency:       {avg_latency:.0f}ms")
    print(f"\nReport saved to {out_path}")
