"""Evaluation metrics for retrieval quality and answer correctness."""

import re
import time
from src.retrieval.retriever import retrieve
from src.retrieval.query_router import get_query_category

_WORD = re.compile(r"[a-z0-9_]+")


def keyword_recall(answer: str, expected_keywords: list[str]) -> float:
    """What fraction of expected keywords appear in the answer?"""
    if not expected_keywords:
        return 1.0
    answer_lower = answer.lower()
    found = sum(1 for kw in expected_keywords if kw.lower() in answer_lower)
    return found / len(expected_keywords)


def file_coverage(sources: list[dict], expected_files: list[str]) -> float:
    """What fraction of expected files appear in the retrieved sources?"""
    if not expected_files:
        return 1.0

    retrieved_files = set()
    for s in sources:
        fp = s.get("file_path", s.get("metadata", {}).get("file_path", ""))
        retrieved_files.add(fp.lower())

    found = 0
    for ef in expected_files:
        ef_lower = ef.lower()
        if any(ef_lower in rf for rf in retrieved_files):
            found += 1

    return found / len(expected_files)


def routing_accuracy(query: str, expected_category: str) -> bool:
    """Did the query router pick the correct primary collection?"""
    predicted = get_query_category(query)
    category_map = {"code_qa": "code", "docs": "docs", "incident": "incidents"}
    expected = category_map.get(expected_category, expected_category)
    return predicted == expected


def retrieval_confidence(chunks: list[dict]) -> float:
    """Average retrieval score across returned chunks."""
    if not chunks:
        return 0.0
    scores = [c.get("score", 0.0) for c in chunks]
    return sum(scores) / len(scores)


def retrieval_diversity(chunks: list[dict]) -> float:
    """How non-redundant is the returned chunk set? (0 = all duplicates, 1 = all distinct)

    Computed as 1 - mean pairwise token-set Jaccard similarity across the
    chunks. This is the metric MMR is designed to lift: overlapping chunks and
    the same symbol recurring across files drag it down, so it surfaces whether
    diversity selection is actually widening the evidence the LLM sees.
    """
    if len(chunks) < 2:
        return 1.0
    toks = [set(_WORD.findall(c.get("text", "").lower())) for c in chunks]
    sims, pairs = 0.0, 0
    for i in range(len(toks)):
        for j in range(i + 1, len(toks)):
            a, b = toks[i], toks[j]
            union = a | b
            sims += (len(a & b) / len(union)) if union else 0.0
            pairs += 1
    return round(1.0 - sims / pairs, 3) if pairs else 1.0


def evaluate_question(question: str, expected_keywords: list[str],
                      expected_files: list[str], expected_category: str,
                      repo: str = None) -> dict:
    """Run full evaluation on a single question."""
    start = time.time()
    chunks = retrieve(question, repo_filter=repo or None)
    latency = time.time() - start

    # Simulate answer from chunk texts for keyword eval
    answer_text = " ".join(c["text"] for c in chunks)

    return {
        "question": question,
        "keyword_recall": round(keyword_recall(answer_text, expected_keywords), 3),
        "file_coverage": round(file_coverage(chunks, expected_files), 3),
        "routing_correct": routing_accuracy(question, expected_category),
        "confidence": round(retrieval_confidence(chunks), 3),
        "diversity": retrieval_diversity(chunks),
        "chunks_retrieved": len(chunks),
        "latency_ms": round(latency * 1000, 1),
    }
