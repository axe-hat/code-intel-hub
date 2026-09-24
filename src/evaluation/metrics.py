"""Evaluation metrics for retrieval quality and answer correctness.

Alongside retrieval metrics this module scores *groundedness* (faithfulness) —
whether an answer's claims are actually supported by the retrieved code and
docs rather than invented. For a code assistant that is the metric that
matters: a confidently hallucinated function signature is worse than an
honest "I don't know". Scoring uses a reference-free lexical proxy rather than
an LLM-as-judge call, so evaluation stays deterministic and runs offline in CI.
"""

import re
import time
from src.retrieval.retriever import retrieve
from src.retrieval.query_router import get_query_category

_WORD = re.compile(r"[a-z0-9_]+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")

# A code-intel citation is a bracketed file path, e.g. [src/api/server.py:10-42].
# Requiring a dot-extension inside the brackets keeps ordinary prose asides
# like "[see below]" from counting as citations.
_CITATION = re.compile(r"\[[^\]\s]*\.[A-Za-z0-9_]+[^\]\s]*\]")

# Minimal stop-word set so overlap reflects real content, not filler.
_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "as",
    "at", "by", "is", "are", "was", "were", "be", "been", "being", "it", "its",
    "this", "that", "these", "those", "from", "has", "have", "had", "will",
    "would", "can", "could", "should", "may", "might", "their", "there", "which",
}


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}


def groundedness(answer: str, context_texts: list[str], threshold: float = 0.5) -> float:
    """Fraction of answer sentences supported by the retrieved context.

    A sentence counts as supported when at least `threshold` of its content
    words also appear in the concatenated context. Sentences carrying no
    content words (headings, bare punctuation) are ignored. Returns 0.0 when
    there is no answer or no context. Higher is better.
    """
    if not answer or not context_texts:
        return 0.0
    ctx = _content_words(" ".join(context_texts))
    if not ctx:
        return 0.0

    sentences = [s for s in _SENT_SPLIT.split(answer) if _content_words(s)]
    if not sentences:
        return 0.0

    supported = 0
    for s in sentences:
        words = _content_words(s)
        if len(words & ctx) / len(words) >= threshold:
            supported += 1
    return supported / len(sentences)


def has_citation(answer: str) -> bool:
    """True if the answer cites at least one file path, e.g. [src/app.py:10-20]."""
    return bool(_CITATION.search(answer or ""))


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
                      repo: str = None, answer: str | None = None) -> dict:
    """Run full evaluation on a single question.

    Pass `answer` (from the QA chain) to score the generated answer: keyword
    recall then reflects what the model actually said, and groundedness plus
    citation presence are reported. Without it the metrics fall back to scoring
    the retrieved context, which measures *retrieval* rather than answer
    quality — so the result records which of the two was scored in
    `scored_against`, and the LLM stays optional for offline/CI runs.
    """
    start = time.time()
    chunks = retrieve(question, repo_filter=repo or None)
    latency = time.time() - start

    context_texts = [c["text"] for c in chunks]
    scored_text = answer if answer is not None else " ".join(context_texts)

    result = {
        "question": question,
        "scored_against": "answer" if answer is not None else "retrieved_context",
        "keyword_recall": round(keyword_recall(scored_text, expected_keywords), 3),
        "file_coverage": round(file_coverage(chunks, expected_files), 3),
        "routing_correct": routing_accuracy(question, expected_category),
        "confidence": round(retrieval_confidence(chunks), 3),
        "diversity": retrieval_diversity(chunks),
        "chunks_retrieved": len(chunks),
        "latency_ms": round(latency * 1000, 1),
    }

    if answer is not None:
        result["groundedness"] = round(groundedness(answer, context_texts), 3)
        result["has_citation"] = has_citation(answer)

    return result
