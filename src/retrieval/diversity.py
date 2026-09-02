"""Maximal Marginal Relevance (MMR) — diversity-aware final selection.

The chunker emits overlapping chunks (CHUNK_OVERLAP), so adjacent passages
share text, and the same symbol often recurs across files. Pure relevance
ranking therefore tends to surface several near-duplicate chunks that say the
same thing, burning the LLM context budget without adding information. MMR
fixes this: it greedily picks the most relevant candidate first, then for every
subsequent pick trades relevance off against similarity to what is already
selected.

    mmr(c) = lambda * relevance(c) - (1 - lambda) * max_sim(c, selected)

Diversity here is measured with token-set Jaccard similarity — cheap, needs no
embeddings, and is a good proxy for the redundancy that overlapping chunks
create. lambda defaults to 0.5 (the canonical balanced value): the top hit is
always kept and genuinely redundant passages get pushed down in favour of
distinct, still-relevant ones.
"""

import re

_WORD = re.compile(r"[a-z0-9_]+")


def _tokens(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def mmr_select(candidates: list[dict], k: int, lambda_: float = 0.5,
               relevance_key: str = "rrf_score") -> list[dict]:
    """Return up to k candidates ordered by Maximal Marginal Relevance.

    `relevance_key` names the score to use as the relevance term (falling back
    to the dense `score` if absent). Relevance values are min-max normalised
    across the candidate pool so the lambda trade-off is scale-independent.
    """
    if k <= 0 or not candidates:
        return []
    if len(candidates) <= 1:
        return candidates[:k]

    rels = [c.get(relevance_key, c.get("score", 0.0)) for c in candidates]
    lo, hi = min(rels), max(rels)
    span = (hi - lo) or 1.0
    norm = [(r - lo) / span for r in rels]
    toks = [_tokens(c.get("text", "")) for c in candidates]

    selected_idx: list[int] = []
    remaining = set(range(len(candidates)))
    while remaining and len(selected_idx) < k:
        best_i, best_score = None, None
        for i in remaining:
            div = max((_jaccard(toks[i], toks[j]) for j in selected_idx),
                      default=0.0)
            score = lambda_ * norm[i] - (1.0 - lambda_) * div
            if best_score is None or score > best_score:
                best_i, best_score = i, score
        selected_idx.append(best_i)
        remaining.discard(best_i)

    return [candidates[i] for i in selected_idx]
