"""Optional cross-encoder reranking — the second stage of a two-stage pipeline.

Bi-encoder retrieval (dense or BM25) scores the query and each document
independently, which is fast but leaves precision on the table. A cross-encoder
reads the (query, chunk) pair jointly and scores true relevance, so it is far
more accurate at ordering the final top-k — at the cost of one model forward
pass per candidate. We therefore run it only over the fused candidate pool.

Disabled by default (RERANK_ENABLED) so offline/CI runs never trigger a model
download. The model is loaded lazily and cached on first use.
"""

from src.config import RERANK_MODEL

_MODEL = None


def _get_model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import CrossEncoder
        _MODEL = CrossEncoder(RERANK_MODEL)
    return _MODEL


def rerank(query: str, chunks: list[dict], top_n: int) -> list[dict]:
    """Reorder chunks by cross-encoder relevance and return the top_n.

    Adds a `rerank_score` to each returned chunk. On an empty candidate list the
    call is a no-op.
    """
    if not chunks:
        return chunks
    model = _get_model()
    pairs = [(query, c["text"]) for c in chunks]
    scores = model.predict(pairs)
    for c, s in zip(chunks, scores):
        c["rerank_score"] = round(float(s), 4)
    ranked = sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)
    return ranked[:top_n]
