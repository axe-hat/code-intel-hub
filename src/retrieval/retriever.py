"""Multi-collection semantic search with query routing and hybrid retrieval.

Pipeline per request:
  1. route the query to one or more collections (code / docs / incidents)
  2. for each collection: pull a dense pool and a BM25 lexical pool, then fuse
     them with Reciprocal Rank Fusion (unless HYBRID_SEARCH is off, in which
     case only the dense pool is used)
  3. merge the fused per-collection lists into one candidate pool
  4. optionally rerank the pool with a cross-encoder (RERANK_ENABLED)
  5. select the final top-n with Maximal Marginal Relevance to drop
     near-duplicate chunks (MMR_ENABLED), else take the top-n by score

Every returned chunk keeps the `collection` tag and a `score` field so the
generation modules (qa_chain, code_explainer, incident_analyzer, onboarding)
keep working unchanged.
"""

from src.retrieval.query_router import route_query
from src.retrieval.diversity import mmr_select
from src.retrieval.hybrid import get_bm25_index, reciprocal_rank_fusion
from src.vectorstore.chroma_store import (
    get_collection, list_repos, resolve_collection, distance_space,
    distance_to_similarity,
)
from src.config import (
    TOP_K, MIN_RELEVANCE_SCORE, HYBRID_SEARCH, RRF_K, CANDIDATE_POOL,
    RERANK_ENABLED, MMR_ENABLED, MMR_LAMBDA,
)


def filter_by_score(chunks: list[dict], min_score: float) -> list[dict]:
    """Drop chunks whose relevance score is below min_score.

    Keeps low-relevance noise out of the LLM context window. A min_score of
    0.0 (the default) is a no-op and preserves the original result set.
    """
    if min_score <= 0.0:
        return chunks
    return [c for c in chunks if c.get("score", 0.0) >= min_score]


def _dense_search(collection, col_name: str, query: str, n: int,
                  where: dict | None) -> list[dict]:
    """Dense vector query against one collection, normalised to chunk dicts."""
    try:
        results = collection.query(
            query_texts=[query],
            n_results=min(n, collection.count() or n),
            where=where if where and collection.count() > 0 else None,
        )
    except Exception:
        return []

    if not results or not results.get("documents"):
        return []

    docs = results["documents"][0]
    metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
    distances = results["distances"][0] if results.get("distances") else [0.0] * len(docs)

    space = distance_space(collection)
    out = []
    for doc, meta, dist in zip(docs, metas, distances):
        out.append({
            "text": doc,
            "metadata": meta or {},
            "score": distance_to_similarity(dist, space),
            "collection": col_name,
        })
    return out


def _search_collection(col_name: str, query: str, where: dict | None) -> list[dict]:
    """Retrieve a fused candidate pool from one collection."""
    try:
        collection = get_collection(col_name)
    except Exception:
        return []

    pool = CANDIDATE_POOL if HYBRID_SEARCH else TOP_K
    dense = _dense_search(collection, col_name, query, pool, where)

    if not HYBRID_SEARCH:
        return dense

    bm25_hits = get_bm25_index(col_name).search(
        query, CANDIDATE_POOL, where=where)
    for hit in bm25_hits:
        hit["collection"] = col_name
        hit.setdefault("score", 0.0)

    fused = reciprocal_rank_fusion([dense, bm25_hits], k=RRF_K)
    for c in fused:
        c.setdefault("collection", col_name)
    return fused


def retrieve(query: str, n_results: int = None, repo_filter: str = None,
             collection_filter: str = None, min_score: float = None) -> list[dict]:
    """Search across collections with smart routing and hybrid fusion.

    Args:
        query: Natural language query
        n_results: Number of results to return (default: TOP_K)
        repo_filter: Optional repo name to filter results
        collection_filter: Force a specific collection instead of routing
        min_score: Drop results below this relevance score (default: MIN_RELEVANCE_SCORE)

    Raises:
        ValueError: if collection_filter is not code, docs or incidents.
    """
    if n_results is None:
        n_results = TOP_K
    if min_score is None:
        min_score = MIN_RELEVANCE_SCORE

    if collection_filter:
        resolve_collection(collection_filter)  # reject unknown names early
        collections_to_search = [collection_filter]
    else:
        collections_to_search = route_query(query)

    where_filter = {"repo": repo_filter} if repo_filter else None

    all_results = []
    for col_name in collections_to_search:
        all_results.extend(_search_collection(col_name, query, where_filter))

    # Rank the merged candidate pool: hybrid path ranks by fused RRF score,
    # dense-only path by cosine score.
    rank_key = "rrf_score" if HYBRID_SEARCH else "score"
    all_results.sort(key=lambda x: x.get(rank_key, x.get("score", 0.0)), reverse=True)
    all_results = filter_by_score(all_results, min_score)

    if RERANK_ENABLED and all_results:
        from src.retrieval.reranker import rerank
        all_results = rerank(query, all_results, top_n=max(n_results * 2, n_results))
        rank_key = "rerank_score"

    if MMR_ENABLED:
        return mmr_select(all_results, k=n_results, lambda_=MMR_LAMBDA,
                          relevance_key=rank_key)
    return all_results[:n_results]


def get_available_repos() -> list[str]:
    """List all repos that have been indexed."""
    return list_repos()
