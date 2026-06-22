"""Multi-collection semantic search with query routing."""

from src.retrieval.query_router import route_query
from src.vectorstore.chroma_store import get_collection, list_repos
from src.config import TOP_K


def retrieve(query: str, n_results: int = None, repo_filter: str = None,
             collection_filter: str = None) -> list[dict]:
    """Search across collections with smart routing.

    Args:
        query: Natural language query
        n_results: Number of results to return (default: TOP_K)
        repo_filter: Optional repo name to filter results
        collection_filter: Force a specific collection instead of routing
    """
    if n_results is None:
        n_results = TOP_K

    if collection_filter:
        collections_to_search = [collection_filter]
    else:
        collections_to_search = route_query(query)

    all_results = []

    for col_name in collections_to_search:
        try:
            collection = get_collection(col_name)
        except Exception:
            continue

        where_filter = None
        if repo_filter:
            where_filter = {"repo": repo_filter}

        try:
            results = collection.query(
                query_texts=[query],
                n_results=min(n_results, collection.count() or n_results),
                where=where_filter if where_filter and collection.count() > 0 else None,
            )
        except Exception:
            continue

        if not results or not results.get("documents"):
            continue

        docs = results["documents"][0]
        metas = results["metadatas"][0] if results.get("metadatas") else [{}] * len(docs)
        distances = results["distances"][0] if results.get("distances") else [0.0] * len(docs)

        for doc, meta, dist in zip(docs, metas, distances):
            score = max(0.0, 1.0 - dist)
            all_results.append({
                "text": doc,
                "metadata": meta or {},
                "score": round(score, 4),
                "collection": col_name,
            })

    # Sort by score descending, return top n
    all_results.sort(key=lambda x: x["score"], reverse=True)
    return all_results[:n_results]


def get_available_repos() -> list[str]:
    """List all repos that have been indexed."""
    return list_repos()
