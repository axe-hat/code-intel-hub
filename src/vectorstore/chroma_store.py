"""ChromaDB vector store management with three collections."""

import chromadb
from chromadb.config import Settings
from src.config import CHROMA_PATH, EMBEDDING_MODEL

_client = None
_embedding_fn = None

# Chroma's built-in embedding function is an ONNX export of this model, so it
# is used as-is for the default (no torch import, no extra download). Any other
# EMBEDDING_MODEL is loaded through sentence-transformers.
_CHROMA_DEFAULT_MODEL = "all-MiniLM-L6-v2"

# Similarity space for every collection. Scores are reported as cosine
# similarity, so the index must use cosine distance (Chroma defaults to L2).
DISTANCE_SPACE = "cosine"

COLLECTIONS = {
    "code": "code_chunks",
    "docs": "doc_chunks",
    "incidents": "incident_chunks",
}


def get_client():
    global _client
    if _client is None:
        # Telemetry off: it phones home on every call and, with newer posthog
        # releases, fails on each one, which slows every query.
        _client = chromadb.PersistentClient(
            path=CHROMA_PATH, settings=Settings(anonymized_telemetry=False))
    return _client


def _get_embedding_function():
    """Embedding function honouring EMBEDDING_MODEL (None = Chroma's default)."""
    global _embedding_fn
    if _embedding_fn is None and EMBEDDING_MODEL != _CHROMA_DEFAULT_MODEL:
        from chromadb.utils.embedding_functions import (
            SentenceTransformerEmbeddingFunction,
        )
        _embedding_fn = SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)
    return _embedding_fn


def _collection_kwargs() -> dict:
    kwargs = {"metadata": {"hnsw:space": DISTANCE_SPACE}}
    ef = _get_embedding_function()
    if ef is not None:
        kwargs["embedding_function"] = ef
    return kwargs


def resolve_collection(name: str) -> str:
    """Map a short name (code/docs/incidents) to its Chroma collection name.

    Raises ValueError for anything else, so a typo in a request can never
    create a stray empty collection.
    """
    if name in COLLECTIONS:
        return COLLECTIONS[name]
    if name in COLLECTIONS.values():
        return name
    raise ValueError(
        f"Unknown collection '{name}'. Use one of: {', '.join(COLLECTIONS)}"
    )


def get_collection(name: str):
    """Get or create one of the three known collections."""
    client = get_client()
    collection_name = resolve_collection(name)
    kwargs = _collection_kwargs()
    # Open an existing collection as-is: its distance space is fixed at
    # creation, and passing new metadata to get_or_create would try to change it.
    ef_kwargs = {k: v for k, v in kwargs.items() if k == "embedding_function"}
    try:
        return client.get_collection(collection_name, **ef_kwargs)
    except Exception:
        return client.get_or_create_collection(collection_name, **kwargs)


def distance_space(collection) -> str:
    """The distance function a collection was built with ("l2" if unset)."""
    return (collection.metadata or {}).get("hnsw:space", "l2")


def distance_to_similarity(distance: float, space: str) -> float:
    """Convert a Chroma distance into a cosine-style similarity in [0, 1].

    cosine: distance = 1 - cos.  l2 (squared, on the unit-normalised vectors
    the MiniLM models emit): distance = 2 - 2cos, so cos = 1 - distance / 2.
    Stores built before the cosine switch are still scored correctly.
    """
    if space == "cosine":
        sim = 1.0 - distance
    elif space == "ip":
        sim = 1.0 - distance  # Chroma reports 1 - dot product
    else:
        sim = 1.0 - distance / 2.0
    return round(max(0.0, min(1.0, sim)), 4)


def add_documents(collection_name: str, chunks: list[dict], batch_size: int = 100):
    """Add chunks to a collection in batches."""
    collection = get_collection(collection_name)

    # chunk_id is repo__file__name, which collides when a file defines two
    # objects with the same name (e.g. overloaded `openapi`/`decorator`). Chroma
    # rejects duplicate IDs, and hybrid retrieval keys fusion on chunk_id, so
    # both must be unique. Suffix repeats within this call to guarantee it.
    seen: dict[str, int] = {}

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        ids = []
        documents = []
        metadatas = []

        for j, chunk in enumerate(batch):
            chunk_id = chunk.get("metadata", {}).get("chunk_id", f"chunk_{i + j}")
            if chunk_id in seen:
                seen[chunk_id] += 1
                chunk_id = f"{chunk_id}__{seen[chunk_id]}"
            else:
                seen[chunk_id] = 0
            ids.append(chunk_id)
            documents.append(chunk["text"])

            # ChromaDB metadata must be flat (str, int, float, bool)
            meta = {}
            for k, v in chunk.get("metadata", {}).items():
                if isinstance(v, (str, int, float, bool)):
                    meta[k] = v
                elif isinstance(v, list):
                    meta[k] = ", ".join(str(x) for x in v)
            meta["chunk_id"] = chunk_id  # keep metadata in sync with the unique id
            metadatas.append(meta)

        # upsert, so re-running the build script refreshes chunks instead of
        # silently skipping IDs that already exist
        collection.upsert(ids=ids, documents=documents, metadatas=metadatas)

    return len(chunks)


def collection_stats() -> dict:
    """Get stats for all collections."""
    client = get_client()
    stats = {}
    total = 0

    for key, name in COLLECTIONS.items():
        try:
            col = client.get_collection(name)
            count = col.count()
        except Exception:
            count = 0
        stats[key] = count
        total += count

    stats["total_chunks"] = total
    return stats


def list_repos() -> list[str]:
    """List all repos that have been indexed in the code collection."""
    try:
        col = get_collection("code")
        results = col.get(include=["metadatas"])
        repos = set()
        for meta in results.get("metadatas", []):
            if meta and "repo" in meta:
                repos.add(meta["repo"])
        return sorted(repos)
    except Exception:
        return []


def reset_collection(name: str):
    """Delete and recreate a collection."""
    client = get_client()
    collection_name = resolve_collection(name)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    return client.get_or_create_collection(collection_name, **_collection_kwargs())
