"""ChromaDB vector store management with three collections."""

import chromadb
from src.config import CHROMA_PATH

_client = None

COLLECTIONS = {
    "code": "code_chunks",
    "docs": "doc_chunks",
    "incidents": "incident_chunks",
}


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=CHROMA_PATH)
    return _client


def get_collection(name: str):
    """Get or create a named collection."""
    client = get_client()
    collection_name = COLLECTIONS.get(name, name)
    return client.get_or_create_collection(collection_name)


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

        collection.add(ids=ids, documents=documents, metadatas=metadatas)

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
    collection_name = COLLECTIONS.get(name, name)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass
    return client.get_or_create_collection(collection_name)
