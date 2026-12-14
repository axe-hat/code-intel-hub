"""Hybrid retrieval — sparse BM25 lexical search fused with dense vector search.

Dense (embedding) retrieval captures semantic similarity but is weak on the
exact terminology that dominates source code, docs and incident reports:
function and class names, error codes, config keys, stack-trace symbols and
CLI flags. BM25 lexical scoring nails those. Fusing both ranked lists with
Reciprocal Rank Fusion (RRF) gives the best of both without having to reconcile
incompatible score scales — RRF operates on ranks, not raw scores.

The BM25 index is built lazily from whatever is already in a Chroma collection
and cached until that collection's size changes, so no extra store is
introduced and ingestion stays the single source of truth. There is one index
per collection (code / docs / incidents).
"""

import hashlib
import re

from rank_bm25 import BM25Okapi

from src.vectorstore.chroma_store import get_collection

# Keep dotted identifiers (app.config.get), snake_case and error codes intact so
# lexical matching lands on the exact symbol a developer typed in the query.
_TOKEN = re.compile(r"[a-z0-9_]+(?:\.[a-z0-9_]+)*")

# module-level cache: collection_name -> ((collection_id, chunk_count), BM25Index)
# The id changes when a collection is reset, so a rebuilt store with the same
# chunk count never serves a stale index.
_INDEX_CACHE: dict[str, tuple[tuple[str, int], "BM25Index"]] = {}


def tokenize(text: str) -> list[str]:
    """Lowercase tokenizer that keeps identifiers, snake_case and dotted
    attribute access (e.g. "os.path.join") together as single terms."""
    return _TOKEN.findall(text.lower())


def fusion_key(item: dict) -> str:
    """Stable identity for an item across the dense and BM25 lists.

    Prefers the chunk_id written at ingestion; docs/incident chunks whose
    metadata is sparse fall back to a hash of the text so the same passage
    still fuses across retrievers instead of being double-counted.
    """
    cid = item.get("metadata", {}).get("chunk_id")
    if cid:
        return str(cid)
    return "h:" + hashlib.md5(item.get("text", "").encode("utf-8")).hexdigest()[:12]


class BM25Index:
    """In-memory BM25 index over the documents in a Chroma collection."""

    def __init__(self, docs: list[str], metadatas: list[dict]):
        self.docs = docs
        self.metadatas = metadatas
        self._bm25 = BM25Okapi([tokenize(d) for d in docs]) if docs else None

    def search(self, query: str, n: int, where: dict | None = None) -> list[dict]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        out = []
        for i in order:
            if scores[i] <= 0:
                break
            meta = self.metadatas[i] or {}
            if where and not _matches(meta, where):
                continue
            out.append({
                "text": self.docs[i],
                "metadata": meta,
                "bm25_score": round(float(scores[i]), 4),
            })
            if len(out) >= n:
                break
        return out


def _matches(meta: dict, where: dict) -> bool:
    """Equality filter matching the dense path's `where` semantics (repo)."""
    return all(meta.get(k) == v for k, v in where.items())


def get_bm25_index(collection_name: str) -> BM25Index:
    collection = get_collection(collection_name)
    version = (str(collection.id), collection.count())
    cached = _INDEX_CACHE.get(collection_name)
    if cached and cached[0] == version:
        return cached[1]

    data = collection.get(include=["documents", "metadatas"])
    index = BM25Index(data.get("documents") or [], data.get("metadatas") or [])
    _INDEX_CACHE[collection_name] = (version, index)
    return index


def reciprocal_rank_fusion(ranked_lists: list[list[dict]], k: int = 60) -> list[dict]:
    """Fuse ranked result lists into one, ranked by summed RRF score.

    RRF score for a document = sum over lists of 1 / (k + rank), where rank is
    the 0-based position in that list. `k` dampens the influence of very high
    ranks; 60 is the value from the original Cormack et al. paper and the
    de-facto default across vector databases. Parameter-free w.r.t. the
    underlying scores, so dense cosine and BM25 magnitudes never have to be
    normalised against each other.
    """
    fused: dict[str, dict] = {}
    for ranked in ranked_lists:
        for rank, item in enumerate(ranked):
            key = fusion_key(item)
            entry = fused.get(key)
            if entry is None:
                entry = dict(item)
                entry["rrf_score"] = 0.0
                fused[key] = entry
            else:
                # carry the dense similarity + collection tag through so
                # confidence display and downstream consumers keep working
                if "score" not in entry and "score" in item:
                    entry["score"] = item["score"]
                if "collection" not in entry and "collection" in item:
                    entry["collection"] = item["collection"]
            entry["rrf_score"] += 1.0 / (k + rank + 1)

    return sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
