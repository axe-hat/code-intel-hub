"""Tests for hybrid retrieval — BM25 lexical index, fusion key, and RRF.

Pure functions, no vector store required."""


def test_tokenize_keeps_identifiers_and_dotted_access():
    from src.retrieval.hybrid import tokenize
    toks = tokenize("Call os.path.join and create_app() then check ERR_404")
    assert "os.path.join" in toks
    assert "create_app" in toks
    assert "err_404" in toks


def test_fusion_key_prefers_chunk_id():
    from src.retrieval.hybrid import fusion_key
    item = {"text": "whatever", "metadata": {"chunk_id": "code_flask_42"}}
    assert fusion_key(item) == "code_flask_42"


def test_fusion_key_falls_back_to_text_hash():
    from src.retrieval.hybrid import fusion_key
    a = {"text": "identical passage", "metadata": {}}
    b = {"text": "identical passage", "metadata": {}}
    c = {"text": "different passage", "metadata": {}}
    assert fusion_key(a) == fusion_key(b)      # same text fuses together
    assert fusion_key(a) != fusion_key(c)      # different text stays distinct
    assert fusion_key(a).startswith("h:")


def test_bm25_ranks_exact_symbol_match_first():
    from src.retrieval.hybrid import BM25Index
    idx = BM25Index(
        docs=[
            "the create_app factory builds the flask application",
            "database session management and connection pooling",
            "routing decorators register url rules",
        ],
        metadatas=[{"chunk_id": "a"}, {"chunk_id": "b"}, {"chunk_id": "c"}],
    )
    hits = idx.search("create_app factory", n=3)
    assert hits[0]["metadata"]["chunk_id"] == "a"
    assert all("bm25_score" in h for h in hits)


def test_bm25_where_filter_by_repo():
    from src.retrieval.hybrid import BM25Index
    idx = BM25Index(
        docs=["flask create_app factory", "django create_app helper",
              "unrelated database pooling"],
        metadatas=[{"repo": "flask"}, {"repo": "django"}, {"repo": "flask"}],
    )
    hits = idx.search("create_app", n=5, where={"repo": "flask"})
    assert len(hits) == 1
    assert hits[0]["metadata"]["repo"] == "flask"


def test_bm25_empty_index_returns_empty():
    from src.retrieval.hybrid import BM25Index
    assert BM25Index([], []).search("anything", n=5) == []


def test_rrf_rewards_agreement_across_lists():
    from src.retrieval.hybrid import reciprocal_rank_fusion
    dense = [
        {"text": "x", "metadata": {"chunk_id": "1"}, "score": 0.9},
        {"text": "y", "metadata": {"chunk_id": "2"}, "score": 0.8},
    ]
    bm25 = [
        {"text": "y", "metadata": {"chunk_id": "2"}, "bm25_score": 5.0},
        {"text": "z", "metadata": {"chunk_id": "3"}, "bm25_score": 3.0},
    ]
    fused = reciprocal_rank_fusion([dense, bm25], k=60)
    # chunk 2 appears in both lists -> highest fused score
    assert fused[0]["metadata"]["chunk_id"] == "2"
    assert all("rrf_score" in c for c in fused)


def test_rrf_preserves_dense_score_and_collection():
    from src.retrieval.hybrid import reciprocal_rank_fusion
    dense = [{"text": "y", "metadata": {"chunk_id": "2"}, "score": 0.77,
              "collection": "code"}]
    bm25 = [{"text": "y", "metadata": {"chunk_id": "2"}, "bm25_score": 5.0}]
    fused = reciprocal_rank_fusion([dense, bm25], k=60)
    assert fused[0]["score"] == 0.77
    assert fused[0]["collection"] == "code"


def test_rrf_fuses_sparse_chunks_by_text_hash():
    from src.retrieval.hybrid import reciprocal_rank_fusion
    # no chunk_id (docs/incidents style) -> text hash must still fuse the dup
    dense = [{"text": "same passage", "metadata": {}, "score": 0.5}]
    bm25 = [{"text": "same passage", "metadata": {}, "bm25_score": 2.0}]
    fused = reciprocal_rank_fusion([dense, bm25], k=60)
    assert len(fused) == 1
