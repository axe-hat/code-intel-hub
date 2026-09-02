"""Tests for MMR diversity selection — pure functions, no store needed."""


def test_diversity_module_imports():
    from src.retrieval.diversity import mmr_select
    assert callable(mmr_select)


def test_mmr_drops_near_duplicates():
    """When diversity is weighted, a distinct still-relevant chunk beats a
    near-duplicate of the already-selected top hit."""
    from src.retrieval.diversity import mmr_select
    candidates = [
        {"text": "the create_app factory builds the flask application object", "rrf_score": 0.90},
        {"text": "the create_app factory builds the flask application instance", "rrf_score": 0.88},
        {"text": "connection pooling recycles database sessions on teardown", "rrf_score": 0.80},
    ]
    picked = mmr_select(candidates, k=2, lambda_=0.3)
    texts = [c["text"] for c in picked]
    assert texts[0] == candidates[0]["text"]      # top relevance kept first
    assert candidates[2]["text"] in texts          # diverse chunk beats the dup
    assert candidates[1]["text"] not in texts      # near-duplicate dropped


def test_mmr_lambda_one_is_pure_relevance():
    from src.retrieval.diversity import mmr_select
    candidates = [
        {"text": "alpha beta", "rrf_score": 0.2},
        {"text": "alpha beta gamma", "rrf_score": 0.9},
        {"text": "delta epsilon", "rrf_score": 0.5},
    ]
    picked = mmr_select(candidates, k=3, lambda_=1.0)
    scores = [c["rrf_score"] for c in picked]
    assert scores == sorted(scores, reverse=True)


def test_mmr_falls_back_to_score_key():
    from src.retrieval.diversity import mmr_select
    candidates = [
        {"text": "one two three", "score": 0.9},
        {"text": "four five six", "score": 0.4},
    ]
    picked = mmr_select(candidates, k=1, lambda_=0.7)
    assert picked[0]["text"] == "one two three"


def test_mmr_edge_cases():
    from src.retrieval.diversity import mmr_select
    assert mmr_select([], k=5) == []
    assert mmr_select([{"text": "x", "rrf_score": 1.0}], k=0) == []
    one = [{"text": "x", "rrf_score": 1.0}]
    assert mmr_select(one, k=5) == one


def test_mmr_never_returns_more_than_k():
    from src.retrieval.diversity import mmr_select
    candidates = [{"text": f"chunk number {i}", "rrf_score": i / 10} for i in range(10)]
    assert len(mmr_select(candidates, k=3)) == 3
