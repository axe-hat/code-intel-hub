"""Tests for evaluation metrics — pure functions, no retrieval required."""


def test_retrieval_diversity_all_identical_is_zero():
    from src.evaluation.metrics import retrieval_diversity
    chunks = [{"text": "the same exact passage here"} for _ in range(3)]
    assert retrieval_diversity(chunks) == 0.0


def test_retrieval_diversity_all_distinct_is_high():
    from src.evaluation.metrics import retrieval_diversity
    chunks = [
        {"text": "alpha beta gamma"},
        {"text": "delta epsilon zeta"},
        {"text": "eta theta iota"},
    ]
    assert retrieval_diversity(chunks) == 1.0


def test_retrieval_diversity_single_chunk_is_one():
    from src.evaluation.metrics import retrieval_diversity
    assert retrieval_diversity([{"text": "only one"}]) == 1.0
    assert retrieval_diversity([]) == 1.0


def test_retrieval_diversity_partial_overlap_between_bounds():
    from src.evaluation.metrics import retrieval_diversity
    chunks = [
        {"text": "shared token unique_a"},
        {"text": "shared token unique_b"},
    ]
    d = retrieval_diversity(chunks)
    assert 0.0 < d < 1.0


def test_keyword_recall_no_keywords_is_one():
    from src.evaluation.metrics import keyword_recall
    assert keyword_recall("anything", []) == 1.0


def test_file_coverage_partial():
    from src.evaluation.metrics import file_coverage
    sources = [{"metadata": {"file_path": "src/app.py"}}]
    assert file_coverage(sources, ["app.py", "missing.py"]) == 0.5
