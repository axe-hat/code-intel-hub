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


def test_groundedness_fully_supported_answer_is_one():
    from src.evaluation.metrics import groundedness
    context = ["def retry_request(session, attempts): backoff exponential delay"]
    answer = "The retry_request helper applies exponential backoff delay."
    assert groundedness(answer, context) == 1.0


def test_groundedness_hallucinated_answer_is_zero():
    from src.evaluation.metrics import groundedness
    context = ["def retry_request(session, attempts): exponential backoff"]
    answer = "Authentication tokens rotate nightly via the billing scheduler."
    assert groundedness(answer, context) == 0.0


def test_groundedness_partial_support_between_bounds():
    from src.evaluation.metrics import groundedness
    context = ["def retry_request(session, attempts): exponential backoff delay"]
    answer = ("The retry_request helper applies exponential backoff delay. "
              "Billing invoices reconcile against quarterly ledger exports.")
    assert 0.0 < groundedness(answer, context) < 1.0


def test_groundedness_empty_inputs_are_zero():
    from src.evaluation.metrics import groundedness
    assert groundedness("", ["some context"]) == 0.0
    assert groundedness("some answer", []) == 0.0


def test_has_citation_detects_file_path_reference():
    from src.evaluation.metrics import has_citation
    assert has_citation("The handler lives in [src/api/server.py:10-42].")
    assert has_citation("See [src/config.py] for defaults.")


def test_has_citation_ignores_plain_bracketed_prose():
    from src.evaluation.metrics import has_citation
    assert not has_citation("The handler is defined later [see below].")
    assert not has_citation("No citation at all here.")
    assert not has_citation("")
