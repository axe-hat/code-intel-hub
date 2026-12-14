"""Tests for query routing and retrieval."""

from src.retrieval.query_router import route_query, get_query_category
from src.retrieval.retriever import filter_by_score


def test_route_code_query():
    result = route_query("How does the create_app function work?")
    assert result[0] == "code"


def test_route_doc_query():
    result = route_query("How do I install and set up the project?")
    assert result[0] == "docs"


def test_route_incident_query():
    result = route_query("What caused the outage last week?")
    assert result[0] == "incidents"


def test_route_ambiguous_query():
    result = route_query("tell me about the system")
    # Should return all collections when no strong signal
    assert len(result) == 3


def test_get_query_category():
    assert get_query_category("where is the main function defined?") == "code"
    assert get_query_category("how to install") == "docs"
    assert get_query_category("what was the root cause of the crash?") == "incidents"


def test_filter_by_score_drops_low_relevance():
    chunks = [
        {"text": "a", "score": 0.9},
        {"text": "b", "score": 0.4},
        {"text": "c", "score": 0.75},
    ]
    kept = filter_by_score(chunks, 0.7)
    assert [c["text"] for c in kept] == ["a", "c"]


def test_filter_by_score_zero_is_noop():
    chunks = [{"text": "a", "score": 0.1}, {"text": "b", "score": 0.0}]
    assert filter_by_score(chunks, 0.0) == chunks


def test_route_searches_only_matching_collections():
    # a pure code question must not pull in docs/incidents, whose per-collection
    # RRF scores would otherwise compete on equal terms with real code hits
    assert route_query("How does the create_app function work?") == ["code"]


def test_route_mixed_query_keeps_every_matching_collection():
    result = route_query("Which function caused the outage?")
    assert set(result) == {"code", "incidents"}
