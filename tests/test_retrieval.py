"""Tests for query routing and retrieval."""

from src.retrieval.query_router import route_query, get_query_category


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
