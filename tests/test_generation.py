"""Tests for generation modules (prompt construction, not LLM calls)."""

import pytest
import requests

from src.generation import llm as llm_module
from src.generation.llm import call_llm, LLMError
from src.generation.qa_chain import _format_context
from src.generation.incident_analyzer import _format_incidents


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def test_call_llm_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda _s: None)
    calls = {"n": 0}

    def flaky_post(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise requests.exceptions.ConnectionError("connection refused")
        return _FakeResponse({"response": "hello world"})

    monkeypatch.setattr(llm_module.requests, "post", flaky_post)
    assert call_llm("hi") == "hello world"
    assert calls["n"] == 2


def test_call_llm_raises_llmerror_after_retries(monkeypatch):
    monkeypatch.setattr(llm_module.time, "sleep", lambda _s: None)

    def always_fail(*_args, **_kwargs):
        raise requests.exceptions.ConnectionError("connection refused")

    monkeypatch.setattr(llm_module.requests, "post", always_fail)
    with pytest.raises(LLMError):
        call_llm("hi")


def test_call_llm_unknown_backend(monkeypatch):
    monkeypatch.setattr(llm_module, "LLM_BACKEND", "bogus")
    with pytest.raises(ValueError):
        call_llm("hi")


def test_format_context_with_file_paths():
    chunks = [
        {
            "text": "def hello(): pass",
            "metadata": {"file_path": "app.py", "line_start": 10, "line_end": 11},
            "score": 0.9,
            "collection": "code",
        }
    ]
    result = _format_context(chunks)
    assert "app.py" in result
    assert "L10" in result
    assert "def hello" in result


def test_format_context_without_lines():
    chunks = [
        {
            "text": "Some documentation text",
            "metadata": {"source": "README.md"},
            "score": 0.8,
            "collection": "docs",
        }
    ]
    result = _format_context(chunks)
    assert "README.md" in result
    assert "Some documentation" in result


def test_format_incidents():
    chunks = [
        {
            "text": "Service went down due to OOM",
            "metadata": {"name": "OOM Crash", "severity": "P1", "date": "2026-03-01"},
            "score": 0.85,
            "collection": "incidents",
        }
    ]
    result = _format_incidents(chunks)
    assert "OOM Crash" in result
    assert "P1" in result
    assert "Service went down" in result


def test_format_context_multiple_chunks():
    chunks = [
        {
            "text": "chunk one",
            "metadata": {"file_path": "a.py", "line_start": 1, "line_end": 5},
            "score": 0.9,
            "collection": "code",
        },
        {
            "text": "chunk two",
            "metadata": {"file_path": "b.py", "line_start": 10, "line_end": 20},
            "score": 0.8,
            "collection": "code",
        },
    ]
    result = _format_context(chunks)
    assert "a.py" in result
    assert "b.py" in result
    assert "chunk one" in result
    assert "chunk two" in result
