"""Tests for AST-based code chunking."""

from src.ingestion.code_chunker import chunk_python_file, chunk_code_file, _extract_imports


SAMPLE_PYTHON = '''"""Sample module docstring."""

import os
import json
from pathlib import Path


def hello(name: str) -> str:
    """Greet someone."""
    return f"Hello, {name}!"


def add(a: int, b: int) -> int:
    return a + b


class Calculator:
    """A simple calculator."""

    def multiply(self, a, b):
        return a * b

    def divide(self, a, b):
        if b == 0:
            raise ValueError("Cannot divide by zero")
        return a / b
'''


def test_chunk_python_extracts_functions():
    chunks = chunk_python_file(SAMPLE_PYTHON, "test.py", "test_repo")
    func_chunks = [c for c in chunks if c["metadata"]["type"] == "function"]
    func_names = {c["metadata"]["name"] for c in func_chunks}
    assert "hello" in func_names
    assert "add" in func_names


def test_chunk_python_extracts_classes():
    chunks = chunk_python_file(SAMPLE_PYTHON, "test.py", "test_repo")
    class_chunks = [c for c in chunks if c["metadata"]["type"] == "class"]
    assert len(class_chunks) == 1
    assert class_chunks[0]["metadata"]["name"] == "Calculator"
    assert "multiply" in class_chunks[0]["metadata"]["methods"]
    assert "divide" in class_chunks[0]["metadata"]["methods"]


def test_chunk_python_extracts_docstrings():
    chunks = chunk_python_file(SAMPLE_PYTHON, "test.py", "test_repo")
    doc_chunks = [c for c in chunks if c["metadata"]["type"] == "module_docstring"]
    assert len(doc_chunks) == 1
    assert "Sample module" in doc_chunks[0]["text"]


def test_chunk_python_metadata():
    chunks = chunk_python_file(SAMPLE_PYTHON, "src/app.py", "myrepo")
    for chunk in chunks:
        assert chunk["metadata"]["repo"] == "myrepo"
        assert chunk["metadata"]["file_path"] == "src/app.py"
        assert chunk["metadata"]["language"] == "python"
        assert "chunk_id" in chunk["metadata"]


def test_chunk_python_handles_syntax_error():
    bad_code = "def foo(\n  this is not valid python"
    chunks = chunk_python_file(bad_code, "bad.py", "repo")
    # Should fall back to simple chunking, not crash
    assert len(chunks) > 0
    assert chunks[0]["metadata"]["type"] == "code_block"


def test_chunk_code_file_routes_python():
    chunks = chunk_code_file(SAMPLE_PYTHON, "test.py", "repo", "python")
    func_names = {c["metadata"]["name"] for c in chunks if c["metadata"]["type"] == "function"}
    assert "hello" in func_names


def test_chunk_code_file_fallback_for_unknown():
    chunks = chunk_code_file("some content\nmore lines", "file.rs", "repo", "rust")
    assert len(chunks) > 0
    assert chunks[0]["metadata"]["type"] == "code_block"


def test_extract_imports():
    import ast
    tree = ast.parse(SAMPLE_PYTHON)
    imports = _extract_imports(tree)
    assert "os" in imports
    assert "json" in imports
    assert "pathlib" in imports
