"""Tests for metadata extraction utilities."""

from src.ingestion.metadata import (
    detect_language, is_code_file, is_doc_file,
    extract_python_imports, classify_file_role,
)


def test_detect_language():
    assert detect_language("app.py") == "python"
    assert detect_language("index.js") == "javascript"
    assert detect_language("main.go") == "go"
    assert detect_language("README.md") == "markdown"
    assert detect_language("data.csv") == "unknown"


def test_is_code_file():
    assert is_code_file("app.py") is True
    assert is_code_file("index.ts") is True
    assert is_code_file("README.md") is False
    assert is_code_file("data.json") is False


def test_is_doc_file():
    assert is_doc_file("README.md") is True
    assert is_doc_file("notes.txt") is True
    assert is_doc_file("app.py") is False


def test_extract_python_imports():
    code = "import os\nimport json\nfrom pathlib import Path\nfrom collections import defaultdict"
    imports = extract_python_imports(code)
    assert "os" in imports
    assert "json" in imports
    assert "pathlib" in imports
    assert "collections" in imports


def test_classify_file_role():
    assert classify_file_role("README.md") == "readme"
    assert classify_file_role("CONTRIBUTING.md") == "contributing"
    assert classify_file_role("pyproject.toml") == "config"
    assert classify_file_role("Dockerfile") == "deployment"
    assert classify_file_role("test_app.py") == "test"
    assert classify_file_role("app.py") == "source"
    assert classify_file_role("__init__.py") == "init"
