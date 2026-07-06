"""Tests for markdown and document chunking."""

from src.ingestion.doc_chunker import chunk_markdown, chunk_text_file


SAMPLE_MD = """# Project Title

This is the introduction paragraph.

## Installation

Run pip install to get started.
Make sure you have Python 3.11+.

## Usage

Import the module and call the main function.

### Advanced Usage

You can also configure custom settings.

## Contributing

Fork the repo and submit a PR.
"""


def test_chunk_markdown_splits_by_headers():
    chunks = chunk_markdown(SAMPLE_MD, "README.md", "test_repo")
    headers = [c["metadata"]["name"] for c in chunks]
    assert "Installation" in headers
    assert "Usage" in headers
    assert "Contributing" in headers


def test_chunk_markdown_metadata():
    chunks = chunk_markdown(SAMPLE_MD, "docs/guide.md", "myrepo")
    for chunk in chunks:
        assert chunk["metadata"]["repo"] == "myrepo"
        assert chunk["metadata"]["source"] == "docs/guide.md"
        assert chunk["metadata"]["type"] == "doc_section"


def test_chunk_markdown_preserves_content():
    chunks = chunk_markdown(SAMPLE_MD, "README.md", "repo")
    install_chunk = [c for c in chunks if c["metadata"]["name"] == "Installation"]
    assert len(install_chunk) == 1
    assert "pip install" in install_chunk[0]["text"]


def test_chunk_text_file():
    text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph."
    chunks = chunk_text_file(text, "notes.txt", "repo")
    assert len(chunks) >= 1
    assert "First paragraph" in chunks[0]["text"]
