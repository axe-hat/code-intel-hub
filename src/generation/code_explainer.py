"""Explain a function, class, or module in plain English."""

from src.retrieval.retriever import retrieve
from src.generation.llm import call_llm

EXPLAIN_PROMPT = """Explain the following code in plain English.
Cover:
1. What it does (purpose)
2. How it works (step by step)
3. Key dependencies (what it imports/calls)
4. Edge cases or important notes

Code from {file_path}:{line_start}-{line_end}:
```{language}
{code}
```

Explanation:"""


def explain_code(query: str, repo: str = None) -> dict:
    """Find and explain a piece of code matching the query."""
    chunks = retrieve(query, repo_filter=repo, collection_filter="code")

    if not chunks:
        return {
            "explanation": "No matching code found.",
            "code": "",
            "file_path": "",
            "confidence": 0.0,
        }

    # Use the top-scoring chunk
    top = chunks[0]
    meta = top["metadata"]

    prompt = EXPLAIN_PROMPT.format(
        file_path=meta.get("file_path", "unknown"),
        line_start=meta.get("line_start", "?"),
        line_end=meta.get("line_end", "?"),
        language=meta.get("language", "python"),
        code=top["text"],
    )

    try:
        explanation = call_llm(prompt, max_tokens=1500)
    except Exception as e:
        explanation = f"LLM unavailable: {e}"

    return {
        "explanation": explanation,
        "code": top["text"],
        "file_path": meta.get("file_path", ""),
        "repo": meta.get("repo", ""),
        "name": meta.get("name", ""),
        "line_start": meta.get("line_start", ""),
        "line_end": meta.get("line_end", ""),
        "confidence": top["score"],
    }
