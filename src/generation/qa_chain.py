"""Code Q&A with file path citations."""

from src.retrieval.retriever import retrieve
from src.generation.llm import call_llm

QA_PROMPT = """You are a senior software engineer answering questions about a codebase.
Use ONLY the provided context to answer. Cite every claim with [file_path:line_start-line_end].

If the answer involves code, include the relevant snippet in a fenced code block.
If you don't have enough context, say so clearly.

Context:
{context}

Question: {question}

Answer:"""


def answer_question(question: str, repo: str = None, collection: str = None) -> dict:
    """Answer a codebase question with cited sources."""
    chunks = retrieve(question, repo_filter=repo, collection_filter=collection)

    if not chunks:
        return {
            "answer": "No relevant context found. Make sure the codebase has been ingested.",
            "confidence": 0.0,
            "sources": [],
            "collections_searched": [],
        }

    context = _format_context(chunks)
    prompt = QA_PROMPT.format(context=context, question=question)

    try:
        answer = call_llm(prompt, max_tokens=2048)
    except Exception as e:
        answer = f"LLM unavailable: {e}. Returning raw retrieval results."

    scores = [c["score"] for c in chunks]
    confidence = sum(scores) / len(scores) if scores else 0.0

    collections_used = sorted(set(c["collection"] for c in chunks))

    return {
        "answer": answer,
        "confidence": round(confidence, 3),
        "sources": [
            {
                "text": c["text"][:300],
                "file_path": (c["metadata"].get("file_path")
                              or c["metadata"].get("source")
                              or c["metadata"].get("filename", "")),
                "repo": c["metadata"].get("repo", ""),
                "type": c["metadata"].get("type", ""),
                "line_start": c["metadata"].get("line_start", ""),
                "line_end": c["metadata"].get("line_end", ""),
                "score": c["score"],
            }
            for c in chunks
        ],
        "collections_searched": collections_used,
    }


def _format_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        meta = c["metadata"]
        file_path = meta.get("file_path", meta.get("source", "unknown"))
        line_info = ""
        if meta.get("line_start"):
            line_info = f":L{meta['line_start']}-L{meta.get('line_end', '')}"

        parts.append(f"--- [{file_path}{line_info}] ---\n{c['text']}")

    return "\n\n".join(parts)
