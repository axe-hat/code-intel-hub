"""Analyze past incidents for patterns and root causes."""

from src.retrieval.retriever import retrieve
from src.generation.llm import call_llm

INCIDENT_PROMPT = """Based on past incident reports, answer the following question.
Include: which incidents are relevant, root causes, what was done to fix them,
and any patterns you notice across incidents.

Past incidents:
{context}

Question: {question}

Analysis:"""

PATTERN_PROMPT = """Analyze the following incident reports and identify:
1. Most common failure categories (database, network, deployment, etc.)
2. Recurring root causes
3. Average severity and impact
4. Gaps in prevention (action items that keep appearing)
5. Recommendations to reduce future incidents

Incidents:
{context}

Pattern Analysis:"""


def analyze_incidents(question: str) -> dict:
    """Answer a question about past incidents."""
    chunks = retrieve(question, collection_filter="incidents")

    if not chunks:
        return {
            "analysis": "No incident data found. Ingest incident reports first.",
            "incidents_found": 0,
            "confidence": 0.0,
        }

    context = _format_incidents(chunks)
    prompt = INCIDENT_PROMPT.format(context=context, question=question)

    try:
        analysis = call_llm(prompt, max_tokens=2000)
    except Exception as e:
        analysis = f"LLM unavailable: {e}"

    return {
        "analysis": analysis,
        "incidents_found": len(chunks),
        "incidents": [
            {
                "name": c["metadata"].get("name", ""),
                "severity": c["metadata"].get("severity", ""),
                "date": c["metadata"].get("date", ""),
                "score": c["score"],
            }
            for c in chunks
        ],
        "confidence": round(sum(c["score"] for c in chunks) / len(chunks), 3),
    }


def find_patterns() -> dict:
    """Analyze all incidents for recurring patterns."""
    chunks = retrieve("common failure patterns incidents", collection_filter="incidents", n_results=20)

    if not chunks:
        return {"analysis": "No incident data found.", "incidents_analyzed": 0}

    context = _format_incidents(chunks)
    prompt = PATTERN_PROMPT.format(context=context)

    try:
        analysis = call_llm(prompt, max_tokens=2500)
    except Exception as e:
        analysis = f"LLM unavailable: {e}"

    return {
        "analysis": analysis,
        "incidents_analyzed": len(chunks),
    }


def _format_incidents(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        meta = c["metadata"]
        header = f"[{meta.get('name', 'Unnamed')} | {meta.get('severity', '?')} | {meta.get('date', '?')}]"
        parts.append(f"{header}\n{c['text'][:500]}")
    return "\n\n---\n\n".join(parts)
