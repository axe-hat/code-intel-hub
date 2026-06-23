"""Smart query routing — detect whether a query is about code, docs, or incidents."""

QUERY_PATTERNS = {
    "code": [
        "how does", "implement", "function", "class", "method",
        "code for", "source", "definition of", "where is", "calls to",
        "returns", "parameter", "argument", "import", "module",
        "decorator", "async", "def ", "init", "constructor",
    ],
    "docs": [
        "documentation", "guide", "setup", "install", "configure",
        "architecture", "design", "readme", "how to use", "getting started",
        "tutorial", "example", "quickstart", "deploy", "contribute",
    ],
    "incidents": [
        "incident", "outage", "failure", "root cause", "postmortem",
        "what happened", "downtime", "bug", "error", "crash",
        "severity", "resolution", "p1", "p2", "alert", "on-call",
    ],
}


def route_query(query: str) -> list[str]:
    """Determine which collections to search based on query content.

    Returns a list of collection names sorted by relevance.
    If no strong signal, returns all collections.
    """
    if not query or not query.strip():
        return ["code", "docs", "incidents"]

    query_lower = query.strip().lower()
    scores = {}

    for category, keywords in QUERY_PATTERNS.items():
        scores[category] = sum(1 for kw in keywords if kw in query_lower)

    # If no strong signal, search all collections
    if max(scores.values()) == 0:
        return ["code", "docs", "incidents"]

    return sorted(scores, key=scores.get, reverse=True)


def get_query_category(query: str) -> str:
    """Get the primary category for a query."""
    return route_query(query)[0]
