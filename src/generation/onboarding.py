"""Generate onboarding walkthroughs for new engineers."""

import re
from pathlib import Path
from src.retrieval.retriever import retrieve
from src.generation.llm import call_llm
from src.config import REPOS_DIR

ONBOARDING_PROMPT = """You are onboarding a new engineer to the {repo_name} codebase.
Based on the following code structure and key files, generate a guided walkthrough.

Structure:
1. Start with the entry point -- where does execution begin?
2. Core modules -- what are the 3-5 most important files and what do they do?
3. Data flow -- how does data move through the system?
4. Key patterns -- what design patterns or conventions does this codebase use?
5. Where to start -- if I want to make my first change, where should I look?

Repository structure:
{repo_structure}

Key file summaries:
{file_summaries}

Onboarding Guide:"""


_REPO_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def is_safe_repo_name(repo_name: str) -> bool:
    """A bare directory name: no path separators, no '.' / '..' traversal."""
    return bool(_REPO_NAME.fullmatch(repo_name or "")) and ".." not in repo_name


def generate_onboarding(repo_name: str) -> dict:
    """Generate an onboarding guide for a repository."""
    if not is_safe_repo_name(repo_name):
        raise ValueError(f"Invalid repo name: {repo_name!r}")
    repo_path = REPOS_DIR / repo_name

    # Get repo structure
    if repo_path.is_dir():
        structure = _get_tree(repo_path)
    else:
        structure = f"(Repository '{repo_name}' not found locally)"

    # Retrieve key file descriptions from the index
    queries = [
        f"main entry point of {repo_name}",
        f"core functionality of {repo_name}",
        f"README overview of {repo_name}",
        f"configuration and setup of {repo_name}",
    ]

    summaries = []
    for q in queries:
        chunks = retrieve(q, repo_filter=repo_name, n_results=3)
        for c in chunks:
            meta = c["metadata"]
            fp = meta.get("file_path", meta.get("source", ""))
            summaries.append(f"[{fp}] {c['text'][:300]}")

    # Deduplicate
    seen = set()
    unique_summaries = []
    for s in summaries:
        key = s[:50]
        if key not in seen:
            seen.add(key)
            unique_summaries.append(s)

    file_summaries = "\n\n".join(unique_summaries[:10])

    prompt = ONBOARDING_PROMPT.format(
        repo_name=repo_name,
        repo_structure=structure[:3000],
        file_summaries=file_summaries[:4000],
    )

    try:
        guide = call_llm(prompt, max_tokens=3000)
    except Exception as e:
        guide = f"LLM unavailable: {e}"

    return {
        "repo": repo_name,
        "guide": guide,
        "files_analyzed": len(unique_summaries),
    }


def _get_tree(path: Path, prefix: str = "", max_depth: int = 3, depth: int = 0) -> str:
    """Build a simple tree string for a directory."""
    if depth > max_depth:
        return ""

    skip = {".git", "__pycache__", "node_modules", ".venv", "venv", ".tox", ".eggs"}
    lines = []

    try:
        items = sorted(path.iterdir(), key=lambda p: (p.is_file(), p.name))
    except PermissionError:
        return ""

    for item in items:
        if item.name in skip or item.name.startswith("."):
            continue
        if item.is_dir():
            lines.append(f"{prefix}{item.name}/")
            lines.append(_get_tree(item, prefix + "  ", max_depth, depth + 1))
        else:
            lines.append(f"{prefix}{item.name}")

    return "\n".join(lines)
