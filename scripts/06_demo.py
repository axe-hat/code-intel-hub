#!/usr/bin/env python3
"""Quick demo — runs all generation modes."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.vectorstore.chroma_store import collection_stats
from src.retrieval.retriever import get_available_repos
from src.generation.qa_chain import answer_question
from src.generation.code_explainer import explain_code
from src.generation.incident_analyzer import analyze_incidents


def main():
    stats = collection_stats()
    repos = get_available_repos()

    print("=" * 60)
    print("CodeIntelHub Demo")
    print(f"Total chunks: {stats['total_chunks']}")
    print(f"  Code: {stats.get('code', 0)}")
    print(f"  Docs: {stats.get('docs', 0)}")
    print(f"  Incidents: {stats.get('incidents', 0)}")
    print(f"Repos: {', '.join(repos) if repos else 'none'}")
    print("=" * 60)

    if not repos and stats["total_chunks"] == 0:
        print("\nNo data indexed. Run scripts 01-04 first.")
        return

    # 1. Code Q&A
    print(f"\n{'-' * 40}")
    print("1. Code Q&A")
    print("-" * 40)
    repo = repos[0] if repos else None
    query = f"What is the main entry point of {repo}?" if repo else "How does the application work?"
    result = answer_question(query, repo=repo)
    print(f"Q: {query}")
    print(f"Confidence: {result['confidence']:.1%}")
    print(f"Collections: {result['collections_searched']}")
    print(f"Answer: {result['answer'][:400]}...")

    # 2. Code Explanation
    print(f"\n{'-' * 40}")
    print("2. Code Explanation")
    print("-" * 40)
    result = explain_code("main application class", repo=repo)
    print(f"File: {result.get('file_path', 'N/A')}")
    print(f"Explanation: {result['explanation'][:400]}...")

    # 3. Incident Analysis
    print(f"\n{'-' * 40}")
    print("3. Incident Analysis")
    print("-" * 40)
    result = analyze_incidents("What are common failure patterns?")
    print(f"Incidents found: {result['incidents_found']}")
    print(f"Analysis: {result['analysis'][:400]}...")

    print(f"\n{'=' * 60}")
    print("Demo complete.")


if __name__ == "__main__":
    main()
