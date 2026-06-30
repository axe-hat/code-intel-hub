#!/usr/bin/env python3
"""Clone sample GitHub repos for ingestion."""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.ingestion.repo_loader import clone_repo
from src.config import DEFAULT_REPOS

if __name__ == "__main__":
    print("=" * 60)
    print("Step 1: Cloning sample repositories")
    print("=" * 60)

    for repo_url in DEFAULT_REPOS:
        print(f"\nCloning {repo_url}...")
        try:
            path = clone_repo(repo_url)
            print(f"  -> {path}")
        except Exception as e:
            print(f"  FAILED: {e}")

    print("\nDone.")
