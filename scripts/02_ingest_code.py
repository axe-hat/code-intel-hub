#!/usr/bin/env python3
"""Parse and chunk code files from cloned repos."""

import json
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.config import REPOS_DIR, DATA_DIR
from src.ingestion.repo_loader import walk_repo
from src.ingestion.code_chunker import chunk_code_file
from src.ingestion.metadata import is_code_file

if __name__ == "__main__":
    print("=" * 60)
    print("Step 2: Ingesting code files")
    print("=" * 60)

    all_chunks = []

    if not REPOS_DIR.exists():
        print("No repos found. Run 01_clone_repos.py first.")
        sys.exit(1)

    for repo_dir in sorted(REPOS_DIR.iterdir()):
        if not repo_dir.is_dir():
            continue

        repo_name = repo_dir.name
        print(f"\nProcessing: {repo_name}")

        files = walk_repo(repo_dir)
        code_files = [f for f in files if is_code_file(f["file_path"])]
        print(f"  Found {len(code_files)} code files")

        for f in code_files:
            chunks = chunk_code_file(
                f["content"], f["file_path"], repo_name, f["language"]
            )
            all_chunks.extend(chunks)

        print(f"  Generated {len(all_chunks)} total chunks so far")

    out_path = DATA_DIR / "processed_code_chunks.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, default=str)

    print(f"\nTotal: {len(all_chunks)} code chunks saved to {out_path}")
