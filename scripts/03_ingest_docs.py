#!/usr/bin/env python3
"""Parse and chunk documentation and incident files."""

import json
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.config import REPOS_DIR, INCIDENTS_DIR, DATA_DIR
from src.ingestion.repo_loader import walk_repo
from src.ingestion.doc_chunker import chunk_markdown, chunk_text_file
from src.ingestion.incident_loader import load_incidents
from src.ingestion.metadata import is_doc_file

if __name__ == "__main__":
    print("=" * 60)
    print("Step 3: Ingesting docs and incidents")
    print("=" * 60)

    doc_chunks = []
    incident_chunks = []

    # Process docs from repos
    if REPOS_DIR.exists():
        for repo_dir in sorted(REPOS_DIR.iterdir()):
            if not repo_dir.is_dir():
                continue

            repo_name = repo_dir.name
            print(f"\nProcessing docs from: {repo_name}")

            files = walk_repo(repo_dir)
            doc_files = [f for f in files if is_doc_file(f["file_path"])]
            print(f"  Found {len(doc_files)} doc files")

            for f in doc_files:
                if f["language"] == "markdown":
                    chunks = chunk_markdown(f["content"], f["file_path"], repo_name)
                else:
                    chunks = chunk_text_file(f["content"], f["file_path"], repo_name)
                doc_chunks.extend(chunks)

    # Process incident reports
    print(f"\nProcessing incidents from: {INCIDENTS_DIR}")
    incidents = load_incidents()
    print(f"  Found {len(incidents)} incident reports")
    incident_chunks.extend(incidents)

    # Save
    doc_path = DATA_DIR / "processed_doc_chunks.json"
    inc_path = DATA_DIR / "processed_incident_chunks.json"

    with open(doc_path, "w", encoding="utf-8") as f:
        json.dump(doc_chunks, f, indent=2, default=str)

    with open(inc_path, "w", encoding="utf-8") as f:
        json.dump(incident_chunks, f, indent=2, default=str)

    print(f"\nDoc chunks: {len(doc_chunks)} -> {doc_path}")
    print(f"Incident chunks: {len(incident_chunks)} -> {inc_path}")
