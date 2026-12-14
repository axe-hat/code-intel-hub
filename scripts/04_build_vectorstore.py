#!/usr/bin/env python3
"""Build ChromaDB vector store from processed chunks."""

import json
import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from src.config import DATA_DIR
from src.vectorstore.chroma_store import add_documents, collection_stats

if __name__ == "__main__":
    print("=" * 60)
    print("Step 4: Building vector store")
    print("=" * 60)

    # Load processed chunks
    code_path = DATA_DIR / "processed_code_chunks.json"
    doc_path = DATA_DIR / "processed_doc_chunks.json"
    inc_path = DATA_DIR / "processed_incident_chunks.json"

    for name, path in [("code", code_path), ("docs", doc_path), ("incidents", inc_path)]:
        if not path.exists():
            print(f"\n  Skipping {name}: {path} not found")
            continue

        with open(path, encoding="utf-8") as f:
            chunks = json.load(f)

        print(f"\n  Adding {len(chunks)} chunks to '{name}' collection...")
        added = add_documents(name, chunks)
        print(f"  Added {added} chunks")

    print("\n" + "=" * 60)
    stats = collection_stats()
    print("Vector store stats:")
    for k, v in stats.items():
        print(f"  {k}: {v}")
