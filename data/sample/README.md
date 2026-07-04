# Sample Data

This directory contains sample chunks for quick testing without running the full ingestion pipeline.

Load with:
```python
import json
with open("data/sample/sample_chunks.json") as f:
    chunks = json.load(f)
```
