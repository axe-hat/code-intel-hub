# CodeIntelHub

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green) ![Tests: 105 passed](https://img.shields.io/badge/tests-105%20passed-brightgreen)

**Ask your codebase anything — RAG-powered engineering intelligence.**

An open-source platform that ingests GitHub repositories, documentation, and incident reports into a vector store, then provides source-cited code Q&A, automated code explanations, onboarding guide generation, and incident pattern analysis — all through natural language.

---

## Features

- **AST-Based Code Chunking** — Parses Python files by functions and classes using the `ast` module, not arbitrary line splits
- **Hybrid Retrieval** — BM25 lexical search fused with dense vector search per collection via Reciprocal Rank Fusion (RRF), so exact identifiers (function names, error codes, config keys) rank alongside semantic matches
- **MMR Diversity Selection** — Maximal Marginal Relevance drops near-duplicate chunks from overlapping windows so the LLM context budget covers distinct evidence
- **Optional Cross-Encoder Reranking** — Second-stage precision boost over the fused candidate pool (off by default; no model download in CI)
- **Smart Query Routing** — Automatically routes questions to the right collection (code, docs, or incidents)
- **File-Path Citations** — Every answer cites `repo/file.py:L42-L87`, not generic "Source 1"
- **Code Explainer** — Select any function or class and get a plain-English explanation
- **Onboarding Generator** — One-click walkthrough for new engineers: entry points, core modules, data flow, patterns
- **Incident Analysis** — Search past postmortems, find root causes, detect recurring failure patterns
- **Three-Collection Architecture** — Separate vector stores for code, docs, and incidents with unified search
- **Evaluation Pipeline** — 12 curated Q&A pairs scoring keyword recall, file coverage, routing accuracy, retrieval diversity, and answer groundedness (faithfulness) with citation rate
- **FastAPI Backend** — 8 REST endpoints for programmatic access
- **Configurable LLM** — Works with Ollama (local) or Hugging Face Inference Providers (cloud, OpenAI-compatible router)
- **Docker Ready** — One-command deployment with docker-compose

## Architecture

```mermaid
graph LR
    A[GitHub Repos] -->|git clone| B[Source Files]
    B -->|AST Parser| C[Code Chunks<br>functions, classes]
    B -->|Markdown Splitter| D[Doc Chunks<br>sections]
    E[Incident Reports] -->|Parser| F[Incident Chunks]

    C --> G[ChromaDB<br>code_chunks]
    D --> H[ChromaDB<br>doc_chunks]
    F --> I[ChromaDB<br>incident_chunks]

    J[User Query] --> K[Query Router]
    K -->|code/docs/incidents| L[Hybrid Retriever<br>BM25 + dense, RRF fused<br>+ optional rerank + MMR]
    G --> L
    H --> L
    I --> L
    L -->|Top-K chunks| M{Generation}
    M -->|QA Prompt| N[Cited Answer]
    M -->|Explain Prompt| O[Code Explanation]
    M -->|Onboarding Prompt| P[Walkthrough Guide]
    M -->|Incident Prompt| Q[Root Cause Analysis]

    N --> R[Streamlit UI / API]
    O --> R
    P --> R
    Q --> R
```

---

## How It Works

1. **Ingest** — Clone repos, parse Python files via AST into semantic chunks (functions, classes, docstrings). Markdown docs split by headings. Incident reports parsed as structured postmortems.
2. **Embed** — Each chunk embedded with `all-MiniLM-L6-v2` (384-dim) and stored in one of three ChromaDB collections: `code_chunks`, `doc_chunks`, `incident_chunks`.
3. **Route** — When you ask a question, the query router scores it against keyword patterns to decide which collection(s) to search.
4. **Retrieve** — For each routed collection, a dense vector pool and a BM25 lexical pool are fused with Reciprocal Rank Fusion, optionally reranked by a cross-encoder, then reduced to the final top-K with MMR diversity selection. Every chunk keeps its file path, line numbers, and repo metadata.
5. **Generate** — Retrieved chunks are fed as context to the LLM (Ollama or HuggingFace) with task-specific prompts (QA, explain, onboard, incident analysis).

---

## Quick Start (Full Setup Guide)

### Prerequisites

- **Python 3.11+** (`python3 --version`)
- **Git** (`git --version`)
- **Ollama** (for local LLM) — [install from ollama.com](https://ollama.com) — OR a HuggingFace account

### 1. Clone and install

```bash
git clone https://github.com/axe-hat/code-intel-hub.git
cd code-intel-hub

python -m venv .venv
source .venv/bin/activate          # Linux/Mac
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

**Dependencies:**
| Package | Purpose |
|---------|---------|
| `chromadb>=0.6.3,<0.7` | Vector store (3 collections, cosine similarity) |
| `sentence-transformers>=3.0.0` | Embedding model (`all-MiniLM-L6-v2`, 384-dim) |
| `fastapi>=0.115.0` | REST API framework |
| `uvicorn>=0.30.0` | ASGI server |
| `streamlit>=1.38.0` | Frontend UI (4 tabs) |
| `gitpython>=3.1.40` | Repository cloning and management |
| `rank-bm25>=0.2.2` | BM25 lexical index for hybrid retrieval |
| `requests>=2.32.0` | HTTP client |
| `python-dotenv>=1.0.0` | Environment variable loading |
| `pytest>=8.0.0` | Test framework |
| `huggingface-hub>=0.24.0` | HuggingFace API client |

### 2. Configure environment

```bash
cp .env.example .env
```

Edit `.env`:

```bash
# === LLM Backend ===
# Option A: Ollama (local, default)
LLM_BACKEND=ollama
LLM_MODEL=gemma2:9b
OLLAMA_URL=http://localhost:11434

# Option B: Hugging Face Inference Providers (cloud)
# Calls https://router.huggingface.co/v1/chat/completions. The token needs the
# "Make calls to Inference Providers" permission, and HF_MODEL must be a chat
# model that at least one provider serves (see huggingface.co/models?inference_provider=all).
# LLM_BACKEND=hf
# HF_MODEL=mistralai/Mistral-7B-Instruct-v0.3
# HF_API_TOKEN=hf_xxxxx

# === Retrieval ===
HYBRID_SEARCH=true                 # BM25 + dense fused with RRF
RRF_K=60
CANDIDATE_POOL=30                  # candidates per retriever before fusion
RERANK_ENABLED=false               # optional cross-encoder second stage
MMR_ENABLED=true                   # diversify final chunks
MMR_LAMBDA=0.5                     # 1.0 = pure relevance, 0.0 = pure diversity

# === Embedding ===
EMBEDDING_MODEL=all-MiniLM-L6-v2   # ~80MB, CPU-safe

# === ChromaDB ===
CHROMA_PATH=./data/vectorstore
```

**If using Ollama:**
```bash
ollama serve                        # Start the server
ollama pull gemma2:9b               # Pull a model (~5.4GB)
```

### 3. Run the ingestion pipeline

```bash
# Step 1: Clone sample repos (Flask, FastAPI)
python scripts/01_clone_repos.py

# Step 2: Parse and chunk code files using AST
python scripts/02_ingest_code.py

# Step 3: Parse docs and incident reports
python scripts/03_ingest_docs.py

# Step 4: Build ChromaDB vector store
CUDA_VISIBLE_DEVICES="" python scripts/04_build_vectorstore.py
```

**Pipeline overview:**
| Script | Input | Output |
|--------|-------|--------|
| `01_clone_repos.py` | GitHub URLs | `data/repos/` — cloned source code |
| `02_ingest_code.py` | `data/repos/` | `data/processed_code_chunks.json` |
| `03_ingest_docs.py` | `data/repos/` + `data/incidents/` | `data/processed_doc_chunks.json` + `data/processed_incident_chunks.json` |
| `04_build_vectorstore.py` | Processed JSON files | `data/vectorstore/` — ChromaDB |

**10 incident reports are included** in `data/incidents/` covering real-world scenarios: payment timeouts, deployment rollbacks, memory leaks, DNS failures, auth outages, data pipeline lag, rate limiting, disk full, cache stampedes, and config drift.

### 4. Launch the UI

```bash
streamlit run ui/app.py
# Opens at http://localhost:8501
```

**4 tabs:**
- **Ask Your Codebase** — Q&A with file-path citations and confidence scores
- **Code Explorer** — Find and explain any function or class
- **Onboarding Mode** — Generate guided walkthroughs for new engineers
- **Incident Search** — Search past incidents, find patterns, analyze root causes

### 5. Or use the REST API

```bash
uvicorn src.api.server:app --reload --port 8000
# Swagger UI: http://localhost:8000/docs
```

### 6. Run the demo

```bash
python scripts/06_demo.py
```

### 7. Run evaluation

```bash
python scripts/05_run_eval.py
# Results saved to data/eval_report.json
```

---

## API Reference

Base URL: `http://localhost:8000`

### `GET /api/health`
```bash
curl http://localhost:8000/api/health
```
```json
{"status": "healthy", "code": 2500, "docs": 300, "incidents": 10, "total_chunks": 2810}
```

### `GET /api/repos`
```bash
curl http://localhost:8000/api/repos
```
```json
{"repos": ["fastapi", "flask"], "count": 2}
```

### `POST /api/query`
Ask any question with smart routing and cited sources.
```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"question": "How does Flask handle routing?", "repo": "flask"}'
```

### `POST /api/explain`
Explain a function or concept.
```bash
curl -X POST http://localhost:8000/api/explain \
  -H "Content-Type: application/json" \
  -d '{"query": "Flask Blueprint class", "repo": "flask"}'
```

### `POST /api/onboarding/{repo_name}`
Generate an onboarding guide. The repo must be indexed (404 otherwise); names with path separators or `..` are rejected with 400.
```bash
curl -X POST http://localhost:8000/api/onboarding/flask
```

### `POST /api/incident-analysis`
Analyze past incidents.
```bash
curl -X POST http://localhost:8000/api/incident-analysis \
  -H "Content-Type: application/json" \
  -d '{"question": "What incidents involved database issues?"}'
```

### `GET /api/incident-patterns`
Find recurring patterns across all incidents.
```bash
curl http://localhost:8000/api/incident-patterns
```

### `POST /api/search`
Raw hybrid search without LLM. `collection` is optional and must be `code`, `docs` or `incidents`.
```bash
curl -X POST http://localhost:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"question": "dependency injection", "collection": "code"}'
```

**Validation:** `question` / `query` must be non-blank (max 2,000 characters) and `collection` must be `code`, `docs` or `incidents`; anything else gets a 422 instead of a 500 or a stray empty collection. Retrieval and LLM calls run in FastAPI's worker thread pool, so a slow answer does not block other requests.

**Scores:** every collection uses cosine distance, so `score` and `confidence` are cosine similarities in [0, 1]. Stores built by older versions (Chroma's default L2 space) are converted to the same scale on read; rebuild them with `scripts/04_build_vectorstore.py` after deleting `data/vectorstore` to switch them to cosine. Re-running the build script upserts, so it refreshes chunks instead of skipping existing IDs.

---

## Docker Deployment

```bash
cd docker
docker-compose up --build
# Streamlit UI: http://localhost:8501
# FastAPI API:  http://localhost:8000/docs
```

---

## Running Tests

```bash
PYTHONPATH=. pytest tests/ -v
```

Set `CIH_E2E_REAL_MODEL=1` to also run the end-to-end suite with the real `all-MiniLM-L6-v2` embeddings (downloads the model on first use; CI uses a deterministic offline embedding instead).

**Test suite (105 tests; 121 with `CIH_E2E_REAL_MODEL=1`):**
| File | Tests | Coverage |
|------|-------|----------|
| `test_code_chunker.py` | 8 | AST parsing, function/class extraction, fallbacks |
| `test_doc_chunker.py` | 4 | Markdown splitting, metadata, content preservation |
| `test_incidents.py` | 6 | Incident parsing, field extraction, directory loading |
| `test_metadata.py` | 5 | Language detection, file classification, imports |
| `test_retrieval.py` | 9 | Query routing (matched collections only), category detection, score filtering |
| `test_hybrid.py` | 9 | BM25 index, tokenizer, fusion key, RRF fusion |
| `test_diversity.py` | 6 | MMR selection, near-duplicate dropping, edge cases |
| `test_metrics.py` | 12 | Retrieval diversity, keyword recall, file coverage, groundedness, citation detection |
| `test_generation.py` | 12 | Context formatting, prompts, LLM retry/error handling, transient vs permanent errors, Hugging Face router request/response |
| `test_api.py` | 4 | FastAPI endpoints |
| `test_vectorstore.py` | 14 | Cosine and legacy-L2 score conversion, collection name validation, safe repo names |
| `test_e2e.py` | 16 | Ingest a sample repo + the 10 bundled incidents into a real temporary Chroma store, then every endpoint: citations, routing, repo filter, UTF-8, idempotent re-ingest, validation, LLM-down fallback |

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Code Parsing | Python `ast` module (AST-based chunking) |
| Vector Store | ChromaDB (3 collections, cosine similarity) |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`, 384-dim) |
| LLM | Ollama (local) / Hugging Face Inference Providers |
| API | FastAPI + Uvicorn |
| Frontend | Streamlit (4 tabs) |
| Testing | pytest |
| CI/CD | GitHub Actions |
| Containerization | Docker + docker-compose |
| Language | Python 3.11+ |

---

## Project Structure

```
code-intel-hub/
├── src/
│   ├── __init__.py
│   ├── config.py                    # Environment-overridable configuration
│   ├── ingestion/
│   │   ├── repo_loader.py           # Clone repos, walk files, detect languages
│   │   ├── code_chunker.py          # AST-based Python chunking (functions, classes)
│   │   ├── doc_chunker.py           # Markdown section splitting, paragraph chunking
│   │   ├── incident_loader.py       # Parse structured incident reports
│   │   └── metadata.py              # Language detection, file role classification
│   ├── vectorstore/
│   │   ├── chroma_store.py          # 3-collection ChromaDB management
│   │   └── embedder.py              # Sentence-transformers embedding utilities
│   ├── retrieval/
│   │   ├── query_router.py          # Smart routing: code vs docs vs incidents
│   │   ├── hybrid.py                # BM25 lexical index + Reciprocal Rank Fusion
│   │   ├── diversity.py             # MMR diversity-aware final selection
│   │   ├── reranker.py              # Optional cross-encoder second-stage reranking
│   │   └── retriever.py             # Multi-collection hybrid search + MMR
│   ├── generation/
│   │   ├── llm.py                   # LLM abstraction (Ollama + HuggingFace)
│   │   ├── qa_chain.py              # Q&A with file-path citations
│   │   ├── code_explainer.py        # Plain-English code explanation
│   │   ├── onboarding.py            # Onboarding guide generator
│   │   └── incident_analyzer.py     # Root cause analysis + pattern detection
│   ├── evaluation/
│   │   ├── eval_dataset.py          # 12 curated Q&A pairs (code, docs, incidents)
│   │   └── metrics.py               # Keyword recall, file coverage, routing, diversity
│   └── api/
│       └── server.py                # FastAPI with 8 endpoints
├── ui/
│   └── app.py                       # Streamlit frontend (4 tabs)
├── scripts/
│   ├── 01_clone_repos.py            # Clone sample GitHub repos
│   ├── 02_ingest_code.py            # AST-parse and chunk code files
│   ├── 03_ingest_docs.py            # Chunk docs and incident reports
│   ├── 04_build_vectorstore.py      # Build ChromaDB from processed chunks
│   ├── 05_run_eval.py               # Run evaluation pipeline
│   └── 06_demo.py                   # Quick demo of all generation modes
├── data/
│   ├── incidents/                   # 10 sample incident reports (tracked)
│   ├── sample/                      # Sample chunks for quick testing (tracked)
│   ├── repos/                       # Cloned repos (gitignored)
│   ├── docs/                        # Ingested docs (gitignored)
│   └── vectorstore/                 # ChromaDB store (gitignored)
├── tests/                           # 105 tests across 12 modules
├── docker/                          # Dockerfile + docker-compose
├── docs/
│   └── architecture.md              # Architecture details + mermaid diagrams
├── .github/workflows/ci.yml         # CI: pytest on push/PR
├── .env.example                     # Environment configuration template
├── requirements.txt                 # Python dependencies
├── pyproject.toml                   # Build config + pytest settings
├── CONTRIBUTING.md                  # Contribution guidelines
├── LICENSE                          # MIT License
└── README.md                        # This file
```

---

## How It Works

1. **Clone** — `git clone --depth 1` fetches repos into `data/repos/`. Default targets: Flask and FastAPI.

2. **Parse Code** — Python's `ast` module extracts functions, classes, and module docstrings as individual chunks. Each chunk carries metadata: repo name, file path, line numbers, function arguments, class methods, and imports. Non-Python files use a line-based fallback chunker.

3. **Parse Docs** — Markdown files are split by headers (`#`, `##`, `###`) into semantic sections. Plain text files are split by paragraphs. README, CONTRIBUTING, and docs/ files from repos are automatically included.

4. **Parse Incidents** — Structured postmortem reports are parsed to extract severity, duration, impact, root cause, resolution, and action items. 10 realistic incidents are included covering common failure modes.

5. **Embed & Store** — `all-MiniLM-L6-v2` (384-dim) encodes all chunks. ChromaDB stores them in three separate collections: `code_chunks`, `doc_chunks`, `incident_chunks`.

6. **Route** — When a query arrives, the query router classifies it by keyword matching into code, docs, or incidents. Ambiguous queries search all three collections.

7. **Retrieve** — Per routed collection, a dense cosine-similarity pool and a BM25 lexical pool are fused with Reciprocal Rank Fusion (`HYBRID_SEARCH`), with optional repo filtering. The merged pool is optionally reranked by a cross-encoder (`RERANK_ENABLED`), then reduced to the final top-K by MMR diversity selection (`MMR_ENABLED`) so overlapping near-duplicate chunks don't crowd out distinct evidence.

8. **Generate** — Retrieved context is passed to an LLM with mode-specific prompts:
   - **Q&A**: Answer with `[file:L42-L87]` citations
   - **Explain**: Step-by-step plain-English explanation of a code chunk
   - **Onboarding**: Guided walkthrough from entry point to architecture patterns
   - **Incidents**: Root cause analysis and cross-incident pattern detection

---

## Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_BACKEND` | `ollama` | LLM backend: `ollama` or `hf` |
| `LLM_MODEL` | `gemma2:9b` | Ollama model name |
| `OLLAMA_URL` | `http://localhost:11434` | Ollama API URL |
| `HF_MODEL` | `mistralai/Mistral-7B-Instruct-v0.3` | Hugging Face chat model ID (append `:fastest`, `:cheapest` or `:<provider>` to pick a provider) |
| `HF_API_TOKEN` | _(empty)_ | Hugging Face token, required when `LLM_BACKEND=hf` |
| `HF_ROUTER_URL` | `https://router.huggingface.co/v1` | OpenAI-compatible Inference Providers base URL |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Embedding model. The default uses Chroma's built-in ONNX copy (no torch); any other name loads through sentence-transformers. Rebuild the store after changing it |
| `CHROMA_PATH` | `./data/vectorstore` | ChromaDB storage path |
| `LLM_TIMEOUT` | `120` | LLM request timeout (seconds) |
| `LLM_MAX_RETRIES` | `2` | Retries on connection errors, timeouts, 429 and 5xx (other 4xx fail at once) |
| `MIN_RELEVANCE_SCORE` | `0.0` | Drop retrieved chunks below this score (0.0 = keep all) |
| `HYBRID_SEARCH` | `true` | Fuse BM25 lexical + dense vector search with RRF |
| `RRF_K` | `60` | Reciprocal Rank Fusion damping constant |
| `CANDIDATE_POOL` | `30` | Candidates pulled per retriever before fusion |
| `RERANK_ENABLED` | `false` | Enable second-stage cross-encoder reranking |
| `RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder model for reranking |
| `MMR_ENABLED` | `true` | Diversify final chunks with Maximal Marginal Relevance |
| `MMR_LAMBDA` | `0.5` | MMR trade-off: 1.0 = pure relevance, 0.0 = pure diversity |

**Hard-coded params** (in `src/config.py`):
- `TOP_K = 10` — Chunks per query
- `CHUNK_SIZE = 1500` — Max characters per fallback chunk
- `CHUNK_OVERLAP = 150` — Overlap between chunks

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'src'`
```bash
PYTHONPATH=. python scripts/01_clone_repos.py
PYTHONPATH=. pytest tests/ -v
```

### Ollama not running
```bash
ollama serve && ollama pull gemma2:9b
```

### GPU out of memory
```bash
CUDA_VISIBLE_DEVICES="" python scripts/04_build_vectorstore.py
```

### ChromaDB corrupted
```bash
rm -rf data/vectorstore/
python scripts/04_build_vectorstore.py
```

---

## Evaluation Results

Run `scripts/05_run_eval.py` to benchmark against 12 curated Q&A pairs:

```bash
python scripts/05_run_eval.py                 # retrieval metrics only, no LLM needed
python scripts/05_run_eval.py --with-answers  # also generate answers and score groundedness
```

| Metric | Description | Target |
|--------|-------------|--------|
| **Keyword Recall** | Expected keywords found in the scored text | >70% |
| **File Coverage** | Correct source files retrieved | >80% |
| **Routing Accuracy** | Query routed to correct collection | >90% |
| **Retrieval Diversity** | 1 − mean pairwise chunk overlap (MMR effect) | >0.6 |
| **Groundedness** † | Answer sentences supported by retrieved context — the hallucination signal | >85% |
| **Citation Rate** † | Answers citing at least one `[file_path:lines]` | >90% |
| **Latency (p50)** | Median response time | <5s |

† Reported only with `--with-answers`.

Groundedness uses a reference-free lexical proxy rather than an LLM-as-judge
call, so the evaluation stays deterministic and runs offline in CI.

Every result records a `scored_against` field. Without `--with-answers` the
keyword metric scores the **retrieved context**, which measures retrieval
rather than answer quality and reads optimistically — on the sample corpus it
reports 81.7%, while scoring the actual generated answers gives 75.0%. Quote
the `--with-answers` numbers when you care about what the model really said.

Results saved to `data/eval_report.json`.

---

## Quick Demo (No Setup)

Want to try it without cloning repos or running Ollama? The project includes sample data:

```bash
# Run with sample data only — no git clone, no LLM needed
python scripts/06_demo.py --sample
```

This loads pre-built chunks from `data/sample/` and runs retrieval-only queries (no generation). Great for testing the chunking and routing logic.

---

## What Makes This Different

1. **AST-based chunking** — Splits code by semantic units (functions, classes), not by token count
2. **Hybrid retrieval** — BM25 lexical + dense fused with RRF, so exact identifiers rank next to semantic matches
3. **Query routing** — Searches the right collection, not one giant index
4. **MMR diversity** — Distinct evidence in the context window, not near-duplicate chunks
5. **Onboarding generator** — A product feature, not just a tech demo
6. **Incident analysis** — Connects past failures to current questions
7. **File-path citations** — `file.py:L42` is what developers trust

---

## Contributing

PRs welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

[MIT](LICENSE)
