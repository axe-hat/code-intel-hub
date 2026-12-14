# Architecture

## System Overview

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
    K -->|code/docs/incidents| L[Multi-Collection<br>Retriever]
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

## Code-Aware Chunking

Unlike generic text splitting, CodeIntelHub uses AST-based chunking:

| Language | Method | Units |
|----------|--------|-------|
| Python | `ast` module | Functions, classes, module docstrings |
| Other | Line-based fallback | Fixed-size blocks with overlap |
| Markdown | Header splitting | Sections by `#`, `##`, `###` |

Each chunk carries rich metadata: repo name, file path, line numbers, language, imports, function arguments, class methods.

## Query Routing

The query router classifies incoming questions by keyword matching:

| Category | Signal Keywords |
|----------|----------------|
| Code | "function", "class", "implement", "where is", "source" |
| Docs | "install", "setup", "guide", "architecture", "README" |
| Incidents | "outage", "root cause", "failure", "crash", "postmortem" |

If no strong signal is detected, all three collections are searched.

## Three Collections

| Collection | Content | Expected Scale |
|------------|---------|---------------|
| `code_chunks` | Functions, classes, code blocks | 2,000-5,000 chunks |
| `doc_chunks` | README sections, guides, docs | 200-500 chunks |
| `incident_chunks` | Postmortem reports | 50-100 chunks |

## Generation Modes

| Mode | Prompt Strategy | Output |
|------|----------------|--------|
| Q&A | Retrieved chunks + question | Answer with `[file:L42-L87]` citations |
| Code Explainer | Single code chunk | Plain-English explanation |
| Onboarding | Repo structure + key files | Guided walkthrough for new engineers |
| Incident Analysis | Past incidents + question | Root cause analysis with patterns |

## LLM Backend

Configurable via environment variables:
- **Ollama** (default): Local inference, no API key needed
- **Hugging Face Inference Providers**: Cloud fallback via the OpenAI-compatible router (`router.huggingface.co/v1/chat/completions`)
