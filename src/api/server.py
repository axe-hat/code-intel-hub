"""FastAPI backend for CodeIntelHub.

Endpoints are plain ``def`` on purpose: retrieval (Chroma, BM25) and LLM calls
are blocking, and FastAPI runs sync endpoints in a worker thread pool, so one
slow LLM answer no longer stalls every other request on the event loop.
"""

from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.retrieval.retriever import retrieve, get_available_repos
from src.generation.qa_chain import answer_question
from src.generation.code_explainer import explain_code
from src.generation.onboarding import generate_onboarding, is_safe_repo_name
from src.generation.incident_analyzer import analyze_incidents, find_patterns
from src.vectorstore.chroma_store import collection_stats

CollectionName = Literal["code", "docs", "incidents"]

app = FastAPI(
    title="CodeIntelHub",
    description="Ask your codebase anything - RAG for engineering teams",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, pattern=r"\S")
    repo: Optional[str] = None
    collection: Optional[CollectionName] = None


class ExplainRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, pattern=r"\S")
    repo: Optional[str] = None


@app.get("/api/health")
def health() -> dict:
    """Check service health and return collection statistics."""
    stats = collection_stats()
    return {"status": "healthy", **stats}


@app.get("/api/repos")
def list_repos() -> dict:
    """List all ingested repositories."""
    repos = get_available_repos()
    return {"repos": repos, "count": len(repos)}


@app.post("/api/query")
def query(request: QueryRequest):
    """Ask anything about the ingested codebases."""
    result = answer_question(
        request.question,
        repo=request.repo,
        collection=request.collection,
    )
    return result


@app.post("/api/explain")
def explain(request: ExplainRequest):
    """Explain a specific function, class, or code concept."""
    result = explain_code(request.query, repo=request.repo)
    return result


@app.post("/api/onboarding/{repo_name}")
def onboarding(repo_name: str):
    """Generate an onboarding walkthrough for a repo."""
    if not is_safe_repo_name(repo_name):
        raise HTTPException(400, f"Invalid repo name '{repo_name}'.")
    repos = get_available_repos()
    if repo_name not in repos:
        raise HTTPException(404, f"Repo '{repo_name}' not found. Available: {repos}")
    return generate_onboarding(repo_name)


@app.post("/api/incident-analysis")
def incident_analysis(request: QueryRequest):
    """Analyze past incidents."""
    return analyze_incidents(request.question)


@app.get("/api/incident-patterns")
def incident_patterns():
    """Find recurring patterns across all incidents."""
    return find_patterns()


@app.post("/api/search")
def search(request: QueryRequest):
    """Raw semantic search without LLM generation."""
    chunks = retrieve(
        request.question,
        repo_filter=request.repo,
        collection_filter=request.collection,
    )
    return {"query": request.question, "results": chunks, "count": len(chunks)}
