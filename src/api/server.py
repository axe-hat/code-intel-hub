"""FastAPI backend for CodeIntelHub."""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional

from src.retrieval.retriever import retrieve, get_available_repos
from src.generation.qa_chain import answer_question
from src.generation.code_explainer import explain_code
from src.generation.onboarding import generate_onboarding
from src.generation.incident_analyzer import analyze_incidents, find_patterns
from src.vectorstore.chroma_store import collection_stats

app = FastAPI(
    title="CodeIntelHub",
    description="Ask your codebase anything - RAG for engineering teams",
    version="1.0.0",
)


class QueryRequest(BaseModel):
    question: str
    repo: Optional[str] = None
    collection: Optional[str] = None


class ExplainRequest(BaseModel):
    query: str
    repo: Optional[str] = None


@app.get("/api/health")
async def health() -> dict:
    """Check service health and return collection statistics."""
    stats = collection_stats()
    return {"status": "healthy", **stats}


@app.get("/api/repos")
async def list_repos() -> dict:
    """List all ingested repositories."""
    repos = get_available_repos()
    return {"repos": repos, "count": len(repos)}


@app.post("/api/query")
async def query(request: QueryRequest):
    """Ask anything about the ingested codebases."""
    result = answer_question(
        request.question,
        repo=request.repo,
        collection=request.collection,
    )
    return result


@app.post("/api/explain")
async def explain(request: ExplainRequest):
    """Explain a specific function, class, or code concept."""
    result = explain_code(request.query, repo=request.repo)
    return result


@app.post("/api/onboarding/{repo_name}")
async def onboarding(repo_name: str):
    """Generate an onboarding walkthrough for a repo."""
    repos = get_available_repos()
    if repos and repo_name not in repos:
        raise HTTPException(404, f"Repo '{repo_name}' not found. Available: {repos}")
    return generate_onboarding(repo_name)


@app.post("/api/incident-analysis")
async def incident_analysis(request: QueryRequest):
    """Analyze past incidents."""
    return analyze_incidents(request.question)


@app.get("/api/incident-patterns")
async def incident_patterns():
    """Find recurring patterns across all incidents."""
    return find_patterns()


@app.post("/api/search")
async def search(request: QueryRequest):
    """Raw semantic search without LLM generation."""
    chunks = retrieve(
        request.question,
        repo_filter=request.repo,
        collection_filter=request.collection,
    )
    return {"query": request.question, "results": chunks, "count": len(chunks)}
