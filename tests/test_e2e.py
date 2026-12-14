"""End-to-end tests: ingest a small repo and the bundled incident reports into a
real (temporary) Chroma store, then drive every REST endpoint over it.

Nothing is mocked between the ingestion code and the HTTP response except the
LLM, which is replaced by a recorder so the tests can check exactly what
context reached the prompt. By default the embeddings come from a small
deterministic hashing function, so the suite runs offline in CI. Set
CIH_E2E_REAL_MODEL=1 to run the same tests with Chroma's real
all-MiniLM-L6-v2 embeddings as well (downloads the model on first use).
"""

import hashlib
import math
import os
import re

import pytest
from chromadb import Documents, EmbeddingFunction, Embeddings
from fastapi.testclient import TestClient

from src.api.server import app
from src.generation import code_explainer, incident_analyzer, onboarding, qa_chain
from src.ingestion.code_chunker import chunk_code_file
from src.ingestion.doc_chunker import chunk_markdown
from src.ingestion.incident_loader import load_incidents
from src.ingestion.metadata import is_code_file, is_doc_file
from src.ingestion.repo_loader import walk_repo
from src.retrieval import hybrid
from src.vectorstore import chroma_store

DEMO_FILES = {
    "app/payments.py": '''"""Payment processing for the demo shop — café checkout included."""

import time


def charge_card(amount, token, retries=3):
    """Charge a card through the gateway, retrying on timeouts."""
    for attempt in range(retries):
        try:
            return PaymentGateway().charge(amount, token)
        except TimeoutError:
            time.sleep(2 ** attempt)
    raise RuntimeError("payment gateway unavailable")


class PaymentGateway:
    """Thin client for the external payment gateway."""

    def charge(self, amount, token):
        if amount <= 0:
            raise ValueError("amount must be positive")
        return {"status": "ok", "amount": amount, "token": token}
''',
    "app/routing.py": '''"""URL routing table."""

ROUTES = {}


def register_route(path, handler):
    """Register a handler function for a URL path."""
    ROUTES[path] = handler
    return handler
''',
    "README.md": '''# Demo Shop

A tiny shop used to test CodeIntelHub end to end.

## Installation

Install the dependencies with pip install -r requirements.txt and run the app.

## Architecture

The payments module talks to the gateway; routing maps URL paths to handlers.
''',
}


class HashingEmbedding(EmbeddingFunction[Documents]):
    """Deterministic offline embedding: hashed bag of words, L2-normalised."""

    DIM = 512

    def __init__(self) -> None:
        pass

    def __call__(self, input: Documents) -> Embeddings:
        out = []
        for text in input:
            vec = [0.0] * self.DIM
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                vec[h % self.DIM] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


def _modes():
    modes = ["hash"]
    if os.getenv("CIH_E2E_REAL_MODEL") == "1":
        modes.append("real")
    return modes


def _ingest(repos_dir):
    """Run the same steps as scripts 02-04 over repos_dir + the real incidents."""
    code, docs = [], []
    for repo_dir in sorted(p for p in repos_dir.iterdir() if p.is_dir()):
        for f in walk_repo(repo_dir):
            if is_code_file(f["file_path"]):
                code.extend(chunk_code_file(f["content"], f["file_path"],
                                            repo_dir.name, f["language"]))
            elif is_doc_file(f["file_path"]):
                docs.extend(chunk_markdown(f["content"], f["file_path"], repo_dir.name))
    incidents = load_incidents()
    chroma_store.add_documents("code", code)
    chroma_store.add_documents("docs", docs)
    chroma_store.add_documents("incidents", incidents)
    return {"code": len(code), "docs": len(docs), "incidents": len(incidents)}


@pytest.fixture(params=_modes())
def hub(request, tmp_path, monkeypatch):
    """A populated store, a client, and a record of every LLM prompt."""
    repos_dir = tmp_path / "repos"
    for rel, content in DEMO_FILES.items():
        path = repos_dir / "demo" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    monkeypatch.setattr(chroma_store, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(chroma_store, "_client", None)
    if request.param == "hash":
        monkeypatch.setattr(chroma_store, "_get_embedding_function", HashingEmbedding)
    monkeypatch.setattr(hybrid, "_INDEX_CACHE", {})
    monkeypatch.setattr(onboarding, "REPOS_DIR", repos_dir)

    prompts = []

    def fake_llm(prompt, max_tokens=2048, temperature=0.3):
        prompts.append(prompt)
        cited = re.search(r"\[([^\]\s]+\.py[^\]\s]*)\]", prompt)
        return f"Answer from context {cited.group(0) if cited else ''}".strip()

    for module in (qa_chain, code_explainer, incident_analyzer, onboarding):
        monkeypatch.setattr(module, "call_llm", fake_llm)

    counts = _ingest(repos_dir)
    yield {"client": TestClient(app), "prompts": prompts, "counts": counts,
           "repos_dir": repos_dir}
    monkeypatch.setattr(chroma_store, "_client", None)


def test_ingest_counts_match_health(hub):
    counts = hub["counts"]
    assert counts["code"] > 0 and counts["docs"] > 0 and counts["incidents"] == 10

    data = hub["client"].get("/api/health").json()
    assert data["status"] == "healthy"
    assert data["code"] == counts["code"]
    assert data["docs"] == counts["docs"]
    assert data["incidents"] == counts["incidents"]
    assert data["total_chunks"] == sum(counts.values())


def test_collections_use_cosine_space(hub):
    for name in chroma_store.COLLECTIONS:
        col = chroma_store.get_collection(name)
        assert chroma_store.distance_space(col) == "cosine"


def test_reingest_is_idempotent(hub):
    before = hub["client"].get("/api/health").json()
    _ingest(hub["repos_dir"])
    assert hub["client"].get("/api/health").json() == before


def test_repos_lists_ingested_repo(hub):
    assert hub["client"].get("/api/repos").json() == {"repos": ["demo"], "count": 1}


def test_search_finds_exact_symbol_with_posix_path(hub):
    res = hub["client"].post("/api/search", json={
        "question": "charge_card retries on timeout", "collection": "code"})
    assert res.status_code == 200
    results = res.json()["results"]
    top = results[0]["metadata"]
    assert top["name"] == "charge_card"
    assert top["file_path"] == "app/payments.py"
    assert "\\" not in top["chunk_id"]
    assert all(0.0 <= r["score"] <= 1.0 for r in results)


def test_utf8_source_survives_ingestion(hub):
    res = hub["client"].post("/api/search", json={
        "question": "payment processing demo shop checkout", "collection": "code"})
    texts = [r["text"] for r in res.json()["results"]]
    assert any("café" in t for t in texts)


def test_search_repo_filter(hub):
    hit = hub["client"].post("/api/search", json={
        "question": "register_route", "repo": "demo", "collection": "code"}).json()
    miss = hub["client"].post("/api/search", json={
        "question": "register_route", "repo": "other", "collection": "code"}).json()
    assert hit["count"] > 0
    assert hit["results"][0]["metadata"]["name"] == "register_route"
    assert miss["count"] == 0


def test_query_cites_sources_and_passes_context_to_llm(hub):
    res = hub["client"].post("/api/query", json={
        "question": "How does the charge_card function work?"})
    assert res.status_code == 200
    data = res.json()
    assert "code" in data["collections_searched"]
    assert data["sources"][0]["file_path"] == "app/payments.py"
    assert 0.0 <= data["confidence"] <= 1.0

    prompt = hub["prompts"][-1]
    assert "[app/payments.py:L" in prompt
    assert "How does the charge_card function work?" in prompt
    assert data["answer"].startswith("Answer from context [app/payments.py")


def test_docs_question_routes_to_readme(hub):
    data = hub["client"].post("/api/search", json={
        "question": "how to install the dependencies", "collection": "docs"}).json()
    top = data["results"][0]
    assert top["metadata"]["source"] == "README.md"
    assert top["metadata"]["name"] == "Installation"


def test_explain_returns_matching_code(hub):
    data = hub["client"].post("/api/explain", json={
        "query": "PaymentGateway charge client", "repo": "demo"}).json()
    assert data["file_path"] == "app/payments.py"
    assert "PaymentGateway" in data["code"]
    assert data["explanation"].startswith("Answer from context")


def test_incident_analysis_finds_payment_timeout(hub):
    data = hub["client"].post("/api/incident-analysis", json={
        "question": "payment service timeout connection pool exhausted"}).json()
    assert data["incidents_found"] > 0
    assert "Payment Service Timeout" in data["incidents"][0]["name"]
    assert data["incidents"][0]["severity"] == "P1"


def test_incident_patterns(hub):
    data = hub["client"].get("/api/incident-patterns").json()
    assert data["incidents_analyzed"] == 10
    assert "Incidents:" in hub["prompts"][-1]


def test_onboarding_uses_repo_tree_and_index(hub):
    res = hub["client"].post("/api/onboarding/demo")
    assert res.status_code == 200
    data = res.json()
    assert data["repo"] == "demo"
    assert data["files_analyzed"] > 0
    assert "payments.py" in hub["prompts"][-1]


def test_onboarding_rejects_unknown_and_unsafe_names(hub):
    client = hub["client"]
    assert client.post("/api/onboarding/nope").status_code == 404
    assert client.post("/api/onboarding/a..b").status_code == 400
    assert client.post("/api/onboarding/%2E%2E").status_code in (400, 404)


def test_invalid_requests_are_rejected_without_side_effects(hub):
    client = hub["client"]
    before = len(chroma_store.get_client().list_collections())
    assert client.post("/api/search", json={
        "question": "x", "collection": "bogus"}).status_code == 422
    assert client.post("/api/query", json={"question": ""}).status_code == 422
    assert client.post("/api/query", json={"question": "   "}).status_code == 422
    assert client.post("/api/explain", json={}).status_code == 422
    assert len(chroma_store.get_client().list_collections()) == before


def test_query_degrades_gracefully_when_llm_is_down(hub, monkeypatch):
    from src.generation import llm
    monkeypatch.setattr(qa_chain, "call_llm", llm.call_llm)
    monkeypatch.setattr(llm, "LLM_BACKEND", "ollama")
    monkeypatch.setattr(llm, "OLLAMA_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(llm, "LLM_MAX_RETRIES", 0)
    monkeypatch.setattr(llm, "LLM_TIMEOUT", 2)

    res = hub["client"].post("/api/query", json={"question": "charge_card"})
    assert res.status_code == 200
    data = res.json()
    assert data["answer"].startswith("LLM unavailable")
    assert data["sources"]
