"""Tests for FastAPI endpoints."""

from fastapi.testclient import TestClient
from src.api.server import app

client = TestClient(app)


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "healthy"


def test_repos():
    response = client.get("/api/repos")
    assert response.status_code == 200
    data = response.json()
    assert "repos" in data
    assert isinstance(data["repos"], list)


def test_search():
    response = client.post("/api/search", json={
        "question": "how does routing work",
    })
    assert response.status_code == 200
    data = response.json()
    assert "results" in data
    assert "query" in data


def test_search_with_repo_filter():
    response = client.post("/api/search", json={
        "question": "test query",
        "repo": "flask",
    })
    assert response.status_code == 200
    assert "results" in response.json()
