"""Tests for vector-store helpers (no store needed)."""

import pytest

from src.generation.onboarding import is_safe_repo_name
from src.vectorstore.chroma_store import distance_to_similarity, resolve_collection


def test_cosine_distance_to_similarity():
    assert distance_to_similarity(0.0, "cosine") == 1.0
    assert distance_to_similarity(0.25, "cosine") == 0.75
    assert distance_to_similarity(1.5, "cosine") == 0.0   # clipped, never negative


def test_legacy_l2_store_is_scored_as_cosine():
    # squared L2 on unit vectors = 2 - 2cos, so cos 0.6 -> distance 0.8
    assert distance_to_similarity(0.8, "l2") == 0.6
    assert distance_to_similarity(0.0, "l2") == 1.0
    assert distance_to_similarity(4.0, "l2") == 0.0


def test_resolve_collection_accepts_short_and_full_names():
    assert resolve_collection("code") == "code_chunks"
    assert resolve_collection("incident_chunks") == "incident_chunks"


def test_resolve_collection_rejects_unknown():
    with pytest.raises(ValueError):
        resolve_collection("bogus")


@pytest.mark.parametrize("name,ok", [
    ("flask", True), ("my-repo.v2", True), ("fast_api", True),
    ("..", False), (".", False), ("a..b", False), ("a/b", False),
    ("a\\b", False), ("", False), (".hidden", False),
])
def test_is_safe_repo_name(name, ok):
    assert is_safe_repo_name(name) is ok
