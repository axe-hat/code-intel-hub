import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPOS_DIR = DATA_DIR / "repos"
DOCS_DIR = DATA_DIR / "docs"
INCIDENTS_DIR = DATA_DIR / "incidents"
SAMPLE_DIR = DATA_DIR / "sample"
CHROMA_PATH = os.getenv("CHROMA_PATH", str(DATA_DIR / "vectorstore"))

# LLM
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma2:9b")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
HF_MODEL = os.getenv("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
HF_API_TOKEN = os.getenv("HF_API_TOKEN", "")
# OpenAI-compatible Hugging Face Inference Providers router
HF_ROUTER_URL = os.getenv("HF_ROUTER_URL", "https://router.huggingface.co/v1")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# Embedding
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Retrieval
TOP_K = 10
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.0"))


def _flag(name: str, default: str) -> bool:
    return os.getenv(name, default).strip().lower() in ("1", "true", "yes", "on")


# Hybrid retrieval (BM25 sparse + dense vector, fused per collection with RRF).
# Lexical matching is especially valuable over code/docs/incidents where exact
# identifiers (function names, error codes, config keys) carry strong signal
# that embeddings dilute.
HYBRID_SEARCH = _flag("HYBRID_SEARCH", "true")
RRF_K = int(os.getenv("RRF_K", "60"))
# candidates pulled from each retriever, per collection, before fusion
CANDIDATE_POOL = int(os.getenv("CANDIDATE_POOL", "30"))

# Optional cross-encoder reranking (second stage). Off by default so offline/CI
# runs never trigger a model download.
RERANK_ENABLED = _flag("RERANK_ENABLED", "false")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

# Maximal Marginal Relevance — diversify the final chunk selection so the
# overlapping chunker does not spend the LLM context budget on near-duplicate
# passages. lambda=1.0 is pure relevance, 0.0 is pure diversity.
MMR_ENABLED = _flag("MMR_ENABLED", "true")
MMR_LAMBDA = float(os.getenv("MMR_LAMBDA", "0.5"))

# Repos to ingest
DEFAULT_REPOS = [
    "https://github.com/pallets/flask",
    "https://github.com/tiangolo/fastapi",
]
