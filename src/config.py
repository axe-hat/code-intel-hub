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
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "120"))
LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", "2"))

# Embedding
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Retrieval
TOP_K = 10
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 150
MIN_RELEVANCE_SCORE = float(os.getenv("MIN_RELEVANCE_SCORE", "0.0"))

# Repos to ingest
DEFAULT_REPOS = [
    "https://github.com/pallets/flask",
    "https://github.com/tiangolo/fastapi",
]
