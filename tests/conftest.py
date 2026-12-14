import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# Point the vector store at a throwaway directory before src.config is
# imported, so the test run never writes into (or reads from) data/vectorstore.
os.environ.setdefault("CHROMA_PATH", tempfile.mkdtemp(prefix="cih-test-chroma-"))
