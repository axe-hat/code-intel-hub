"""Extract metadata from source files: language, imports, file type."""

import re
from pathlib import Path


LANGUAGE_MAP = {
    ".py": "python", ".js": "javascript", ".ts": "typescript",
    ".jsx": "javascript", ".tsx": "typescript", ".java": "java",
    ".go": "go", ".rs": "rust", ".rb": "ruby", ".md": "markdown",
}

CODE_EXTENSIONS = {".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go", ".rs", ".rb"}
DOC_EXTENSIONS = {".md", ".txt", ".rst"}


def detect_language(file_path: str) -> str:
    """Detect programming language from file extension."""
    suffix = Path(file_path).suffix.lower()
    return LANGUAGE_MAP.get(suffix, "unknown")


def is_code_file(file_path: str) -> bool:
    """Check if a file is a source code file."""
    return Path(file_path).suffix.lower() in CODE_EXTENSIONS


def is_doc_file(file_path: str) -> bool:
    """Check if a file is a documentation file."""
    return Path(file_path).suffix.lower() in DOC_EXTENSIONS


def extract_python_imports(content: str) -> list[str]:
    """Extract import statements from Python source code."""
    imports = []

    for match in re.finditer(r"^import\s+([\w.]+)", content, re.MULTILINE):
        imports.append(match.group(1))

    for match in re.finditer(r"^from\s+([\w.]+)\s+import", content, re.MULTILINE):
        imports.append(match.group(1))

    return sorted(set(imports))


def classify_file_role(file_path: str) -> str:
    """Classify a file's role in the project."""
    name = Path(file_path).name.lower()
    stem = Path(file_path).stem.lower()

    if name in ("readme.md", "readme.txt", "readme.rst"):
        return "readme"
    if name in ("contributing.md", "contributing.txt"):
        return "contributing"
    if name in ("setup.py", "setup.cfg", "pyproject.toml", "package.json"):
        return "config"
    if name in ("dockerfile", "docker-compose.yml", "docker-compose.yaml"):
        return "deployment"
    if stem.startswith("test_") or stem.endswith("_test"):
        return "test"
    if name in ("__init__.py",):
        return "init"
    if name in ("conftest.py",):
        return "test_config"

    return "source"
