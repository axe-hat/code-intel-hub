"""Clone and walk GitHub repositories for ingestion."""

import subprocess
from pathlib import Path
from src.config import REPOS_DIR

SUPPORTED_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".go",
    ".rs", ".rb", ".md", ".txt", ".yaml", ".yml", ".toml",
    ".json", ".cfg", ".ini",
}

SKIP_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    ".tox", ".eggs", "dist", "build", ".mypy_cache",
    ".pytest_cache", ".ruff_cache",
}


def clone_repo(repo_url: str, shallow: bool = True) -> Path:
    """Clone a git repo into data/repos/. Returns the local path."""
    name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
    dest = REPOS_DIR / name

    if dest.exists():
        print(f"  Already cloned: {name}")
        return dest

    REPOS_DIR.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone"]
    if shallow:
        cmd += ["--depth", "1"]
    cmd += [repo_url, str(dest)]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Clone failed for {repo_url}: {result.stderr}")

    print(f"  Cloned: {name}")
    return dest


def walk_repo(repo_path: Path) -> list[dict]:
    """Walk a repo directory and return file info for supported files."""
    files = []
    repo_name = repo_path.name

    for file_path in sorted(repo_path.rglob("*")):
        if file_path.is_dir():
            continue

        # Skip excluded directories
        parts = file_path.relative_to(repo_path).parts
        if any(part in SKIP_DIRS for part in parts):
            continue

        if file_path.suffix not in SUPPORTED_EXTENSIONS:
            continue

        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        if not content.strip():
            continue

        # POSIX separators so citations and chunk ids are the same on Windows
        rel_path = file_path.relative_to(repo_path).as_posix()
        files.append({
            "content": content,
            "file_path": rel_path,
            "repo": repo_name,
            "language": _detect_language(file_path.suffix),
            "size_bytes": file_path.stat().st_size,
        })

    return files


def get_repo_structure(repo_path: Path, max_depth: int = 3) -> str:
    """Get a tree-like representation of the repo structure."""
    lines = []
    _build_tree(repo_path, repo_path, lines, max_depth, 0)
    return "\n".join(lines)


def _build_tree(root: Path, current: Path, lines: list, max_depth: int, depth: int):
    if depth > max_depth:
        return

    items = sorted(current.iterdir(), key=lambda p: (p.is_file(), p.name))
    for item in items:
        if item.name in SKIP_DIRS or item.name.startswith("."):
            continue

        indent = "  " * depth
        if item.is_dir():
            lines.append(f"{indent}{item.name}/")
            _build_tree(root, item, lines, max_depth, depth + 1)
        elif item.suffix in SUPPORTED_EXTENSIONS:
            lines.append(f"{indent}{item.name}")


def _detect_language(suffix: str) -> str:
    lang_map = {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".jsx": "javascript", ".tsx": "typescript", ".java": "java",
        ".go": "go", ".rs": "rust", ".rb": "ruby",
        ".md": "markdown", ".txt": "text", ".yaml": "yaml",
        ".yml": "yaml", ".toml": "toml", ".json": "json",
    }
    return lang_map.get(suffix, "unknown")
