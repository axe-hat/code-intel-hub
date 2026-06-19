"""AST-based code chunking — splits Python files by functions and classes.

Supported languages:
  - Python: Full AST parsing (functions, classes, module docstrings)
  - Other languages: Fallback to line-based chunking with configurable max size
"""

import ast
from pathlib import Path


def chunk_python_file(content: str, file_path: str, repo: str) -> list[dict]:
    """Parse a Python file using AST and extract function/class chunks."""
    chunks = []

    try:
        tree = ast.parse(content)
    except SyntaxError:
        # Fall back to simple chunking for unparseable files
        return _fallback_chunk(content, file_path, repo)

    # Module-level docstring
    module_doc = ast.get_docstring(tree)
    if module_doc:
        chunks.append({
            "text": module_doc,
            "metadata": {
                "repo": repo,
                "file_path": file_path,
                "language": "python",
                "type": "module_docstring",
                "name": Path(file_path).stem,
                "line_start": 1,
                "line_end": len(module_doc.split("\n")),
                "chunk_id": f"{repo}__{file_path.replace('/', '_')}__module_doc",
            }
        })

    # Extract imports for context
    imports = _extract_imports(tree)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_source = ast.get_source_segment(content, node)
            if not func_source:
                continue

            chunks.append({
                "text": func_source,
                "metadata": {
                    "repo": repo,
                    "file_path": file_path,
                    "language": "python",
                    "type": "function",
                    "name": node.name,
                    "line_start": node.lineno,
                    "line_end": node.end_lineno or node.lineno,
                    "docstring": ast.get_docstring(node) or "",
                    "args": [arg.arg for arg in node.args.args],
                    "imports": imports,
                    "chunk_id": f"{repo}__{file_path.replace('/', '_')}__{node.name}",
                }
            })

        elif isinstance(node, ast.ClassDef):
            class_source = ast.get_source_segment(content, node)
            if not class_source:
                continue

            methods = [
                n.name for n in node.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]

            chunks.append({
                "text": class_source,
                "metadata": {
                    "repo": repo,
                    "file_path": file_path,
                    "language": "python",
                    "type": "class",
                    "name": node.name,
                    "line_start": node.lineno,
                    "line_end": node.end_lineno or node.lineno,
                    "docstring": ast.get_docstring(node) or "",
                    "methods": methods,
                    "imports": imports,
                    "chunk_id": f"{repo}__{file_path.replace('/', '_')}__{node.name}",
                }
            })

    # If no functions/classes found, chunk the whole file
    if not chunks:
        return _fallback_chunk(content, file_path, repo)

    return chunks


def chunk_code_file(content: str, file_path: str, repo: str, language: str) -> list[dict]:
    """Route to the appropriate chunker based on language."""
    if language == "python":
        return chunk_python_file(content, file_path, repo)
    return _fallback_chunk(content, file_path, repo, language)


def _fallback_chunk(content: str, file_path: str, repo: str, language: str = "python") -> list[dict]:
    """Simple line-based chunking for non-Python or unparseable files."""
    max_chars = 1500
    chunks = []
    lines = content.split("\n")

    current_chunk = []
    current_len = 0

    for i, line in enumerate(lines):
        current_chunk.append(line)
        current_len += len(line) + 1

        if current_len >= max_chars:
            chunk_text = "\n".join(current_chunk)
            start_line = i - len(current_chunk) + 2
            chunks.append({
                "text": chunk_text,
                "metadata": {
                    "repo": repo,
                    "file_path": file_path,
                    "language": language,
                    "type": "code_block",
                    "name": f"{Path(file_path).stem}_chunk_{len(chunks)}",
                    "line_start": start_line,
                    "line_end": i + 1,
                    "chunk_id": f"{repo}__{file_path.replace('/', '_')}__chunk_{len(chunks)}",
                }
            })
            current_chunk = []
            current_len = 0

    if current_chunk:
        chunk_text = "\n".join(current_chunk)
        start_line = len(lines) - len(current_chunk) + 1
        chunks.append({
            "text": chunk_text,
            "metadata": {
                "repo": repo,
                "file_path": file_path,
                "language": language,
                "type": "code_block",
                "name": f"{Path(file_path).stem}_chunk_{len(chunks)}",
                "line_start": start_line,
                "line_end": len(lines),
                "chunk_id": f"{repo}__{file_path.replace('/', '_')}__chunk_{len(chunks)}",
            }
        })

    return chunks


def _extract_imports(tree: ast.Module) -> list[str]:
    """Extract import names from an AST."""
    imports = []
    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
    return imports
