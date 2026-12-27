"""Python AST-aware source code chunker.

Splits `.py` files along complete function, method, and class boundaries
so RAG never slices a function body in half.
"""

import ast
from pathlib import Path

from triage.rag.models import CodeChunk

_IGNORED_DIRS = {".git", ".venv", "venv", "__pycache__", ".mypy_cache", ".pytest_cache", "node_modules"}


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    return "\n".join(lines[start_line - 1 : end_line]).strip()


def chunk_python_file(file_path: Path, repo_root: Path) -> list[CodeChunk]:
    """Parse a Python file via stdlib `ast` and extract function/method/class chunks."""
    raw_text = file_path.read_text(encoding="utf-8")
    if not raw_text.strip():
        return []

    try:
        tree = ast.parse(raw_text, filename=str(file_path))
    except SyntaxError:
        return []

    rel_path = file_path.relative_to(repo_root).as_posix()
    lines = raw_text.splitlines()
    chunks: list[CodeChunk] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_line = node.end_lineno or node.lineno
            source = _slice_lines(lines, node.lineno, end_line)
            if source:
                chunks.append(
                    CodeChunk(
                        chunk_id=f"{rel_path}::{node.name}",
                        file_path=rel_path,
                        symbol_name=node.name,
                        start_line=node.lineno,
                        end_line=end_line,
                        source=source,
                    )
                )
        elif isinstance(node, ast.ClassDef):
            methods = [
                item
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            ]
            if not methods:
                end_line = node.end_lineno or node.lineno
                source = _slice_lines(lines, node.lineno, end_line)
                if source:
                    chunks.append(
                        CodeChunk(
                            chunk_id=f"{rel_path}::{node.name}",
                            file_path=rel_path,
                            symbol_name=node.name,
                            start_line=node.lineno,
                            end_line=end_line,
                            source=source,
                        )
                    )
            else:
                class_header = lines[node.lineno - 1]
                for method in methods:
                    end_line = method.end_lineno or method.lineno
                    method_body = _slice_lines(lines, method.lineno, end_line)
                    source = f"{class_header}\n    {method_body}" if method_body else class_header
                    symbol = f"{node.name}.{method.name}"
                    chunks.append(
                        CodeChunk(
                            chunk_id=f"{rel_path}::{symbol}",
                            file_path=rel_path,
                            symbol_name=symbol,
                            start_line=method.lineno,
                            end_line=end_line,
                            source=source,
                        )
                    )

    if not chunks:
        chunks.append(
            CodeChunk(
                chunk_id=f"{rel_path}::<module>",
                file_path=rel_path,
                symbol_name="<module>",
                start_line=1,
                end_line=len(lines),
                source=raw_text.strip(),
            )
        )

    return chunks


def chunk_repository(repo_root: Path) -> list[CodeChunk]:
    """Recursively chunk all Python source files under `repo_root`."""
    all_chunks: list[CodeChunk] = []
    for path in sorted(repo_root.rglob("*.py")):
        if any(part in _IGNORED_DIRS for part in path.parts):
            continue
        all_chunks.extend(chunk_python_file(path, repo_root))
    return all_chunks
