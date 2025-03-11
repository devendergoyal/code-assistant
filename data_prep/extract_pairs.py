"""
Extracts function+docstring pairs from a Python codebase using the ast module.

Usage:
    python -m data_prep.extract_pairs --source_dir data_prep/sample_data/example_codebase
"""
from __future__ import annotations

import ast
import json
import logging
import argparse
from pathlib import Path
from typing import Iterator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_PATH = Path(__file__).parent / "output" / "raw_pairs.jsonl"


def iter_python_files(source_dir: Path) -> Iterator[Path]:
    """Yields all .py files found recursively under source_dir."""
    yield from source_dir.rglob("*.py")


def extract_pairs_from_file(filepath: Path) -> list[dict]:
    """
    Parses a single Python file and returns function+docstring pairs.

    Skips:
    - Functions with no docstring
    - Functions shorter than 3 lines (excluding the def line)
    - Dunder methods (__init__, __str__, etc.)
    - Test functions (name starts with test_)

    Args:
        filepath: Path to the .py source file.

    Returns:
        List of dicts with keys: function_name, docstring, code, file, line.
    """
    try:
        source = filepath.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Skipping %s: %s", filepath, exc)
        return []

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        logger.warning("Syntax error in %s: %s", filepath, exc)
        return []

    pairs = []
    source_lines = source.splitlines()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue

        name = node.name

        if name.startswith("__") and name.endswith("__"):
            continue
        if name.startswith("test_"):
            continue

        docstring = ast.get_docstring(node)
        if not docstring:
            continue

        start_line = node.lineno - 1
        end_line = node.end_lineno
        body_lines = end_line - start_line - 1
        if body_lines < 3:
            continue

        code_lines = source_lines[start_line:end_line]
        code = "\n".join(code_lines)

        pairs.append(
            {
                "function_name": name,
                "docstring": docstring.strip(),
                "code": code,
                "file": filepath.name,
                "line": node.lineno,
            }
        )

    return pairs


def extract_all(source_dir: Path, output_path: Path) -> int:
    """
    Walks source_dir, extracts pairs from every Python file, and writes JSONL.

    Args:
        source_dir: Root directory to search for .py files.
        output_path: Destination JSONL file path.

    Returns:
        Total number of pairs extracted.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    files_processed = 0

    with output_path.open("w", encoding="utf-8") as fout:
        for pyfile in iter_python_files(source_dir):
            pairs = extract_pairs_from_file(pyfile)
            for pair in pairs:
                fout.write(json.dumps(pair) + "\n")
            total += len(pairs)
            files_processed += 1
            logger.info("  %s → %d pairs", pyfile.name, len(pairs))

    print(f"\nExtracted {total} pairs from {files_processed} files")
    print(f"Output: {output_path}")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract function+docstring pairs from Python files.")
    parser.add_argument(
        "--source_dir",
        type=Path,
        default=Path(__file__).parent / "sample_data" / "example_codebase",
        help="Root directory containing Python source files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_PATH,
        help="Destination JSONL file for raw pairs.",
    )
    args = parser.parse_args()

    if not args.source_dir.exists():
        logger.error("Source directory not found: %s", args.source_dir)
        raise SystemExit(1)

    logger.info("Scanning %s ...", args.source_dir)
    extract_all(args.source_dir, args.output)


if __name__ == "__main__":
    main()
