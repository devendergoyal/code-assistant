"""
Filters, deduplicates, and validates raw function+docstring pairs.

Reads from output/raw_pairs.jsonl, applies quality filters,
removes duplicates, and writes output/clean_pairs.jsonl.

Usage:
    python -m data_prep.clean_dataset
"""
from __future__ import annotations

import json
import logging
import argparse
import hashlib
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

RAW_PATH = Path(__file__).parent / "output" / "raw_pairs.jsonl"
CLEAN_PATH = Path(__file__).parent / "output" / "clean_pairs.jsonl"

MIN_DOCSTRING_WORDS = 5
MIN_CODE_CHARS = 80
MAX_CODE_CHARS = 4096


def code_fingerprint(code: str) -> str:
    """Returns a stable hash of normalized code for deduplication."""
    normalized = " ".join(code.split())
    return hashlib.md5(normalized.encode()).hexdigest()


def is_valid_pair(pair: dict) -> tuple[bool, str]:
    """
    Validates a single pair against quality rules.

    Args:
        pair: Dict with keys function_name, docstring, code, file, line.

    Returns:
        (True, "") if valid, (False, reason) if invalid.
    """
    docstring = pair.get("docstring", "")
    code = pair.get("code", "")

    if len(docstring.split()) < MIN_DOCSTRING_WORDS:
        return False, "docstring too short"
    if len(code) < MIN_CODE_CHARS:
        return False, "code too short"
    if len(code) > MAX_CODE_CHARS:
        return False, "code too long"
    if "TODO" in docstring.upper() and len(docstring.split()) < 10:
        return False, "placeholder docstring"
    if "pass" == code.strip().split("\n")[-1].strip():
        return False, "function body is only pass"

    return True, ""


def clean_dataset(raw_path: Path, clean_path: Path) -> int:
    """
    Reads raw pairs, applies filters and deduplication, writes clean output.

    Args:
        raw_path: Path to the raw JSONL file produced by extract_pairs.py.
        clean_path: Destination JSONL path for cleaned pairs.

    Returns:
        Number of pairs written to clean_path.
    """
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    seen_fingerprints: set[str] = set()

    total_read = 0
    rejected_invalid = 0
    rejected_duplicate = 0
    written = 0

    with raw_path.open(encoding="utf-8") as fin, clean_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            total_read += 1

            try:
                pair = json.loads(line)
            except json.JSONDecodeError as exc:
                logger.warning("Skipping malformed JSON line: %s", exc)
                continue

            valid, reason = is_valid_pair(pair)
            if not valid:
                rejected_invalid += 1
                logger.debug("Rejected %s from %s: %s", pair.get("function_name"), pair.get("file"), reason)
                continue

            fp = code_fingerprint(pair["code"])
            if fp in seen_fingerprints:
                rejected_duplicate += 1
                continue
            seen_fingerprints.add(fp)

            fout.write(json.dumps(pair) + "\n")
            written += 1

    print(f"\nDataset cleaning complete:")
    print(f"  Total read:         {total_read}")
    print(f"  Rejected (invalid): {rejected_invalid}")
    print(f"  Rejected (dupes):   {rejected_duplicate}")
    print(f"  Written (clean):    {written}")
    print(f"  Output: {clean_path}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean and deduplicate raw extracted pairs.")
    parser.add_argument("--raw", type=Path, default=RAW_PATH)
    parser.add_argument("--output", type=Path, default=CLEAN_PATH)
    args = parser.parse_args()

    if not args.raw.exists():
        logger.error("Raw pairs file not found: %s", args.raw)
        logger.error("Run extract_pairs.py first.")
        raise SystemExit(1)

    clean_dataset(args.raw, args.output)


if __name__ == "__main__":
    main()
