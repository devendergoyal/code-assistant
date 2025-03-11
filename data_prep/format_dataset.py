"""
Converts clean function+docstring pairs into instruction-following and completion
JSONL formats, then splits into train/eval sets.

Usage:
    python -m data_prep.format_dataset
"""
from __future__ import annotations

import json
import logging
import random
import argparse
from pathlib import Path
from typing import Iterator

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

CLEAN_PATH = Path(__file__).parent / "output" / "clean_pairs.jsonl"
TRAIN_PATH = Path(__file__).parent / "output" / "train.jsonl"
EVAL_PATH = Path(__file__).parent / "output" / "eval.jsonl"

TRAIN_RATIO = 0.80
RANDOM_SEED = 42


def _docstring_to_instruction(docstring: str) -> str:
    """
    Converts a docstring into a natural-language instruction sentence.

    Takes the first sentence (up to the first period or newline) and prepends
    "Write a function to" if the docstring doesn't already start as an imperative.
    """
    first_sentence = docstring.split("\n")[0].split(".")[0].strip()
    lowered = first_sentence[0].lower() + first_sentence[1:] if first_sentence else first_sentence
    return f"Write a function to {lowered}."


def _extract_body_after_docstring(code: str) -> str:
    """
    Returns the function body with the docstring removed.

    Keeps the def line as part of the completion context, strips only the
    docstring block from the body.
    """
    lines = code.splitlines()
    in_docstring = False
    docstring_done = False
    result_lines = []

    for i, line in enumerate(lines):
        stripped = line.strip()

        if i == 0:
            result_lines.append(line)
            continue

        if not docstring_done:
            if stripped.startswith('"""') or stripped.startswith("'''"):
                quote = '"""' if stripped.startswith('"""') else "'''"
                if stripped.count(quote) >= 2 and len(stripped) > 3:
                    docstring_done = True
                    continue
                in_docstring = not in_docstring
                if not in_docstring:
                    docstring_done = True
                continue
            if in_docstring:
                continue
            if stripped == "":
                continue

        result_lines.append(line)

    return "\n".join(result_lines)


def to_instruction_format(pair: dict) -> dict:
    """
    Converts a raw pair to the Alpaca instruction-following format.

    Args:
        pair: Dict with function_name, docstring, code, file, line.

    Returns:
        Dict with keys: instruction, input, output.
    """
    instruction = _docstring_to_instruction(pair["docstring"])
    return {
        "instruction": instruction,
        "input": "",
        "output": pair["code"],
    }


def to_completion_format(pair: dict) -> dict:
    """
    Converts a raw pair to a prompt/completion format for FIM-style training.

    The prompt contains the def line and docstring; the completion is the body.

    Args:
        pair: Dict with function_name, docstring, code, file, line.

    Returns:
        Dict with keys: prompt, completion.
    """
    lines = pair["code"].splitlines()
    def_line = lines[0] if lines else ""
    indent = "    "
    docstring_block = f'{indent}"""{pair["docstring"]}"""\n'
    prompt = def_line + "\n" + docstring_block
    completion = _extract_body_after_docstring(pair["code"])
    body_only = "\n".join(completion.splitlines()[1:])
    return {
        "prompt": prompt,
        "completion": body_only,
    }


def load_pairs(path: Path) -> list[dict]:
    """
    Reads all JSON lines from a JSONL file and returns them as a list.

    Args:
        path: Path to the JSONL file.

    Returns:
        List of parsed dicts.
    """
    pairs = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def split_and_write(
    records: list[dict],
    train_path: Path,
    eval_path: Path,
    train_ratio: float,
    seed: int,
) -> tuple[int, int]:
    """
    Shuffles records and writes the train/eval split to separate JSONL files.

    Args:
        records: Full list of formatted records.
        train_path: Destination for training records.
        eval_path: Destination for evaluation records.
        train_ratio: Fraction of data for training (0–1).
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train_count, eval_count).
    """
    random.seed(seed)
    shuffled = records[:]
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * train_ratio)
    train_records = shuffled[:split_idx]
    eval_records = shuffled[split_idx:]

    for path, recs in [(train_path, train_records), (eval_path, eval_records)]:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")

    return len(train_records), len(eval_records)


def compute_token_stats(records: list[dict]) -> dict:
    """
    Approximates token counts (chars / 4) and returns min/max/avg stats.

    Args:
        records: List of formatted record dicts.

    Returns:
        Dict with avg_tokens, min_tokens, max_tokens.
    """
    lengths = [
        len(json.dumps(r)) // 4
        for r in records
    ]
    return {
        "avg_tokens": sum(lengths) // max(len(lengths), 1),
        "min_tokens": min(lengths),
        "max_tokens": max(lengths),
    }


def format_dataset(
    clean_path: Path,
    train_path: Path,
    eval_path: Path,
) -> None:
    """
    Main pipeline: load clean pairs → format → split → write.

    Args:
        clean_path: Path to clean_pairs.jsonl.
        train_path: Destination for train.jsonl.
        eval_path: Destination for eval.jsonl.
    """
    pairs = load_pairs(clean_path)
    logger.info("Loaded %d clean pairs", len(pairs))

    records = []
    for pair in pairs:
        records.append(to_instruction_format(pair))
        records.append(to_completion_format(pair))

    stats = compute_token_stats(records)
    train_count, eval_count = split_and_write(records, train_path, eval_path, TRAIN_RATIO, RANDOM_SEED)

    print(f"\nDataset formatting complete:")
    print(f"  Source pairs:   {len(pairs)}")
    print(f"  Total records:  {len(records)} (instruction + completion variants)")
    print(f"  Train:          {train_count}")
    print(f"  Eval:           {eval_count}")
    print(f"  Avg tokens/pair:  ~{stats['avg_tokens']}")
    print(f"  Min tokens/pair:  ~{stats['min_tokens']}")
    print(f"  Max tokens/pair:  ~{stats['max_tokens']}")
    print(f"  Train output: {train_path}")
    print(f"  Eval output:  {eval_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Format clean pairs into instruction-following JSONL.")
    parser.add_argument("--clean", type=Path, default=CLEAN_PATH)
    parser.add_argument("--train", type=Path, default=TRAIN_PATH)
    parser.add_argument("--eval", type=Path, default=EVAL_PATH)
    args = parser.parse_args()

    if not args.clean.exists():
        logger.error("Clean pairs file not found: %s", args.clean)
        logger.error("Run clean_dataset.py first.")
        raise SystemExit(1)

    format_dataset(args.clean, args.train, args.eval)


if __name__ == "__main__":
    main()
