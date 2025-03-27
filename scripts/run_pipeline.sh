#!/usr/bin/env bash
# End-to-end pipeline: extract → clean → format → train → serve
# Usage: bash scripts/run_pipeline.sh [--skip-training]
set -euo pipefail

SKIP_TRAINING=false
for arg in "$@"; do
  [[ "$arg" == "--skip-training" ]] && SKIP_TRAINING=true
done

echo "============================================"
echo "  Code Assistant — Full Pipeline"
echo "============================================"

# ── Step 1: Extract pairs ────────────────────────────────────────────────────
echo ""
echo "[1/5] Extracting function+docstring pairs ..."
python -m data_prep.extract_pairs \
  --source_dir data_prep/sample_data/example_codebase \
  --output data_prep/output/raw_pairs.jsonl

# ── Step 2: Clean dataset ────────────────────────────────────────────────────
echo ""
echo "[2/5] Cleaning and deduplicating dataset ..."
python -m data_prep.clean_dataset \
  --raw data_prep/output/raw_pairs.jsonl \
  --output data_prep/output/clean_pairs.jsonl

# ── Step 3: Format dataset ───────────────────────────────────────────────────
echo ""
echo "[3/5] Formatting into instruction-following JSONL ..."
python -m data_prep.format_dataset \
  --clean data_prep/output/clean_pairs.jsonl \
  --train data_prep/output/train.jsonl \
  --eval data_prep/output/eval.jsonl

# ── Step 4: Train (optional) ─────────────────────────────────────────────────
if [[ "$SKIP_TRAINING" == "false" ]]; then
  echo ""
  echo "[4/5] Fine-tuning CodeLlama-7B with QLoRA ..."
  echo "      (This requires a GPU with ≥16GB VRAM)"
  python -m training.train
else
  echo ""
  echo "[4/5] Skipping training (--skip-training flag set)"
fi

# ── Step 5: Start server ─────────────────────────────────────────────────────
echo ""
echo "[5/5] Starting OpenAI-compatible serving API on port 8080 ..."
echo "      Press Ctrl+C to stop."
uvicorn serving.server:app --host 0.0.0.0 --port 8080 --log-level info
