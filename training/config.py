"""
Training hyperparameters and path configuration for QLoRA fine-tuning.

All values can be overridden via environment variables prefixed with TRAIN_.
"""
from __future__ import annotations

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent

TRAIN_JSONL = Path(os.getenv("TRAIN_DATA_PATH", str(ROOT.parent / "data_prep" / "output" / "train.jsonl")))
EVAL_JSONL = Path(os.getenv("EVAL_DATA_PATH", str(ROOT.parent / "data_prep" / "output" / "eval.jsonl")))
OUTPUT_DIR = Path(os.getenv("TRAIN_OUTPUT_DIR", str(ROOT / "output")))
FINAL_ADAPTER_DIR = OUTPUT_DIR / "final_adapter"

# ── Base model ────────────────────────────────────────────────────────────────
BASE_MODEL_ID: str = os.getenv("BASE_MODEL_ID", "codellama/CodeLlama-7b-Instruct-hf")

# ── Quantization (BitsAndBytes) ───────────────────────────────────────────────
LOAD_IN_4BIT: bool = True
BNB_4BIT_COMPUTE_DTYPE: str = "float16"
BNB_4BIT_USE_DOUBLE_QUANT: bool = True
BNB_4BIT_QUANT_TYPE: str = "nf4"

# ── LoRA ──────────────────────────────────────────────────────────────────────
LORA_R: int = int(os.getenv("LORA_R", "16"))
LORA_ALPHA: int = int(os.getenv("LORA_ALPHA", "32"))
LORA_DROPOUT: float = float(os.getenv("LORA_DROPOUT", "0.05"))
LORA_TARGET_MODULES: list[str] = ["q_proj", "v_proj", "k_proj", "o_proj"]
LORA_BIAS: str = "none"
LORA_TASK_TYPE: str = "CAUSAL_LM"

# ── Training args ─────────────────────────────────────────────────────────────
NUM_TRAIN_EPOCHS: int = int(os.getenv("NUM_EPOCHS", "3"))
PER_DEVICE_TRAIN_BATCH_SIZE: int = int(os.getenv("TRAIN_BATCH_SIZE", "4"))
GRADIENT_ACCUMULATION_STEPS: int = int(os.getenv("GRAD_ACCUM_STEPS", "4"))
LEARNING_RATE: float = float(os.getenv("LEARNING_RATE", "2e-4"))
WARMUP_RATIO: float = float(os.getenv("WARMUP_RATIO", "0.03"))
LR_SCHEDULER_TYPE: str = os.getenv("LR_SCHEDULER", "cosine")
SAVE_STEPS: int = int(os.getenv("SAVE_STEPS", "100"))
LOGGING_STEPS: int = int(os.getenv("LOGGING_STEPS", "10"))
FP16: bool = True
MAX_SEQ_LENGTH: int = int(os.getenv("MAX_SEQ_LENGTH", "2048"))

# ── Wandb ─────────────────────────────────────────────────────────────────────
WANDB_PROJECT: str = os.getenv("WANDB_PROJECT", "code-assistant-finetune")
WANDB_RUN_NAME: str = os.getenv("WANDB_RUN_NAME", "codellama-qlora-v1")
