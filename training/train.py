"""
QLoRA fine-tuning of CodeLlama-7B-Instruct on extracted function/docstring pairs.

Usage:
    python -m training.train

Requires: torch, transformers, peft, trl, bitsandbytes, accelerate, datasets, wandb
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

import torch
import wandb
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from trl import SFTTrainer

from training import config as cfg

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def build_bnb_config() -> BitsAndBytesConfig:
    """Constructs the 4-bit quantization config for QLoRA."""
    return BitsAndBytesConfig(
        load_in_4bit=cfg.LOAD_IN_4BIT,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=cfg.BNB_4BIT_USE_DOUBLE_QUANT,
        bnb_4bit_quant_type=cfg.BNB_4BIT_QUANT_TYPE,
    )


def build_lora_config() -> LoraConfig:
    """Constructs the LoRA adapter configuration."""
    return LoraConfig(
        r=cfg.LORA_R,
        lora_alpha=cfg.LORA_ALPHA,
        target_modules=cfg.LORA_TARGET_MODULES,
        lora_dropout=cfg.LORA_DROPOUT,
        bias=cfg.LORA_BIAS,
        task_type=TaskType.CAUSAL_LM,
    )


def build_training_args() -> TrainingArguments:
    """Constructs HuggingFace TrainingArguments from config."""
    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return TrainingArguments(
        output_dir=str(cfg.OUTPUT_DIR),
        num_train_epochs=cfg.NUM_TRAIN_EPOCHS,
        per_device_train_batch_size=cfg.PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=cfg.GRADIENT_ACCUMULATION_STEPS,
        learning_rate=cfg.LEARNING_RATE,
        warmup_ratio=cfg.WARMUP_RATIO,
        lr_scheduler_type=cfg.LR_SCHEDULER_TYPE,
        save_steps=cfg.SAVE_STEPS,
        logging_steps=cfg.LOGGING_STEPS,
        fp16=cfg.FP16,
        evaluation_strategy="steps",
        eval_steps=cfg.SAVE_STEPS,
        load_best_model_at_end=True,
        report_to="wandb",
        run_name=cfg.WANDB_RUN_NAME,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )


def format_instruction(sample: dict) -> str:
    """
    Formats a training sample into a single instruction-following string.

    Supports both instruction/output format (Alpaca-style) and
    prompt/completion format (FIM-style).

    Args:
        sample: Dict from the dataset with either 'instruction'+'output'
                or 'prompt'+'completion' keys.

    Returns:
        A formatted string ready for tokenization.
    """
    if "instruction" in sample:
        return (
            f"### Instruction:\n{sample['instruction']}\n\n"
            f"### Response:\n{sample['output']}"
        )
    return f"{sample['prompt']}\n{sample['completion']}"


def load_datasets(train_path: Path, eval_path: Path):
    """
    Loads train and eval JSONL datasets using HuggingFace datasets.

    Args:
        train_path: Path to train.jsonl.
        eval_path: Path to eval.jsonl.

    Returns:
        Tuple of (train_dataset, eval_dataset).
    """
    data_files = {
        "train": str(train_path),
        "eval": str(eval_path),
    }
    dataset = load_dataset("json", data_files=data_files)
    return dataset["train"], dataset["eval"]


def print_adapter_size(adapter_dir: Path) -> None:
    """Prints the total size of saved LoRA adapter files in MB."""
    total_bytes = sum(f.stat().st_size for f in adapter_dir.rglob("*") if f.is_file())
    print(f"Adapter size: {total_bytes / 1_048_576:.2f} MB")


def run_training() -> None:
    """
    Full training pipeline: load model → attach LoRA → train → save adapters.
    """
    wandb.init(project=cfg.WANDB_PROJECT, name=cfg.WANDB_RUN_NAME)

    logger.info("Loading tokenizer from %s", cfg.BASE_MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(cfg.BASE_MODEL_ID, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    logger.info("Loading base model in 4-bit ...")
    bnb_config = build_bnb_config()
    model = AutoModelForCausalLM.from_pretrained(
        cfg.BASE_MODEL_ID,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    logger.info("Attaching LoRA adapters ...")
    lora_config = build_lora_config()
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    logger.info("Loading datasets ...")
    train_dataset, eval_dataset = load_datasets(cfg.TRAIN_JSONL, cfg.EVAL_JSONL)
    logger.info("Train samples: %d | Eval samples: %d", len(train_dataset), len(eval_dataset))

    training_args = build_training_args()

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        formatting_func=format_instruction,
        max_seq_length=cfg.MAX_SEQ_LENGTH,
        packing=False,
    )

    logger.info("Starting training ...")
    trainer.train()

    eval_results = trainer.evaluate()
    print(f"\nFinal eval loss: {eval_results['eval_loss']:.4f}")

    logger.info("Saving LoRA adapters to %s ...", cfg.FINAL_ADAPTER_DIR)
    cfg.FINAL_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(cfg.FINAL_ADAPTER_DIR))
    tokenizer.save_pretrained(str(cfg.FINAL_ADAPTER_DIR))
    print_adapter_size(cfg.FINAL_ADAPTER_DIR)

    wandb.finish()
    print("\nTraining complete.")


if __name__ == "__main__":
    run_training()
