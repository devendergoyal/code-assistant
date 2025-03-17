"""
Side-by-side evaluation of base CodeLlama vs fine-tuned model.

Runs a fixed set of test prompts through both models and prints outputs,
highlighting whether the fine-tuned model adopts internal coding patterns.

Usage:
    python -m training.evaluate
"""
from __future__ import annotations

import logging
import textwrap
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from training import config as cfg

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

TEST_PROMPTS = [
    "Write a function to deactivate a user by user_id",
    "Write a function to list orders by user with pagination",
    "Write a function to format an API response with data and status",
]

INTERNAL_PATTERNS = [
    "UserRole",
    "OrderStatus",
    "db.session",
    "PaymentService",
    "NotificationService",
    "format_api_response",
    "is_active",
    "paginate_query",
]

GENERATION_KWARGS = dict(
    max_new_tokens=256,
    temperature=0.2,
    do_sample=True,
    pad_token_id=2,
)


def build_bnb_config() -> BitsAndBytesConfig:
    """Returns the same 4-bit config used during training."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )


def load_base_model(model_id: str):
    """
    Loads the base CodeLlama model and tokenizer in 4-bit quantization.

    Args:
        model_id: HuggingFace model identifier.

    Returns:
        Tuple of (model, tokenizer).
    """
    logger.info("Loading base model: %s", model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=build_bnb_config(),
        device_map="auto",
    )
    return model, tokenizer


def load_finetuned_model(base_model_id: str, adapter_dir: Path):
    """
    Loads the base model and merges the LoRA adapters from adapter_dir.

    Args:
        base_model_id: HuggingFace model identifier for the base model.
        adapter_dir: Path to the saved LoRA adapter weights.

    Returns:
        Tuple of (merged_model, tokenizer).
    """
    logger.info("Loading fine-tuned model with adapters from %s", adapter_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=build_bnb_config(),
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    return model, tokenizer


def generate(model, tokenizer, prompt: str) -> str:
    """
    Runs a single inference pass and returns the generated text.

    Args:
        model: A loaded HuggingFace causal LM.
        tokenizer: Matching tokenizer.
        prompt: The instruction string to complete.

    Returns:
        Generated text string (model output only, without the prompt).
    """
    formatted = f"### Instruction:\n{prompt}\n\n### Response:\n"
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, **GENERATION_KWARGS)
    new_tokens = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def score_internal_patterns(text: str) -> list[str]:
    """
    Returns a list of internal patterns found in the generated text.

    Args:
        text: Generated code string.

    Returns:
        List of matched pattern strings from INTERNAL_PATTERNS.
    """
    return [p for p in INTERNAL_PATTERNS if p in text]


def print_comparison(prompt: str, base_output: str, ft_output: str) -> None:
    """Prints a formatted side-by-side comparison for a single test prompt."""
    width = 70
    print("\n" + "=" * width)
    print(f"PROMPT: {prompt}")
    print("=" * width)

    print("\n--- BASE MODEL OUTPUT ---")
    print(textwrap.indent(base_output.strip(), "  "))

    print("\n--- FINE-TUNED MODEL OUTPUT ---")
    print(textwrap.indent(ft_output.strip(), "  "))

    matched = score_internal_patterns(ft_output)
    if matched:
        print(f"\n  Internal patterns found: {', '.join(matched)}")
    else:
        print("\n  No internal patterns detected in fine-tuned output.")


def run_evaluation() -> None:
    """
    Loads both models, runs all test prompts, and prints comparisons.
    """
    if not cfg.FINAL_ADAPTER_DIR.exists():
        logger.error("Adapter directory not found: %s", cfg.FINAL_ADAPTER_DIR)
        logger.error("Run training/train.py first.")
        raise SystemExit(1)

    base_model, base_tokenizer = load_base_model(cfg.BASE_MODEL_ID)
    ft_model, ft_tokenizer = load_finetuned_model(cfg.BASE_MODEL_ID, cfg.FINAL_ADAPTER_DIR)

    for prompt in TEST_PROMPTS:
        base_out = generate(base_model, base_tokenizer, prompt)
        ft_out = generate(ft_model, ft_tokenizer, prompt)
        print_comparison(prompt, base_out, ft_out)

    print("\n\nEvaluation complete.")


if __name__ == "__main__":
    run_evaluation()
