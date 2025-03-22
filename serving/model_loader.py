"""
Singleton model loader that merges LoRA adapters into the base CodeLlama model.

Called once at server startup; subsequent requests use the cached instance.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from serving import config as cfg

logger = logging.getLogger(__name__)

_model: Optional[AutoModelForCausalLM] = None
_tokenizer: Optional[AutoTokenizer] = None
_adapter_loaded: bool = False


def _build_bnb_config() -> BitsAndBytesConfig:
    """Returns 4-bit quantization config for inference."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )


def load_model() -> None:
    """
    Loads the base model and merges LoRA adapters. No-op if already loaded.

    The adapter directory is read from ADAPTER_PATH env var. If the directory
    does not exist, the base model is served without adapters (useful for testing).
    """
    global _model, _tokenizer, _adapter_loaded

    if _model is not None:
        return

    logger.info("Loading tokenizer from %s", cfg.BASE_MODEL_ID)
    _tokenizer = AutoTokenizer.from_pretrained(cfg.BASE_MODEL_ID)
    _tokenizer.pad_token = _tokenizer.eos_token

    logger.info("Loading base model in 4-bit ...")
    base = AutoModelForCausalLM.from_pretrained(
        cfg.BASE_MODEL_ID,
        quantization_config=_build_bnb_config(),
        device_map="auto",
        trust_remote_code=True,
    )

    adapter_path = Path(cfg.ADAPTER_PATH)
    if adapter_path.exists():
        logger.info("Merging LoRA adapters from %s ...", adapter_path)
        _model = PeftModel.from_pretrained(base, str(adapter_path))
        _adapter_loaded = True
        logger.info("Adapters merged successfully.")
    else:
        logger.warning("Adapter path not found (%s); serving base model only.", adapter_path)
        _model = base
        _adapter_loaded = False

    _model.eval()
    device = next(_model.parameters()).device
    logger.info("Model ready on device: %s", device)


def get_model() -> AutoModelForCausalLM:
    """Returns the loaded model, raising if load_model() has not been called."""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() first.")
    return _model


def get_tokenizer() -> AutoTokenizer:
    """Returns the loaded tokenizer, raising if load_model() has not been called."""
    if _tokenizer is None:
        raise RuntimeError("Tokenizer not loaded. Call load_model() first.")
    return _tokenizer


def is_model_loaded() -> bool:
    """Returns True if the model has been successfully loaded."""
    return _model is not None


def is_adapter_loaded() -> bool:
    """Returns True if LoRA adapters were found and merged."""
    return _adapter_loaded


def get_device() -> str:
    """Returns the device string (e.g. 'cuda:0' or 'cpu') of the loaded model."""
    if _model is None:
        return "not_loaded"
    return str(next(_model.parameters()).device)
