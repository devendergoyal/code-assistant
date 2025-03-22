"""
OpenAI-compatible FastAPI server for the fine-tuned CodeLlama model.

Implements /v1/models, /v1/chat/completions, /v1/completions, and /health.
Continue.dev and any OpenAI-compatible client can point to this server.

Usage:
    uvicorn serving.server:app --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from serving import config as cfg
from serving.model_loader import (
    get_device,
    get_model,
    get_tokenizer,
    is_adapter_loaded,
    is_model_loaded,
    load_model,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Server starting up — loading model ...")
    load_model()
    logger.info("Model ready. Server accepting requests.")
    yield
    logger.info("Server shutting down.")


app = FastAPI(title="Code Assistant API", version="1.0.0", lifespan=lifespan)


# ── Request / Response schemas ─────────────────────────────────────────────────

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = cfg.MODEL_NAME
    messages: List[ChatMessage]
    max_tokens: int = Field(default=cfg.MAX_NEW_TOKENS, le=4096)
    temperature: float = Field(default=cfg.TEMPERATURE, ge=0.0, le=2.0)
    stream: bool = False


class CompletionRequest(BaseModel):
    model: str = cfg.MODEL_NAME
    prompt: str
    suffix: str = ""
    max_tokens: int = Field(default=150, le=1024)
    temperature: float = Field(default=cfg.TEMPERATURE, ge=0.0, le=2.0)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _count_tokens(text: str) -> int:
    """Approximates token count as len(text) // 4 when a tokenizer is unavailable."""
    try:
        return len(get_tokenizer().encode(text))
    except Exception:
        return len(text) // 4


def _generate_text(prompt: str, max_new_tokens: int, temperature: float) -> str:
    """
    Runs inference on the loaded model for a given prompt string.

    Args:
        prompt: The full formatted prompt string.
        max_new_tokens: Maximum tokens to generate.
        temperature: Sampling temperature.

    Returns:
        Generated text string (model output only).
    """
    tokenizer = get_tokenizer()
    model = get_model()

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    do_sample = temperature > 0.0
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else 1.0,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_token_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_token_ids, skip_special_tokens=True)


def _messages_to_prompt(messages: List[ChatMessage]) -> str:
    """
    Converts a list of chat messages to a single CodeLlama-Instruct prompt string.

    Uses the [INST] ... [/INST] format expected by CodeLlama-Instruct.

    Args:
        messages: List of ChatMessage objects from the request.

    Returns:
        A formatted prompt string.
    """
    parts = []
    for msg in messages:
        if msg.role == "system":
            parts.append(f"<<SYS>>\n{msg.content}\n<</SYS>>\n")
        elif msg.role == "user":
            parts.append(f"[INST] {msg.content} [/INST]")
        elif msg.role == "assistant":
            parts.append(msg.content)
    return "\n".join(parts)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Returns server and model status for readiness probes."""
    return {
        "status": "ok" if is_model_loaded() else "loading",
        "model_loaded": is_model_loaded(),
        "adapter_loaded": is_adapter_loaded(),
        "device": get_device(),
    }


@app.get("/v1/models")
def list_models() -> Dict[str, Any]:
    """Returns the list of available models in OpenAI format."""
    return {
        "object": "list",
        "data": [
            {
                "id": cfg.MODEL_NAME,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "internal",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(request: ChatCompletionRequest) -> Dict[str, Any]:
    """
    OpenAI-compatible chat completions endpoint.

    Accepts messages in OpenAI format, runs inference, and returns the response
    in the exact OpenAI chat completion schema.
    """
    if not is_model_loaded():
        raise HTTPException(status_code=503, detail="Model is still loading.")

    prompt = _messages_to_prompt(request.messages)
    prompt_tokens = _count_tokens(prompt)

    generated = _generate_text(prompt, request.max_tokens, request.temperature)
    completion_tokens = _count_tokens(generated)

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": cfg.MODEL_NAME,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": generated},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


@app.post("/v1/completions")
def completions(request: CompletionRequest) -> Dict[str, Any]:
    """
    OpenAI-compatible completions endpoint with FIM (Fill-in-Middle) support.

    Builds a FIM-formatted prompt using CodeLlama's special tokens and returns
    the completion in OpenAI completions schema. Used by Continue.dev autocomplete.
    """
    if not is_model_loaded():
        raise HTTPException(status_code=503, detail="Model is still loading.")

    if request.suffix:
        prompt = f"<PRE>{request.prompt}<SUF>{request.suffix}<MID>"
    else:
        prompt = request.prompt

    prompt_tokens = _count_tokens(prompt)
    generated = _generate_text(prompt, request.max_tokens, request.temperature)
    completion_tokens = _count_tokens(generated)

    return {
        "id": f"cmpl-{uuid.uuid4().hex[:12]}",
        "object": "text_completion",
        "created": int(time.time()),
        "model": cfg.MODEL_NAME,
        "choices": [
            {
                "text": generated,
                "index": 0,
                "logprobs": None,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
