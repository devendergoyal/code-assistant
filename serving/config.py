"""
Runtime configuration for the serving API, sourced entirely from env vars.
"""
from __future__ import annotations

import os
from pathlib import Path

BASE_MODEL_ID: str = os.getenv("BASE_MODEL_ID", "codellama/CodeLlama-7b-Instruct-hf")
ADAPTER_PATH: str = os.getenv(
    "ADAPTER_PATH",
    str(Path(__file__).parent.parent / "training" / "output" / "final_adapter"),
)
MODEL_NAME: str = os.getenv("MODEL_NAME", "codellama-internal")
HOST: str = os.getenv("HOST", "0.0.0.0")
PORT: int = int(os.getenv("PORT", "8080"))
MAX_NEW_TOKENS: int = int(os.getenv("MAX_NEW_TOKENS", "512"))
TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.2"))
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "info")
