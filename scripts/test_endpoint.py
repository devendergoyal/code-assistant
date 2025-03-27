"""
Integration test script for the serving API.

Tests /v1/models, /v1/chat/completions, and /v1/completions endpoints.
Prints PASS/FAIL with response time for each test.

Usage:
    python scripts/test_endpoint.py [--base-url http://localhost:8080]
"""
from __future__ import annotations

import argparse
import time
from typing import Any

import requests

DEFAULT_BASE_URL = "http://localhost:8080"


def _post(url: str, payload: dict, timeout: int = 120) -> tuple[int, dict, float]:
    """
    Sends a POST request and returns (status_code, json_body, elapsed_ms).

    Args:
        url: Full endpoint URL.
        payload: JSON-serializable request body.
        timeout: Request timeout in seconds.

    Returns:
        Tuple of (HTTP status code, response dict, elapsed milliseconds).
    """
    start = time.perf_counter()
    resp = requests.post(url, json=payload, timeout=timeout)
    elapsed_ms = (time.perf_counter() - start) * 1000
    try:
        body = resp.json()
    except Exception:
        body = {"raw": resp.text}
    return resp.status_code, body, elapsed_ms


def _get(url: str, timeout: int = 30) -> tuple[int, Any, float]:
    """Sends a GET request and returns (status_code, json_body, elapsed_ms)."""
    start = time.perf_counter()
    resp = requests.get(url, timeout=timeout)
    elapsed_ms = (time.perf_counter() - start) * 1000
    try:
        body = resp.json()
    except Exception:
        body = {"raw": resp.text}
    return resp.status_code, body, elapsed_ms


def test_list_models(base_url: str) -> bool:
    """
    Verifies that GET /v1/models returns a non-empty model list.

    Args:
        base_url: Server base URL.

    Returns:
        True if the test passes.
    """
    status, body, elapsed = _get(f"{base_url}/v1/models")
    passed = status == 200 and len(body.get("data", [])) > 0
    label = "PASS" if passed else "FAIL"
    print(f"[{label}] GET /v1/models — {elapsed:.0f}ms")
    if not passed:
        print(f"       Status: {status} | Body: {body}")
    else:
        model_ids = [m["id"] for m in body["data"]]
        print(f"       Models: {model_ids}")
    return passed


def test_chat_completions(base_url: str) -> bool:
    """
    Verifies that POST /v1/chat/completions returns a valid assistant message.

    Args:
        base_url: Server base URL.

    Returns:
        True if the test passes.
    """
    payload = {
        "model": "codellama-internal",
        "messages": [
            {"role": "user", "content": "Write a function to get user by email"}
        ],
        "max_tokens": 200,
        "temperature": 0.1,
    }
    status, body, elapsed = _post(f"{base_url}/v1/chat/completions", payload)
    choices = body.get("choices", [])
    passed = status == 200 and len(choices) > 0 and choices[0].get("message", {}).get("content")
    label = "PASS" if passed else "FAIL"
    print(f"[{label}] POST /v1/chat/completions — {elapsed:.0f}ms")
    if passed:
        content_preview = choices[0]["message"]["content"][:120].replace("\n", " ")
        print(f"       Response preview: {content_preview!r}")
    else:
        print(f"       Status: {status} | Body: {str(body)[:300]}")
    return passed


def test_completions_fim(base_url: str) -> bool:
    """
    Verifies that POST /v1/completions handles FIM autocomplete requests.

    Args:
        base_url: Server base URL.

    Returns:
        True if the test passes.
    """
    payload = {
        "model": "codellama-internal",
        "prompt": "def get_user_by_email(email: str) -> User:\n    \"\"\"Retrieves a user by email address.\"\"\"\n    ",
        "suffix": "\n    return user",
        "max_tokens": 100,
        "temperature": 0.1,
    }
    status, body, elapsed = _post(f"{base_url}/v1/completions", payload)
    choices = body.get("choices", [])
    passed = status == 200 and len(choices) > 0 and choices[0].get("text") is not None
    label = "PASS" if passed else "FAIL"
    print(f"[{label}] POST /v1/completions (FIM autocomplete) — {elapsed:.0f}ms")
    if passed:
        text_preview = choices[0]["text"][:120].replace("\n", " ")
        print(f"       Completion preview: {text_preview!r}")
    else:
        print(f"       Status: {status} | Body: {str(body)[:300]}")
    return passed


def test_health(base_url: str) -> bool:
    """
    Verifies that GET /health returns model_loaded=True.

    Args:
        base_url: Server base URL.

    Returns:
        True if the test passes.
    """
    status, body, elapsed = _get(f"{base_url}/health")
    passed = status == 200 and body.get("model_loaded") is True
    label = "PASS" if passed else "FAIL"
    print(f"[{label}] GET /health — {elapsed:.0f}ms")
    if passed:
        print(f"       device={body.get('device')} adapter={body.get('adapter_loaded')}")
    else:
        print(f"       Status: {status} | Body: {body}")
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the code-assistant serving API.")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Server base URL")
    args = parser.parse_args()

    print(f"\nTesting API at {args.base_url}\n" + "-" * 50)

    results = [
        test_health(args.base_url),
        test_list_models(args.base_url),
        test_chat_completions(args.base_url),
        test_completions_fim(args.base_url),
    ]

    passed = sum(results)
    total = len(results)
    print(f"\n{'-' * 50}")
    print(f"Results: {passed}/{total} tests passed")
    if passed < total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
