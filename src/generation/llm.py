"""LLM abstraction — supports Ollama (local) and HuggingFace Inference Providers.

Usage:
    from src.generation.llm import call_llm
    response = call_llm("Explain this function", max_tokens=1024)

Network calls are retried with exponential backoff (configurable via
LLM_MAX_RETRIES / LLM_TIMEOUT). Connection errors, timeouts, 429 and 5xx
responses are retried; other 4xx responses (bad token, unknown model) are
permanent and fail at once. On failure a LLMError is raised with an
actionable message rather than a bare requests exception.
"""

import time

import requests

from src.config import (
    HF_ROUTER_URL,
    LLM_BACKEND,
    LLM_MODEL,
    OLLAMA_URL,
    HF_MODEL,
    HF_API_TOKEN,
    LLM_TIMEOUT,
    LLM_MAX_RETRIES,
)


class LLMError(RuntimeError):
    """Raised when the LLM backend cannot be reached or returns an error."""


def call_llm(prompt: str, max_tokens: int = 2048, temperature: float = 0.3) -> str:
    """Send a prompt to the configured LLM backend and return the response text."""
    if LLM_BACKEND == "ollama":
        return _with_retries(lambda: _call_ollama(prompt, max_tokens, temperature))
    elif LLM_BACKEND == "hf":
        return _with_retries(lambda: _call_hf(prompt, max_tokens, temperature))
    else:
        raise ValueError(f"Unknown LLM backend: {LLM_BACKEND}")


def _is_transient(exc: requests.exceptions.RequestException) -> bool:
    """True for errors worth retrying: no response, rate limit or server error."""
    response = getattr(exc, "response", None)
    if response is None:
        return True
    return response.status_code == 429 or response.status_code >= 500


def _with_retries(fn):
    """Call fn, retrying on transient network errors with exponential backoff."""
    last_exc = None
    attempts = 0
    for attempt in range(LLM_MAX_RETRIES + 1):
        attempts += 1
        try:
            return fn()
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            if not _is_transient(exc):
                break
            if attempt < LLM_MAX_RETRIES:
                time.sleep(2 ** attempt)
    hint = (
        "Is Ollama running? Try `ollama serve`."
        if LLM_BACKEND == "ollama"
        else "Check HF_API_TOKEN and network connectivity."
    )
    raise LLMError(
        f"LLM backend '{LLM_BACKEND}' failed after {attempts} attempt(s): "
        f"{last_exc}. {hint}"
    ) from last_exc


def _call_ollama(prompt: str, max_tokens: int, temperature: float) -> str:
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": temperature,
            },
        },
        timeout=LLM_TIMEOUT,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def _call_hf(prompt: str, max_tokens: int, temperature: float) -> str:
    """Call Hugging Face Inference Providers via the OpenAI-compatible router.

    The old serverless endpoint (api-inference.huggingface.co/models/...) has
    been replaced by router.huggingface.co/v1/chat/completions, which needs a
    token with the "Make calls to Inference Providers" permission.
    """
    if not HF_API_TOKEN:
        raise LLMError(
            "LLM_BACKEND=hf needs HF_API_TOKEN (a Hugging Face token with the "
            "'Make calls to Inference Providers' permission)."
        )
    response = requests.post(
        f"{HF_ROUTER_URL.rstrip('/')}/chat/completions",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {HF_API_TOKEN}",
        },
        json={
            "model": HF_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        },
        timeout=LLM_TIMEOUT,
    )
    response.raise_for_status()
    result = response.json()

    try:
        return (result["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"Unexpected response from Hugging Face router: {result!r:.300}") from exc
