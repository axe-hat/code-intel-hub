"""LLM abstraction — supports Ollama (local) and HuggingFace Inference API.

Usage:
    from src.generation.llm import call_llm
    response = call_llm("Explain this function", max_tokens=1024)

Network calls are retried with exponential backoff (configurable via
LLM_MAX_RETRIES / LLM_TIMEOUT). On persistent failure a LLMError is raised
with an actionable message rather than a bare requests exception.
"""

import time

import requests

from src.config import (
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


def _with_retries(fn):
    """Call fn, retrying on transient network errors with exponential backoff."""
    last_exc = None
    for attempt in range(LLM_MAX_RETRIES + 1):
        try:
            return fn()
        except requests.exceptions.RequestException as exc:
            last_exc = exc
            if attempt < LLM_MAX_RETRIES:
                time.sleep(2 ** attempt)
    hint = (
        "Is Ollama running? Try `ollama serve`."
        if LLM_BACKEND == "ollama"
        else "Check HF_API_TOKEN and network connectivity."
    )
    raise LLMError(
        f"LLM backend '{LLM_BACKEND}' failed after {LLM_MAX_RETRIES + 1} attempt(s): "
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
    headers = {"Content-Type": "application/json"}
    if HF_API_TOKEN:
        headers["Authorization"] = f"Bearer {HF_API_TOKEN}"

    response = requests.post(
        f"https://api-inference.huggingface.co/models/{HF_MODEL}",
        headers=headers,
        json={
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": max_tokens,
                "temperature": temperature,
                "return_full_text": False,
            },
        },
        timeout=LLM_TIMEOUT,
    )
    response.raise_for_status()
    result = response.json()

    if isinstance(result, list) and result:
        return result[0].get("generated_text", "").strip()
    return str(result)
