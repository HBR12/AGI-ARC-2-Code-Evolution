"""
llm_client.py — DeepSeek LLM integration.

Provides a single `prompt_llm()` function that sends a prompt to the DeepSeek API
and returns the text response. Uses the OpenAI-compatible API with a custom base_url.

Configuration:
  - DEEPSEEK_API_KEY: Environment variable for your DeepSeek API key.
  - DEEPSEEK_MODEL:   Environment variable to override the default model (default: "deepseek-reasoner").
  - DEEPSEEK_BASE_URL: Environment variable to override the API base URL.

Thinking levels:
  - HIGH:   Used for mutation (generating new code) — uses the reasoning model.
  - MEDIUM: Used for transfer score evaluation.
  - LOW:    Used for simplicity scoring — uses the cheaper chat model.
"""

from __future__ import annotations

import os
import threading
from dotenv import load_dotenv

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

# Load environment variables from .env file
load_dotenv()

# ── Configuration ───────────────────────────────────────────────────────────

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

# deepseek-reasoner = R1 (reasoning, best quality, more expensive)
# deepseek-chat     = V3 (fast chat, cheaper, no extended thinking)
DEEPSEEK_MODEL_HIGH = "deepseek-v4-flash"
DEEPSEEK_MODEL_LOW = "deepseek-v4-flash"

# Pricing per 1M tokens (approximate, as of May 2026)
DEEPSEEK_COSTS = {
    "deepseek-reasoner": {
        "input_per_1m_tokens": 0.14,
        "output_per_1m_tokens": 0.28,
    },
    "deepseek-chat": {
        "input_per_1m_tokens": 0.14,
        "output_per_1m_tokens": 0.28,
    },
}


# ── Cost tracking ───────────────────────────────────────────────────────────

_cost_tracker = 0.0
_cost_lock = threading.Lock()


def _track_cost(model: str, input_tokens: int, output_tokens: int) -> None:
    """Add the cost of an API call to the global tracker."""
    global _cost_tracker
    costs = DEEPSEEK_COSTS.get(model, DEEPSEEK_COSTS["deepseek-chat"])
    cost = (
        input_tokens / 1_000_000 * costs["input_per_1m_tokens"]
        + output_tokens / 1_000_000 * costs["output_per_1m_tokens"]
    )
    with _cost_lock:
        _cost_tracker += cost


def get_current_cost() -> float:
    """Return the total accumulated API cost in USD."""
    with _cost_lock:
        return _cost_tracker


# ── Client singleton ────────────────────────────────────────────────────────

_client: OpenAI | None = None
_client_lock = threading.Lock()


def _get_client() -> OpenAI:
    """Lazily create and return the OpenAI-compatible client for DeepSeek."""
    global _client
    if _client is None:
        with _client_lock:
            # Double-checked locking: re-check after acquiring lock
            if _client is None:
                api_key = DEEPSEEK_API_KEY
                if not api_key:
                    raise ValueError(
                        "DEEPSEEK_API_KEY environment variable is not set. "
                        "Get your key from https://platform.deepseek.com/"
                    )
                _client = OpenAI(
                    api_key=api_key,
                    base_url=DEEPSEEK_BASE_URL,
                )
    return _client


# ── Main prompt function ───────────────────────────────────────────────────

@retry(
    stop=stop_after_attempt(4),
    wait=wait_random_exponential(multiplier=5, max=120),
    reraise=True,
)
def prompt_llm(prompt: str, thinking_level: str = "high") -> str:
    """
    Send a prompt to DeepSeek and return the text response.

    Args:
        prompt:         The user prompt text.
        thinking_level: One of "high", "medium", or "low".
                        - "high"/"medium" → deepseek-reasoner (R1, reasoning model)
                        - "low" → deepseek-chat (V3, fast/cheap model)

    Returns:
        The LLM's text response.

    Raises:
        ValueError: If DEEPSEEK_API_KEY is not set.
        RuntimeError: If the API call fails after retries.
    """
    client = _get_client()

    # Select model based on thinking level
    if thinking_level in ("high", "medium"):
        model = DEEPSEEK_MODEL_HIGH
    else:
        model = DEEPSEEK_MODEL_LOW

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            timeout=600,
        )

        # Track costs
        if response.usage:
            _track_cost(
                model,
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
            )

        # Extract text from the response
        if response.choices and response.choices[0].message.content:
            return response.choices[0].message.content

        raise RuntimeError("DeepSeek response did not contain text content.")

    except Exception as e:
        print(f"DeepSeek API call failed ({model}): {e}")
        raise
