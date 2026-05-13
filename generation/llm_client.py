"""
Thin wrapper around the `openai` client pointed at Ollama.

All configuration comes from config/settings.py. Exceptions from the underlying
HTTP client are collapsed into a single LLMError so callers don't need to know
about openai's exception hierarchy.

One retry on transient connection errors. Otherwise the error propagates.
Supports both blocking and streaming chat completions.
"""

from __future__ import annotations

from collections.abc import Generator
from typing import Any

from openai import APIConnectionError, APITimeoutError, OpenAI

from config import settings


class LLMError(Exception):
    """Raised for any LLM call failure (after the single retry)."""


# Module-level singleton client. Reused across all calls.
_CLIENT: OpenAI | None = None


def _get_client() -> OpenAI:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = OpenAI(
            base_url=settings.LLM_BASE_URL,
            api_key=settings.LLM_API_KEY,
            timeout=settings.LLM_TIMEOUT_S,
        )
    return _CLIENT


def _call_once(messages: list[dict]) -> str:
    client = _get_client()
    resp = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=messages,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        stream=False,
    )
    content = (resp.choices[0].message.content or "").strip()
    if not content:
        raise LLMError("LLM returned an empty response.")
    return content


def generate(messages: list[dict]) -> str:
    """
    Send chat messages to the LLM and return the generated reply.

    Retries once on transient connection/timeout errors. Other failures
    (malformed request, model not found, auth) are not retried.

    Parameters
    ----------
    messages : list[dict]
        OpenAI chat format: [{"role": ..., "content": ...}, ...]

    Returns
    -------
    str
        The assistant's reply, with leading/trailing whitespace stripped.

    Raises
    ------
    LLMError
        Any failure from the underlying client, including empty response.
    """
    if not messages:
        raise LLMError("messages must be a non-empty list")

    try:
        return _call_once(messages)
    except (APIConnectionError, APITimeoutError) as e:
        # One retry on transient network errors only.
        try:
            return _call_once(messages)
        except Exception as e2:  # noqa: BLE001
            raise LLMError(
                f"LLM call failed after 1 retry "
                f"({type(e).__name__} -> {type(e2).__name__}): {e2}"
            ) from e2


def generate_stream(messages: list[dict]) -> Generator[str, None, None]:
    """
    Stream tokens from the LLM one at a time.

    Yields each content delta as a string. Callers should concatenate them
    to form the full response.

    Raises
    ------
    LLMError
        Any failure from the underlying client.
    """
    if not messages:
        raise LLMError("messages must be a non-empty list")

    client = _get_client()
    try:
        stream = client.chat.completions.create(
            model=settings.LLM_MODEL,
            messages=messages,
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield delta
    except (APIConnectionError, APITimeoutError) as e:
        raise LLMError(f"LLM streaming failed: {e}") from e
    except Exception as e:  # noqa: BLE001
        raise LLMError(f"LLM streaming error: {e}") from e
    except Exception as e:  # noqa: BLE001
        raise LLMError(f"{type(e).__name__}: {e}") from e


def healthcheck() -> bool:
    """
    Cheap round-trip test: ask the LLM to return a single token.
    Returns True if Ollama is reachable and the model responds, False otherwise.
    """
    try:
        reply = generate(
            [
                {"role": "system", "content": "You respond with exactly one word."},
                {"role": "user", "content": "Say OK."},
            ]
        )
        return len(reply) > 0
    except LLMError:
        return False