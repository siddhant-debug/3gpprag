from __future__ import annotations

import json
import logging
from typing import AsyncGenerator

import httpx

import config
from generation.assembler import assemble_context, build_prompt

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Non-recoverable LLM error: connection failure, bad response, non-400 HTTP error."""


class LLMOverflowError(LLMError):
    """HTTP 400 indicating context window exceeded. Caller halves chunks and retries."""


async def stream_llm(prompt: str) -> AsyncGenerator[str, None]:
    """Stream tokens from the LLM. Raises LLMOverflowError on context-length HTTP 400."""
    url = f"{config.LLM_BASE_URL.rstrip('/')}/chat/completions"
    payload = {
        "model": config.LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": config.LLM_MAX_TOKENS,
        "temperature": config.LLM_TEMPERATURE,
        "stream": True,
    }
    headers = {"Authorization": f"Bearer {config.API_KEY}"}

    try:
        timeout = httpx.Timeout(connect=10.0, read=300.0, write=30.0, pool=10.0)
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as response:
                if response.status_code == 400:
                    body = await response.aread()
                    decoded = body.decode(errors="replace")
                    lower = decoded.lower()
                    if any(kw in lower for kw in ("n_ctx", "context_length", "context length", "too long", "prompt too long", "exceed")):
                        raise LLMOverflowError(decoded[:300])
                    raise LLMError(f"HTTP 400: {decoded[:300]}")

                response.raise_for_status()

                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data.strip() == "[DONE]":
                        return
                    try:
                        token = json.loads(data)["choices"][0]["delta"].get("content", "")
                        if token:
                            yield token
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue

    except (LLMOverflowError, LLMError):
        raise
    except httpx.ConnectError as exc:
        raise LLMError(f"Cannot connect to LLM at {url}: {exc}") from exc
    except httpx.TimeoutException as exc:
        raise LLMError(f"LLM request timed out: {exc}") from exc
    except httpx.HTTPStatusError as exc:
        raise LLMError(f"LLM HTTP error {exc.response.status_code}") from exc


async def stream_with_retry(
    chroma_chunks: list[dict],
    structured_text: str | None,
    question: str,
    max_attempts: int = 2,
) -> AsyncGenerator[tuple[str, list[dict]], None]:
    """Assemble context, stream LLM, retry with halved chunks on overflow.

    Yields:
        ("__sources__", used_chunks)  — before any tokens (re-emitted on retry)
        (token_string, [])            — one per LLM output token
        ("__error__", [])             — on unrecoverable failure
        ("__done__", [])              — always the final item
    """
    current_chunks = chroma_chunks[:]

    for attempt in range(max_attempts):
        context, used_chunks = assemble_context(current_chunks, structured_text)
        prompt = build_prompt(context, question)

        yield ("__sources__", used_chunks)

        try:
            async for token in stream_llm(prompt):
                yield (token, [])
            yield ("__done__", [])
            return

        except LLMOverflowError:
            if attempt < max_attempts - 1:
                current_chunks = current_chunks[: len(current_chunks) // 2]
                logger.warning(
                    "stream_with_retry: overflow on attempt %d, retrying with %d chunks",
                    attempt + 1,
                    len(current_chunks),
                )
                continue
            logger.error("stream_with_retry: overflow after %d attempts", max_attempts)
            yield ("__error__", [])
            yield ("__done__", [])
            return

        except Exception as exc:
            logger.exception("stream_with_retry: unrecoverable error: %s", exc)
            yield ("__error__", [])
            yield ("__done__", [])
            return
