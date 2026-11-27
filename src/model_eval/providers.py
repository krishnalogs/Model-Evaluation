from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import httpx

from .cache import CachedGeneration, ResponseCache
from .config import EvaluationConfig, ModelConfig, get_api_key

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenerationResult:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_ms: float
    cached: bool
    error: str | None = None


class ModelRunner:
    def __init__(
        self,
        config: EvaluationConfig,
        cache: ResponseCache,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.config = config
        self.cache = cache
        self.client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(config.timeout_seconds),
            limits=httpx.Limits(max_connections=config.concurrency),
        )
        self._owns_client = client is None
        self._semaphore = asyncio.Semaphore(config.concurrency)

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()

    async def generate(self, model: ModelConfig, prompt: str) -> GenerationResult:
        cache_key = self.cache.key_for(model, self.config.system_prompt, prompt)
        cached = self.cache.get(cache_key)
        if cached is not None:
            return GenerationResult(
                cached.text, cached.input_tokens, cached.output_tokens, 0.0, True
            )

        async with self._semaphore:
            started = time.perf_counter()
            try:
                response = await self._request_with_retries(model, prompt)
                result = self._parse_response(model, response)
                latency_ms = (time.perf_counter() - started) * 1000
                self.cache.put(
                    cache_key,
                    CachedGeneration(result.text, result.input_tokens, result.output_tokens),
                )
                return GenerationResult(
                    result.text, result.input_tokens, result.output_tokens, latency_ms, False
                )
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
                logger.warning("Generation failed for %s: %s", model.name, error)
                return GenerationResult(
                    "", None, None, (time.perf_counter() - started) * 1000, False,
                    error=str(error),
                )

    async def _request_with_retries(self, model: ModelConfig, prompt: str) -> dict[str, Any]:
        for attempt in range(self.config.retries + 1):
            try:
                response = await self._request(model, prompt)
                if response.status_code in {429, 500, 502, 503, 504}:
                    if attempt < self.config.retries:
                        await asyncio.sleep(
                            self.config.retry_backoff_seconds * (2**attempt)
                        )
                        continue
                response.raise_for_status()
                return response.json()
            except httpx.TransportError:
                if attempt >= self.config.retries:
                    raise
                await asyncio.sleep(self.config.retry_backoff_seconds * (2**attempt))
        raise RuntimeError("Request retry loop ended unexpectedly.")

    async def _request(self, model: ModelConfig, prompt: str) -> httpx.Response:
        api_key = get_api_key(model)
        if model.provider in {"openai", "ollama"}:
            base_url = model.base_url or (
                "http://localhost:11434/v1" if model.provider == "ollama"
                else "https://api.openai.com/v1"
            )
            return await self.client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": model.model,
                    "messages": [
                        {"role": "system", "content": self.config.system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": model.temperature,
                    "max_tokens": model.max_tokens,
                },
            )
        if model.provider == "anthropic":
            return await self.client.post(
                f"{model.base_url or 'https://api.anthropic.com'}/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": model.model,
                    "system": self.config.system_prompt,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": model.temperature,
                    "max_tokens": model.max_tokens,
                },
            )
        if model.provider == "gemini":
            base_url = model.base_url or "https://generativelanguage.googleapis.com/v1beta"
            endpoint = f"{base_url.rstrip('/')}/models/{quote(model.model, safe='')}:generateContent"
            return await self.client.post(
                endpoint,
                headers={"x-goog-api-key": api_key},
                json={
                    "systemInstruction": {"parts": [{"text": self.config.system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": model.temperature,
                        "maxOutputTokens": model.max_tokens,
                    },
                },
            )
        raise ValueError(f"Unsupported provider '{model.provider}'.")

    @staticmethod
    def _parse_response(model: ModelConfig, payload: dict[str, Any]) -> CachedGeneration:
        if model.provider in {"openai", "ollama"}:
            text = payload["choices"][0]["message"]["content"]
            usage = payload.get("usage", {})
            input_tokens, output_tokens = usage.get("prompt_tokens"), usage.get("completion_tokens")
        elif model.provider == "anthropic":
            text = "".join(
                block["text"] for block in payload["content"] if block.get("type") == "text"
            )
            usage = payload.get("usage", {})
            input_tokens, output_tokens = usage.get("input_tokens"), usage.get("output_tokens")
        else:
            text = "".join(
                part["text"]
                for part in payload["candidates"][0]["content"]["parts"]
                if "text" in part
            )
            usage = payload.get("usageMetadata", {})
            input_tokens = usage.get("promptTokenCount")
            output_tokens = usage.get("candidatesTokenCount")
        if not isinstance(text, str):
            raise ValueError(f"Provider returned a non-text response for model '{model.name}'.")
        return CachedGeneration(
            text,
            int(input_tokens) if input_tokens is not None else None,
            int(output_tokens) if output_tokens is not None else None,
        )
