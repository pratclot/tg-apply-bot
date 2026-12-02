"""Gemini API adapter with self-healing model selection, cooldowns, and milestone events."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable

from google import genai
from google.genai import types

from tg_apply_bot.facades.llm_base import JsonLlmTailoringProvider, extract_json_object
from tg_apply_bot.usage import UsageCallback

logger = logging.getLogger(__name__)
_TRANSIENT_MARKERS = ("503", "500", "504", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "404")

MilestoneCallback = Callable[[str], Awaitable[None]]


def _is_retryable_or_fallback(exc: Exception) -> bool:
    msg = str(exc)
    return any(marker in msg for marker in _TRANSIENT_MARKERS)


class GeminiTailoringProvider(JsonLlmTailoringProvider):
    """Uses Google Gemini API with automatic healthy-model promotion and cooldowns."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.8-flash",
        fallback_models: list[str] | None = None,
        retries_per_model: int = 2,
        cooldown_seconds: float = 300.0,
        on_milestone: MilestoneCallback | None = None,
        on_usage: UsageCallback | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required when llm_provider is 'gemini'.")
        self._client = genai.Client(api_key=api_key)
        self._models = [model, *(m for m in (fallback_models or []) if m != model)]
        self._active_model = model
        self._retries_per_model = retries_per_model
        self._cooldown_seconds = cooldown_seconds
        self._cooldowns: dict[str, float] = {}
        self.on_milestone = on_milestone
        self.on_usage = on_usage

    def _ordered_candidates(self) -> list[str]:
        now = time.monotonic()
        healthy = [m for m in self._models if self._cooldowns.get(m, 0.0) <= now]
        if self._active_model in healthy:
            healthy.remove(self._active_model)
            healthy.insert(0, self._active_model)
        # If every model is in cooldown, try all starting with active_model
        return healthy or list(self._models)

    async def _emit(self, message: str) -> None:
        logger.info(message)
        if self.on_milestone is not None:
            await self.on_milestone(message)

    async def _complete_json(self, prompt: str) -> dict:
        last_exc: Exception | None = None
        candidates = self._ordered_candidates()

        for model_name in candidates:
            if model_name != self._active_model:
                await self._emit(f"Switching Gemini model -> {model_name}")
            for attempt in range(self._retries_per_model):
                t0 = time.monotonic()
                try:
                    res = await asyncio.to_thread(self._generate_sync, model_name, prompt)
                    raw, um = res if isinstance(res, tuple) else (res, None)
                    elapsed = time.monotonic() - t0
                    if um is not None:
                        self._emit_usage(
                            provider="gemini",
                            model=model_name,
                            input_tokens=int(getattr(um, "prompt_token_count", 0) or 0),
                            output_tokens=int(getattr(um, "candidates_token_count", 0) or 0),
                            thinking_tokens=int(getattr(um, "thoughts_token_count", 0) or 0),
                            cache_read_tokens=int(getattr(um, "cached_content_token_count", 0) or 0),
                            total_tokens=int(getattr(um, "total_token_count", 0) or 0),
                            duration_seconds=elapsed,
                        )
                    if model_name != self._active_model:
                        self._active_model = model_name
                        await self._emit(
                            f"Promoted {model_name} as active healthy model ({elapsed:.1f}s)"
                        )
                    else:
                        await self._emit(f"Gemini {model_name} responded in {elapsed:.1f}s")
                    return extract_json_object(raw)
                except Exception as exc:
                    last_exc = exc
                    if not _is_retryable_or_fallback(exc):
                        raise
                    if "404" in str(exc):
                        self._cooldowns[model_name] = time.monotonic() + 3600.0
                        await self._emit(f"Model {model_name} returned 404; skipping.")
                        break
                    if attempt + 1 < self._retries_per_model:
                        delay = 2
                        await self._emit(
                            f"{model_name} busy ({str(exc)[:80]}). Fast retry in {delay}s..."
                        )
                        await asyncio.sleep(delay)
                    else:
                        self._cooldowns[model_name] = time.monotonic() + self._cooldown_seconds
                        await self._emit(
                            f"{model_name} unavailable; cooling down {int(self._cooldown_seconds)}s."
                        )
        assert last_exc is not None
        raise last_exc

    def _generate_sync(self, model_name: str, prompt: str) -> tuple[str, object | None]:
        resp = self._client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.2,
            ),
        )
        return resp.text or "{}", getattr(resp, "usage_metadata", None)
