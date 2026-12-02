"""OpenAI-compatible HTTP API adapter for TailoringProvider."""

from __future__ import annotations

import time

import httpx

from tg_apply_bot.facades.llm_base import JsonLlmTailoringProvider, extract_json_object
from tg_apply_bot.usage import UsageCallback


class OpenAICompatibleTailoringProvider(JsonLlmTailoringProvider):
    """Works with OpenAI, OpenRouter, Ollama, vLLM, or any /chat/completions endpoint."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        on_usage: UsageCallback | None = None,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._model = model
        self.on_usage = on_usage

    async def _complete_json(self, prompt: str) -> dict:
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload = {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "temperature": 0.2,
        }
        t0 = time.monotonic()
        async with httpx.AsyncClient(timeout=90.0) as client:
            resp = await client.post(
                f"{self._base_url}/chat/completions", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()
            content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        if usage:
            self._emit_usage(
                provider="openai_compatible",
                model=self._model,
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                total_tokens=int(usage.get("total_tokens") or 0),
                duration_seconds=time.monotonic() - t0,
            )
        return extract_json_object(content)
