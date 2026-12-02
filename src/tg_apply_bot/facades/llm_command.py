"""External CLI/agent command adapter for TailoringProvider."""

from __future__ import annotations

import asyncio
import json

from tg_apply_bot.facades.llm_base import JsonLlmTailoringProvider, extract_json_object


class CommandTailoringProvider(JsonLlmTailoringProvider):
    """Delegates JSON prompts to an external command (stdin prompt -> stdout JSON)."""

    def __init__(self, command: str) -> None:
        if not command.strip():
            raise ValueError("facades.llm_command is required when llm_provider is 'command'.")
        self._command = command

    async def _complete_json(self, prompt: str) -> dict:
        proc = await asyncio.create_subprocess_shell(
            self._command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate(input=json.dumps({"prompt": prompt}).encode("utf-8"))
        if proc.returncode != 0:
            raise RuntimeError(
                f"llm_command exited with {proc.returncode}: {stderr.decode('utf-8', 'replace')}"
            )
        return extract_json_object(stdout.decode("utf-8"))
