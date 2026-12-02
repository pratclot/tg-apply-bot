"""Hermes Agent CLI (`hermes chat --query-file - --oneshot`) adapter for TailoringProvider."""

from __future__ import annotations

import asyncio
import logging
import shlex
import shutil
from collections.abc import Awaitable, Callable

from tg_apply_bot.facades.llm_base import JsonLlmTailoringProvider, extract_json_object

try:  # `usage` only exists in trees that track token accounting
    from tg_apply_bot.usage import UsageCallback
except ImportError:  # pragma: no cover - older trees
    from typing import Any

    UsageCallback = Any

logger = logging.getLogger(__name__)
MilestoneCallback = Callable[[str], Awaitable[None]]

# Toolset names Hermes registers with zero tools. `bot_room` is the stable one we rely on:
# passing an empty `--toolsets` value is falsy and silently falls back to the profile
# default (41 tools), which makes the model try a tool call and die on `--max-turns 1`.
ZERO_TOOL_TOOLSET = "bot_room"
HERMES_PRESET_MODELS: list[dict[str, str]] = [
    {"id": "claude-haiku-5-5", "name": "Claude Haiku 5.5"},
    {"id": "claude-sonnet-5-5", "name": "Claude Sonnet 5.5"},
    {"id": "claude-opus-5-5", "name": "Claude Opus 5.5"},
]


def extract_hermes_session_id(raw: str) -> tuple[str, str]:
    """Strip trailing `session_id: ...` line from Hermes stdout and return (clean_text, session_id)."""
    session_id = ""
    kept: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if stripped.startswith("session_id:"):
            session_id = stripped.split(":", 1)[1].strip()
        else:
            kept.append(line)
    return "\n".join(kept).strip(), session_id


def clean_hermes_stdout(raw: str) -> str:
    """Drop the trailing `session_id: ...` status line Hermes prints in quiet mode."""
    cleaned, _ = extract_hermes_session_id(raw)
    return cleaned


def wrap_hermes_ssh_cmd(
    cmd: list[str],
    ssh_host: str,
    ssh_user: str = "",
    env_vars: dict[str, str] | None = None,
) -> list[str]:
    """Wrap a Hermes CLI command in SSH (and optional `sudo -iu`) when targeting a remote host."""
    env_prefix = (
        ["env", *(f"{k}={v}" for k, v in env_vars.items() if v)]
        if env_vars and any(env_vars.values())
        else []
    )
    host = ssh_host.strip()
    user = ssh_user.strip()
    inner = [*env_prefix, *cmd]
    wrapped = ["sudo", "-iu", user, *inner] if user else inner
    if not host:
        return wrapped
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        host,
        shlex.join(wrapped),
    ]


class HermesTailoringProvider(JsonLlmTailoringProvider):
    """Delegates job parsing, tailoring, scoring, and form-planning to local `hermes` CLI."""

    def __init__(
        self,
        hermes_bin: str = "hermes",
        ssh_host: str = "",
        ssh_user: str = "",
        model: str = "",
        provider: str = "",
        base_url: str = "",
        reasoning: str = "",
        toolsets: str = ZERO_TOOL_TOOLSET,
        timeout_seconds: int = 300,
        max_attempts: int = 2,
        on_milestone: MilestoneCallback | None = None,
        on_usage: UsageCallback | None = None,
    ) -> None:
        self._ssh_host = ssh_host.strip()
        self._ssh_user = ssh_user.strip()
        self._hermes_bin = hermes_bin if self._ssh_host else (shutil.which(hermes_bin) or hermes_bin)
        self._model = model
        self._provider = provider
        self._base_url = base_url.strip()
        self._reasoning = reasoning
        self._toolsets = toolsets
        self._timeout = timeout_seconds
        self._max_attempts = max(1, max_attempts)
        self.on_milestone = on_milestone
        self.on_usage = on_usage

    async def _emit(self, message: str) -> None:
        logger.info(message)
        if self.on_milestone is not None:
            await self.on_milestone(message)

    def _build_cmd(self, toolsets: str) -> list[str]:
        cmd = [
            self._hermes_bin,
            "chat",
            "--query-file",
            "-",
            "--oneshot",
            "-Q",
            "--max-turns",
            "1",
            "--no-restore-cwd",
            "--ignore-rules",
        ]
        if toolsets:
            cmd.extend(["--toolsets", toolsets])
        if self._model:
            cmd.extend(["--model", self._model])
        if self._provider:
            cmd.extend(["--provider", self._provider])
        if self._base_url:
            cmd.extend(["--base-url", self._base_url])
        if self._reasoning:
            cmd.extend(["--reasoning", self._reasoning])
        return wrap_hermes_ssh_cmd(cmd, self._ssh_host, self._ssh_user)

    async def _run_once(self, prompt: str, toolsets: str) -> str:
        proc = await asyncio.create_subprocess_exec(
            *self._build_cmd(toolsets),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(prompt.encode("utf-8")), timeout=self._timeout
            )
        except TimeoutError as exc:
            proc.kill()
            await proc.communicate()
            raise RuntimeError(f"hermes CLI timed out after {self._timeout}s") from exc

        if proc.returncode != 0:
            err = (
                stderr.decode("utf-8", "replace").strip()
                or stdout.decode("utf-8", "replace").strip()
            )
            raise RuntimeError(f"hermes exited with {proc.returncode}: {err[:400]}")
        return clean_hermes_stdout(stdout.decode("utf-8", "replace"))

    async def _complete_json(self, prompt: str) -> dict:
        target = f" on {self._ssh_host}" if self._ssh_host else ""
        await self._emit(f"Calling hermes CLI{target}...")
        toolsets = self._toolsets
        last_error: Exception | None = None
        for attempt in range(1, self._max_attempts + 1):
            try:
                text = await self._run_once(prompt, toolsets)
                return extract_json_object(text)
            except Exception as exc:  # noqa: BLE001 - retried below, re-raised last
                last_error = exc
                message = str(exc)
                if toolsets and "unknown or invalid toolset" in message:
                    logger.warning("hermes rejected toolset %r; retrying with defaults", toolsets)
                    toolsets = ""
                    continue
                if attempt < self._max_attempts:
                    logger.warning("hermes attempt %d failed (%s); retrying", attempt, message[:200])
                    await asyncio.sleep(2.0)
        assert last_error is not None
        raise last_error
