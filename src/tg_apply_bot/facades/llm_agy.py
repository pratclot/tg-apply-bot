"""Antigravity CLI (`agy --print --output-format json`) adapter for TailoringProvider."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import shutil
from collections.abc import Awaitable, Callable

from tg_apply_bot.facades.llm_base import JsonLlmTailoringProvider, extract_json_object
from tg_apply_bot.usage import UsageCallback

logger = logging.getLogger(__name__)
MilestoneCallback = Callable[[str], Awaitable[None]]
AuthRequiredCallback = Callable[[str], Awaitable[str]]

_AUTH_URL_RE = re.compile(r"(https://accounts\.google\.com/o/oauth2/auth[^\s]+)\s")


def extract_agy_auth_url(text: str) -> str | None:
    """Extract a complete Google OAuth URL printed by `agy` when login is required."""
    match = _AUTH_URL_RE.search(text or "")
    return match.group(1) if match else None


def resolve_agy_cmd_prefix(agy_bin: str = "agy", use_rtk: bool = True) -> list[str]:
    """Return command prefix wrapping `agy` with `rtk` when enabled and available."""
    resolved_agy = shutil.which(agy_bin) or agy_bin
    if use_rtk:
        rtk_bin = shutil.which("rtk")
        if rtk_bin:
            return [rtk_bin, resolved_agy]
    return [resolved_agy]


def parse_agy_json_envelope(raw_stdout: str) -> tuple[str, dict]:
    """Extract the `response` text and metadata from `agy --output-format json` stdout."""
    envelope = json.loads(raw_stdout.strip())
    if envelope.get("status") != "SUCCESS":
        raise RuntimeError(f"agy returned non-SUCCESS status: {envelope}")
    return str(envelope.get("response") or "{}"), envelope


def parse_agy_usage_envelope(raw_stdout: str) -> dict:
    """Parse `agy -p /usage --output-format json` into normalized quota groups."""
    _, envelope = parse_agy_json_envelope(raw_stdout)
    raw_groups = ((envelope.get("command") or {}).get("data") or {}).get("groups") or []
    groups: list[dict] = []
    for grp in raw_groups:
        buckets: list[dict] = []
        for b in grp.get("buckets") or []:
            frac = max(0.0, min(1.0, float(b.get("remaining_fraction") or 0.0)))
            buckets.append(
                {
                    "id": str(b.get("id") or ""),
                    "window": str(b.get("window") or ""),
                    "remaining_fraction": frac,
                    "remaining_pct": round(frac * 100),
                    "reset_time": str(b.get("reset_time") or ""),
                }
            )
        groups.append({"name": str(grp.get("name") or ""), "buckets": buckets})
    return {"ok": True, "groups": groups}


async def fetch_agy_usage(agy_bin: str = "agy", timeout_seconds: int = 15) -> dict:
    """Query `agy -p /usage --output-format json` without blocking on interactive login."""
    cmd = [
        *resolve_agy_cmd_prefix(agy_bin, use_rtk=False),
        "-p",
        "/usage",
        "--output-format",
        "json",
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return {"ok": False, "error": f"timed out after {timeout_seconds}s"}

    out_text = stdout.decode("utf-8", "replace")
    err_text = stderr.decode("utf-8", "replace")
    if extract_agy_auth_url(out_text) or extract_agy_auth_url(err_text):
        return {"ok": False, "error": "auth required"}
    if proc.returncode != 0:
        msg = err_text.strip() or out_text.strip() or f"exit {proc.returncode}"
        return {"ok": False, "error": msg[:180]}
    try:
        return parse_agy_usage_envelope(out_text)
    except Exception as exc:  # noqa: BLE001 - surfaced in quota summary
        return {"ok": False, "error": str(exc)[:180]}


def parse_agy_models_output(raw: str) -> list[dict[str, str]]:
    """Parse `agy models` tab-separated lines into [{"id": ..., "name": ...}]."""
    models: list[dict[str, str]] = []
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.lower().startswith("fetching "):
            continue
        if "\t" in s:
            mid, name = s.split("\t", 1)
        else:
            parts = s.split(None, 1)
            mid = parts[0]
            name = parts[1] if len(parts) > 1 else parts[0]
        mid = mid.strip()
        if mid:
            models.append({"id": mid, "name": name.strip() or mid})
    return models


async def fetch_agy_models(
    agy_bin: str = "agy",
    *,
    use_rtk: bool = False,
    timeout_seconds: int = 15,
) -> list[dict[str, str]]:
    """Query `agy models` for the list of selectable model IDs and display names."""
    cmd = [*resolve_agy_cmd_prefix(agy_bin, use_rtk=use_rtk), "models"]
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return []
    if proc.returncode != 0:
        return []
    return parse_agy_models_output(stdout.decode("utf-8", "replace"))


class AgyTailoringProvider(JsonLlmTailoringProvider):
    """Delegates job parsing, tailoring, and form-planning to local `agy` CLI."""

    def __init__(
        self,
        agy_bin: str = "agy",
        model: str = "",
        effort: str = "medium",
        timeout_seconds: int = 180,
        on_milestone: MilestoneCallback | None = None,
        use_rtk: bool = True,
        on_usage: UsageCallback | None = None,
        on_auth_required: AuthRequiredCallback | None = None,
    ) -> None:
        self._cmd_prefix = resolve_agy_cmd_prefix(agy_bin, use_rtk=use_rtk)
        self._model = model
        self._effort = effort
        self._timeout = timeout_seconds
        self.on_milestone = on_milestone
        self.on_usage = on_usage
        self.on_auth_required = on_auth_required

    async def _emit(self, message: str) -> None:
        logger.info(message)
        if self.on_milestone is not None:
            await self.on_milestone(message)

    async def _complete_json(self, prompt: str) -> dict:
        cmd = [
            *self._cmd_prefix,
            "--print",
            prompt,
            "--output-format",
            "json",
            "--disable-slash-commands",
            "--print-timeout",
            f"{self._timeout}s",
        ]
        if self._model:
            cmd.extend(["--model", self._model])
        if self._effort:
            cmd.extend(["--effort", self._effort])

        await self._emit("Calling agy CLI...")
        if self.on_auth_required is None:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await proc.communicate()
        else:
            stdout, stderr, proc = await self._run_with_interactive_auth(cmd)
        if proc.returncode != 0:
            err = stderr.decode("utf-8", "replace").strip() or stdout.decode("utf-8", "replace").strip()
            raise RuntimeError(f"agy exited with {proc.returncode}: {err[:400]}")

        response_text, envelope = parse_agy_json_envelope(stdout.decode("utf-8"))
        dur = envelope.get("duration_seconds")
        conv = str(envelope.get("conversation_id") or "")[:8]
        usage = envelope.get("usage") or {}
        self._emit_usage(
            provider="agy",
            model=self._model or "default",
            input_tokens=int(usage.get("input_tokens") or 0),
            output_tokens=int(usage.get("output_tokens") or 0),
            thinking_tokens=int(usage.get("thinking_tokens") or 0),
            cache_read_tokens=int(usage.get("cache_read_tokens") or 0),
            total_tokens=int(usage.get("total_tokens") or 0),
            duration_seconds=float(dur or 0.0),
            num_turns=int(envelope.get("num_turns") or 1),
        )
        if dur is not None:
            await self._emit(f"agy responded in {dur:.1f}s (conv={conv})")
        return extract_json_object(response_text)

    async def _run_with_interactive_auth(
        self, cmd: list[str]
    ) -> tuple[bytes, bytes, asyncio.subprocess.Process]:
        """Run `agy` with `stdin=PIPE` and feed an OAuth code if `Authentication required` appears."""
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_buf = bytearray()
        stderr_buf = bytearray()
        auth_task: asyncio.Task[None] | None = None

        async def _deliver_auth(auth_url: str) -> None:
            if self.on_auth_required is None:
                return
            code = (await self.on_auth_required(auth_url)).strip()
            if not code or proc.returncode is not None or proc.stdin is None:
                return
            try:
                proc.stdin.write((code + "\n").encode("utf-8"))
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError):
                pass

        async def _pump(stream: asyncio.StreamReader | None, buf: bytearray) -> None:
            nonlocal auth_task
            if stream is None:
                return
            while True:
                chunk = await stream.read(2048)
                if not chunk:
                    break
                buf.extend(chunk)
                if auth_task is None:
                    auth_url = extract_agy_auth_url(buf.decode("utf-8", "replace"))
                    if auth_url:
                        auth_task = asyncio.create_task(_deliver_auth(auth_url))

        try:
            await asyncio.gather(_pump(proc.stdout, stdout_buf), _pump(proc.stderr, stderr_buf))
            await proc.wait()
        finally:
            if auth_task is not None and not auth_task.done():
                auth_task.cancel()
                await asyncio.gather(auth_task, return_exceptions=True)

        return bytes(stdout_buf), bytes(stderr_buf), proc
