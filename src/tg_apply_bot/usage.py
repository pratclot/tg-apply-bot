"""Concurrency-safe token usage context and event models."""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar, Token
from dataclasses import dataclass


@dataclass(frozen=True)
class UsageContext:
    """Identifies the logical operation context for token attribution."""

    run_id: str = ""
    source_type: str = "other"
    label: str = ""


@dataclass(frozen=True)
class TokenUsageEvent:
    """Single LLM or agent invocation token usage record."""

    operation: str
    provider: str
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cache_read_tokens: int = 0
    total_tokens: int = 0
    duration_seconds: float = 0.0
    num_turns: int = 1
    run_id: str = ""
    source_type: str = "other"
    label: str = ""


UsageCallback = Callable[[TokenUsageEvent], None]

_usage_ctx: ContextVar[UsageContext] = ContextVar(
    "tg_apply_bot_usage_ctx", default=UsageContext()
)


def set_usage_context(
    run_id: str = "", source_type: str = "other", label: str = ""
) -> Token[UsageContext]:
    """Bind token attribution context to the current async task."""
    return _usage_ctx.set(
        UsageContext(run_id=run_id, source_type=source_type, label=label)
    )


def get_usage_context() -> UsageContext:
    """Return the active token attribution context."""
    return _usage_ctx.get()


def update_usage_label(label: str) -> None:
    """Update the human-readable label on the active context (e.g. after parsing job)."""
    cur = _usage_ctx.get()
    _usage_ctx.set(
        UsageContext(run_id=cur.run_id, source_type=cur.source_type, label=label)
    )


def reset_usage_context(token: Token[UsageContext]) -> None:
    """Restore the previous token attribution context."""
    _usage_ctx.reset(token)
