"""Per-user Telegram job application service."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

__all__ = ["__version__", "get_commit_id", "get_commit_message", "get_version_banner"]
__version__ = "0.1.0"


def _read_build_git_info(marker_name: str, git_args: list[str]) -> str:
    pkg_dir = Path(__file__).resolve().parent
    marker = pkg_dir / marker_name
    if marker.exists():
        val = marker.read_text(encoding="utf-8").strip()
        if val:
            return val
    for parent in (pkg_dir, *pkg_dir.parents[:5]):
        if (parent / ".git").exists():
            try:
                out = subprocess.check_output(
                    git_args,
                    cwd=str(parent),
                    stderr=subprocess.DEVNULL,
                    timeout=2.0,
                )
                val = out.decode("utf-8", "replace").strip()
                if val:
                    return val
            except Exception:
                break
    return ""


@lru_cache(maxsize=1)
def get_commit_id() -> str:
    """Return short git commit ID from repo root or _build_commit marker, if available."""
    return _read_build_git_info("_build_commit", ["git", "rev-parse", "--short", "HEAD"])


@lru_cache(maxsize=1)
def _raw_commit_message() -> str:
    raw = _read_build_git_info("_build_commit_msg", ["git", "log", "-1", "--format=%s", "HEAD"])
    return " ".join(raw.split())


def get_commit_message(max_len: int = 72) -> str:
    """Return commit subject line, truncated cleanly if longer than max_len."""
    msg = _raw_commit_message()
    if not msg or max_len <= 0 or len(msg) <= max_len:
        return msg
    if max_len <= 1:
        return "…"
    return msg[: max_len - 1].rstrip() + "…"


def get_version_banner() -> str:
    """Return human-readable version + commit banner (e.g. 'v0.1.0 (abc1234)')."""
    commit = get_commit_id()
    return f"v{__version__} ({commit})" if commit else f"v{__version__}"
