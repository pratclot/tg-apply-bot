"""Tests for token usage tracking, aggregation, runner endpoints, and Telegram button."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, patch

from tg_apply_bot.bot import _BTN_TOKENS, main_menu_keyboard
from tg_apply_bot.config import AppConfig, CandidateConfig, FacadesConfig, RunnerConfig
from tg_apply_bot.facades.browser_agy import AgyBrowserApplicant
from tg_apply_bot.facades.llm_agy import AgyTailoringProvider
from tg_apply_bot.runner_service import RunnerService
from tg_apply_bot.store import JobStore
from tg_apply_bot.usage import TokenUsageEvent, reset_usage_context, set_usage_context


def test_store_token_summary_and_history(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    store.save_prospect("p1", 1, 1, "Job text", "https://example.com/1")
    store.create_run("r1", "p1", "android", "Submitted")

    now = time.time()
    old = now - 10 * 86400  # 10 days ago (outside 7d and today)

    store.record_token_usage(
        TokenUsageEvent(
            operation="score_job",
            provider="agy",
            model="default",
            input_tokens=1000,
            output_tokens=100,
            thinking_tokens=20,
            cache_read_tokens=50,
            total_tokens=1120,
            duration_seconds=1.5,
            source_type="discovery",
            label="Acme — Android",
        ),
        created_at=old,
    )
    store.record_token_usage(
        TokenUsageEvent(
            operation="parse_job",
            provider="agy",
            model="default",
            input_tokens=2000,
            output_tokens=200,
            total_tokens=2200,
            duration_seconds=2.0,
            run_id="r1",
            source_type="apply",
            label="Acme — Android",
        ),
        created_at=now - 60,
    )
    store.record_token_usage(
        TokenUsageEvent(
            operation="browser_apply",
            provider="agy_browser",
            model="default",
            input_tokens=5000,
            output_tokens=500,
            thinking_tokens=100,
            total_tokens=5600,
            duration_seconds=12.0,
            run_id="r1",
            source_type="apply",
            label="Acme — Android",
        ),
        created_at=now,
    )

    summary = store.get_token_usage_summary()
    assert summary["all_time"]["calls"] == 3
    assert summary["all_time"]["total_tokens"] == 8920
    assert summary["last_7d"]["calls"] == 2
    assert summary["last_7d"]["total_tokens"] == 7800
    assert summary["today"]["calls"] == 2
    assert summary["today"]["total_tokens"] == 7800

    ops = {row["operation"]: row["total_tokens"] for row in summary["by_operation"]}
    assert ops == {"browser_apply": 5600, "parse_job": 2200, "score_job": 1120}

    hist_p1 = store.list_token_usage_history(limit=2, offset=0)
    assert hist_p1["total"] == 3
    assert [it["operation"] for it in hist_p1["items"]] == ["browser_apply", "parse_job"]

    hist_p2 = store.list_token_usage_history(limit=2, offset=2)
    assert [it["operation"] for it in hist_p2["items"]] == ["score_job"]

    by_run = store.list_token_usage_by_run(limit=5, offset=0)
    assert by_run["total"] == 1
    run_row = by_run["items"][0]
    assert run_row["run_id"] == "r1"
    assert run_row["calls"] == 2
    assert run_row["total_tokens"] == 7800
    assert run_row["track"] == "android"
    assert run_row["status"] == "Submitted"


def test_agy_providers_emit_usage(tmp_path: Path) -> None:
    events: list[TokenUsageEvent] = []
    llm = AgyTailoringProvider(agy_bin="agy", model="gemini-4-hydrogen", on_usage=events.append)
    browser = AgyBrowserApplicant(FacadesConfig(llm_model="gemini-4-hydrogen"), on_usage=events.append)

    envelope_llm = json.dumps(
        {
            "conversation_id": "conv1234",
            "status": "SUCCESS",
            "response": json.dumps(
                {
                    "company": "Acme",
                    "role": "Android Engineer",
                    "location": "Berlin",
                    "track": "android",
                    "salary_band": "",
                    "description": "Build apps",
                }
            ),
            "duration_seconds": 1.25,
            "num_turns": 1,
            "usage": {
                "input_tokens": 1500,
                "output_tokens": 120,
                "thinking_tokens": 30,
                "cache_read_tokens": 200,
                "total_tokens": 1650,
            },
        }
    ).encode("utf-8")

    envelope_browser = json.dumps(
        {
            "conversation_id": "conv5678",
            "status": "SUCCESS",
            "response": json.dumps({"page_text": "Job description text"}),
            "duration_seconds": 3.4,
            "num_turns": 2,
            "usage": {
                "input_tokens": 4000,
                "output_tokens": 300,
                "thinking_tokens": 50,
                "cache_read_tokens": 0,
                "total_tokens": 4350,
            },
        }
    ).encode("utf-8")

    async def _run() -> None:
        mock_proc_llm = AsyncMock()
        mock_proc_llm.returncode = 0
        mock_proc_llm.communicate = AsyncMock(return_value=(envelope_llm, b""))

        mock_proc_br = AsyncMock()
        mock_proc_br.returncode = 0
        mock_proc_br.communicate = AsyncMock(return_value=(envelope_browser, b""))

        tok = set_usage_context(run_id="run42", source_type="apply", label="Acme")
        try:
            with patch("asyncio.create_subprocess_exec", side_effect=[mock_proc_br, mock_proc_llm]):
                page = await browser.fetch_page_text("https://example.com/job")
                assert page == "Job description text"
                prospect = await llm.parse_job("raw", page, "https://example.com/job")
                assert prospect.company == "Acme"
        finally:
            reset_usage_context(tok)

    asyncio.run(_run())
    assert len(events) == 2
    assert events[0].operation == "browser_fetch"
    assert events[0].provider == "agy_browser"
    assert events[0].total_tokens == 4350
    assert events[0].run_id == "run42"

    assert events[1].operation == "parse_job"
    assert events[1].provider == "agy"
    assert events[1].total_tokens == 1650
    assert events[1].cache_read_tokens == 200
    assert events[1].run_id == "run42"


def test_runner_tokens_endpoints_and_menu_button(tmp_path: Path) -> None:
    cfg = AppConfig(
        candidate=CandidateConfig(
            achievements_path=tmp_path / "ach.md",
            tracker_path=tmp_path / "tracker.md",
            output_dir=tmp_path / "out",
        ),
        facades=FacadesConfig(llm_provider="command", llm_command="echo '{}'"),
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
    )
    svc = RunnerService(cfg)
    svc.store.record_token_usage(
        TokenUsageEvent(
            operation="tailor_documents",
            provider="agy",
            model="default",
            input_tokens=3000,
            output_tokens=600,
            total_tokens=3600,
            run_id="r99",
            source_type="apply",
            label="TestCo — Backend",
        )
    )

    async def _check() -> None:
        code, summary = await svc.handle_request("GET", "/tokens/summary", b"")
        assert code == 200
        assert summary["all_time"]["total_tokens"] == 3600

        code, calls = await svc.handle_request("GET", "/tokens/history?mode=calls&limit=5&offset=0", b"")
        assert code == 200
        assert calls["total"] == 1
        assert calls["items"][0]["operation"] == "tailor_documents"

        code, runs = await svc.handle_request("GET", "/tokens/history?mode=runs&limit=5&offset=0", b"")
        assert code == 200
        assert runs["total"] == 1
        assert runs["items"][0]["run_id"] == "r99"

    asyncio.run(_check())

    kb = main_menu_keyboard()
    assert len(kb.keyboard) == 2
    assert [len(row) for row in kb.keyboard] == [4, 4]
    labels = [btn.text for row in kb.keyboard for btn in row]
    assert _BTN_TOKENS in labels
