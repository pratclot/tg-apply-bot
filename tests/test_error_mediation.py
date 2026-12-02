"""Tests for application error classification and mediation actions."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from tg_apply_bot.bot import (
    _build_error_mediation_keyboard,
    _classify_apply_error,
    _format_error_mediation_text,
)
from tg_apply_bot.config import (
    AppConfig,
    CandidateConfig,
    DiscoveryConfig,
    FacadesConfig,
    RunnerConfig,
    TelegramConfig,
)
from tg_apply_bot.models import ApplicationStatus
from tg_apply_bot.runner_service import RunnerService
from tg_apply_bot.store import JobStore


def _make_cfg(tmp_path: Path) -> AppConfig:
    ach = tmp_path / "achievements.md"
    ach.write_text("# Achievements\n", encoding="utf-8")
    cv = tmp_path / "base_cv.md"
    cv.write_text("# Candidate\n", encoding="utf-8")
    tracker = tmp_path / "tracker.md"
    tracker.write_text("# Tracker\n", encoding="utf-8")
    return AppConfig(
        telegram=TelegramConfig(bot_token="123:abc", owner_user_id=999),
        candidate=CandidateConfig(
            name="Test User",
            email="test@example.com",
            achievements_path=ach,
            tracker_path=tracker,
            output_dir=tmp_path / "out",
            base_cvs={"android": cv, "backend": cv, "platform": cv},
        ),
        facades=FacadesConfig(llm_provider="command", browser_driver="playwright"),
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
        discovery=DiscoveryConfig(enabled=False),
    )


def test_classify_apply_error_categories():
    kind, title, _ = _classify_apply_error("HTTP 404: Job posting not found")
    assert kind == "job_gone"
    assert "unavailable" in title.lower()

    # "browser closed" must not be misclassified as job_gone
    kind_browser, _, _ = _classify_apply_error("Failed because browser closed unexpectedly")
    assert kind_browser == "generic"

    kind_closed, _, _ = _classify_apply_error("This position is closed and no longer accepting applications.")
    assert kind_closed == "job_gone"

    kind_blocked, _, _ = _classify_apply_error("Blocked by Cloudflare captcha")
    assert kind_blocked == "blocked"

    kind_transient, _, _ = _classify_apply_error("Request timed out after 30s (503)")
    assert kind_transient == "transient"


def test_format_error_mediation_text_sanitizes_backticks():
    kind, msg = _format_error_mediation_text("`404` job not found", label="SumUp — Android")
    assert kind == "job_gone"
    assert "SumUp — Android" in msg
    assert "'404' job not found" in msg


def test_build_error_mediation_keyboard_variants():
    kb_gone = _build_error_mediation_keyboard(
        "run1",
        "pros1",
        "android",
        kind="job_gone",
        url="https://sumup.com/jobs/123",
        discovered_job_key="disc1",
    )
    callbacks_gone = [
        btn.callback_data
        for row in kb_gone.inline_keyboard
        for btn in row
        if btn.callback_data
    ]
    urls_gone = [btn.url for row in kb_gone.inline_keyboard for btn in row if btn.url]
    assert callbacks_gone[0] == "rscrap:run1"
    assert "rkit:run1" in callbacks_gone
    assert "rkeep:run1" in callbacks_gone
    assert "applied:run1" in callbacks_gone
    assert urls_gone == ["https://sumup.com/jobs/123"]

    kb_generic = _build_error_mediation_keyboard(
        "run2",
        "pros2",
        "backend",
        kind="transient",
        url="",
        discovered_job_key="",
    )
    callbacks_generic = [
        btn.callback_data
        for row in kb_generic.inline_keyboard
        for btn in row
        if btn.callback_data
    ]
    assert callbacks_generic[0] == "resume:run2"
    assert "rscrap:run2" in callbacks_generic
    assert "rkeep:run2" not in callbacks_generic


def test_store_and_runner_scrap_and_keep_in_bank(tmp_path: Path):
    cfg = _make_cfg(tmp_path)
    svc = RunnerService(cfg)
    svc.store.upsert_discovered_job(
        {
            "job_key": "sumup-1",
            "source": "greenhouse:sumup",
            "external_id": "123",
            "url": "https://sumup.com/careers/positions/123",
            "company": "SumUp",
            "title": "Senior Android Engineer",
            "location": "Berlin",
            "description": "Kotlin role",
            "track": "android",
            "match_score": 88,
            "match_reason": "Strong match",
        }
    )
    svc.store.save_prospect("p1", 1, 2, "SumUp Android", "https://sumup.com/careers/positions/123")
    svc.store.mark_discovered_status("sumup-1", "applied", prospect_id="p1")
    svc.store.create_run("r1", "p1", "android", ApplicationStatus.FAILED.value)

    async def _run():
        code, state = await svc.handle_request("GET", "/runs/r1", b"")
        assert code == 200
        assert state["url"] == "https://sumup.com/careers/positions/123"
        assert state["discovered_job_key"] == "sumup-1"

        code_keep, keep_res = await svc.handle_request("POST", "/runs/r1/keep_in_bank", b"")
        assert code_keep == 200
        assert keep_res["restored"] is True
        assert svc.store.get_discovered_job("sumup-1")["status"] == "alerted"
        assert svc.store.get_run("r1")["status"] == ApplicationStatus.CANCELLED.value

        # Now test scrap
        svc.store.create_run("r2", "p1", "android", ApplicationStatus.FAILED.value)
        code_scrap, scrap_res = await svc.handle_request("POST", "/runs/r2/scrap", b"")
        assert code_scrap == 200
        assert scrap_res["discovered_job_key"] == "sumup-1"
        assert svc.store.get_discovered_job("sumup-1")["status"] == "dismissed"
        assert svc.store.get_run("r2")["status"] == ApplicationStatus.CANCELLED.value

    asyncio.run(_run())
