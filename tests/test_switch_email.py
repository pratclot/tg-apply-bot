"""Tests for switching email mid-application and updating prepared kit files."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

from tg_apply_bot.bot import _build_error_mediation_keyboard
from tg_apply_bot.config import (
    AppConfig,
    CandidateConfig,
    DiscoveryConfig,
    FacadesConfig,
    RunnerConfig,
    TelegramConfig,
)
from tg_apply_bot.facades.base import (
    ApplicationTracker,
    BrowserApplicant,
    PdfRenderer,
    TailoringProvider,
)
from tg_apply_bot.models import (
    ApplicationResult,
    ApplicationStatus,
    JobProspect,
    TailoredMaterials,
)
from tg_apply_bot.pipeline import ApplicationPipeline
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
            email_template="candidate+{slug}{rand}@example.com",
            email_aliases=["alias1@example.com", "alias2@example.net"],
            phone="+49123456789",
            achievements_path=ach,
            tracker_path=tracker,
            output_dir=tmp_path / "out",
            base_cvs={"android": cv, "backend": cv, "platform": cv},
        ),
        facades=FacadesConfig(llm_provider="command", browser_driver="playwright"),
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
        discovery=DiscoveryConfig(enabled=False),
    )


class _StubPdfRenderer(PdfRenderer):
    async def render_pdf(self, markdown_text, output_path, doc_type, forbidden_strings=None):
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(f"PDF:{markdown_text}", encoding="utf-8")
        return output_path


class _StubLlm(TailoringProvider):
    def __init__(self) -> None:
        self.tailor_calls = 0

    async def parse_job(self, raw_text, page_text, url, default_track="android"):
        return JobProspect(
            job_id="job1",
            url=url or "https://example.com/job",
            raw_text=raw_text,
            company="ElevenLabs",
            role="Android Engineer",
            track=default_track,
        )

    async def tailor_documents(
        self, job, candidate, achievements, base_cv, target_email=None, questions=None
    ):
        self.tailor_calls += 1
        email = target_email or "candidate+elevenlabs11@example.com"
        return TailoredMaterials(
            target_email=email,
            cv_markdown=f"# Test User\nEmail: {email}\nPhone: +49123456789\n",
            cover_letter_markdown=f"Dear ElevenLabs,\nReply to {email}.\n",
        )


class _StubBrowser(BrowserApplicant):
    def __init__(self) -> None:
        self.applied_emails: list[str] = []

    async def fetch_page_text(self, url: str) -> str:
        return "Job description"

    async def apply_to_job(
        self,
        job,
        materials,
        candidate,
        tailoring_provider,
        achievements,
        work_dir,
        on_progress=None,
        ask_user=None,
        confirm_submit=None,
    ):
        self.applied_emails.append(materials.target_email)
        return ApplicationResult(
            job=job,
            status=ApplicationStatus.SUBMITTED,
            target_email=materials.target_email,
            cv_pdf_path=materials.cv_pdf_path,
            cover_letter_pdf_path=materials.cover_letter_pdf_path,
            message="Submitted",
        )


class _StubTracker(ApplicationTracker):
    def record_application(self, job, materials, status):
        pass


def test_error_mediation_keyboard_has_switch_email_for_generic_only():
    kb_generic = _build_error_mediation_keyboard("run1", "pros1", "android", kind="generic")
    cbs_generic = [
        b.callback_data for row in kb_generic.inline_keyboard for b in row if b.callback_data
    ]
    assert "swemail_menu:run1" in cbs_generic

    kb_gone = _build_error_mediation_keyboard("run1", "pros1", "android", kind="job_gone")
    cbs_gone = [
        b.callback_data for row in kb_gone.inline_keyboard for b in row if b.callback_data
    ]
    assert "swemail_menu:run1" not in cbs_gone


def test_store_save_run_materials_preserves_in_progress_status(tmp_path: Path):
    store = JobStore(tmp_path / "jobs.db")
    store.save_prospect("p1", 1, 2, "raw", "https://example.com/j")
    store.create_run("r1", "p1", "android", ApplicationStatus.FILLING.value)
    store.save_run_materials(
        "r1",
        {
            "job": {"job_id": "j1", "company": "ElevenLabs", "role": "Android", "track": "android"},
            "target_email": "old@example.com",
            "cv_pdf_path": str(tmp_path / "cv.pdf"),
            "cover_letter_pdf_path": str(tmp_path / "cl.pdf"),
        },
    )
    run = store.get_run("r1")
    assert run is not None
    assert run["status"] == ApplicationStatus.FILLING.value
    assert run["target_email"] == "old@example.com"
    assert run["result"]["job"]["company"] == "ElevenLabs"


def test_runner_service_switch_email_reuses_kit_without_retailor(tmp_path: Path, monkeypatch):
    cfg = _make_cfg(tmp_path)
    llm = _StubLlm()
    pdf = _StubPdfRenderer()
    browser = _StubBrowser()

    monkeypatch.setattr("tg_apply_bot.runner_service.build_tailoring_provider", lambda _c: llm)
    monkeypatch.setattr("tg_apply_bot.runner_service.build_pdf_renderer", lambda _c: pdf)
    monkeypatch.setattr("tg_apply_bot.runner_service.build_browser_applicant", lambda _c: browser)
    monkeypatch.setattr("tg_apply_bot.runner_service.build_tracker", lambda _c: _StubTracker())

    async def _run():
        svc = RunnerService(cfg)
        code, body = await svc.handle_request(
            "POST",
            "/prospects",
            json.dumps(
                {"chat_id": 1, "message_id": 2, "raw_text": "ElevenLabs", "url": "https://elevenlabs.io/j"}
            ).encode(),
        )
        assert code == 201
        pid = body["prospect_id"]

        code, body = await svc.handle_request(
            "POST",
            f"/prospects/{pid}/apply",
            json.dumps({"track": "android", "target_email": "candidate+elevenlabs11@example.com", "mode": "apply"}).encode(),
        )
        assert code == 201
        run1 = body["run_id"]
        for _ in range(40):
            r1 = svc.store.get_run(run1)
            if r1 and r1["status"] == ApplicationStatus.SUBMITTED.value:
                break
            await asyncio.sleep(0.02)
        assert llm.tailor_calls == 1
        assert browser.applied_emails == ["candidate+elevenlabs11@example.com"]

        code, body = await svc.handle_request(
            "POST",
            f"/runs/{run1}/switch_email",
            json.dumps({"target_email": "alias2@example.net"}).encode(),
        )
        assert code == 201
        assert body["resumed_from_materials"] is True
        assert body["target_email"] == "alias2@example.net"
        run2 = body["run_id"]
        for _ in range(40):
            r2 = svc.store.get_run(run2)
            if r2 and r2["status"] == ApplicationStatus.SUBMITTED.value:
                break
            await asyncio.sleep(0.02)

        assert llm.tailor_calls == 1  # Not re-tailored!
        assert browser.applied_emails[-1] == "alias2@example.net"
        assert svc.store.get_prospect(pid)["target_email"] == "alias2@example.net"
        assert r2["cv_pdf_path"] == r1["cv_pdf_path"]

        # Switching with empty target_email generates a fresh Auto (+slug) email
        code, body = await svc.handle_request(
            "POST",
            f"/runs/{run2}/switch_email",
            json.dumps({"target_email": ""}).encode(),
        )
        assert code == 201
        assert body["resumed_from_materials"] is True
        assert body["target_email"].startswith("candidate+elevenlabs")
        assert body["target_email"] != "alias2@example.net"
        run3 = body["run_id"]
        for _ in range(40):
            r3 = svc.store.get_run(run3)
            if r3 and r3["status"] == ApplicationStatus.SUBMITTED.value:
                break
            await asyncio.sleep(0.02)
        assert llm.tailor_calls == 1

    asyncio.run(_run())
