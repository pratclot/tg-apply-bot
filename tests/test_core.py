"""Unit tests for tg_apply_bot core logic, facades, and pipeline."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

from tg_apply_bot.bot import (
    TelegramApplyBot,
    emoji_to_track,
    extract_email_override,
    extract_first_url,
)
from tg_apply_bot.config import AppConfig, CandidateConfig, FacadesConfig, RunnerConfig, TelegramConfig
from tg_apply_bot.facades.browser_agy import AgyBrowserApplicant
from tg_apply_bot.facades.llm_agy import AgyTailoringProvider, parse_agy_json_envelope
from tg_apply_bot.facades.llm_gemini import GeminiTailoringProvider
from tg_apply_bot.runner_service import RunnerService
from tg_apply_bot.facades.base import (
    ApplicationTracker,
    BrowserApplicant,
    PdfRenderer,
    TailoringProvider,
)
from tg_apply_bot.facades.pdf_playwright import sanitize_forbidden_text
from tg_apply_bot.facades.tracker_markdown import MarkdownTableTracker
from tg_apply_bot.models import (
    ApplicationResult,
    ApplicationStatus,
    FormActionPlan,
    FormFieldDescriptor,
    JobProspect,
    TailoredMaterials,
)
from tg_apply_bot.pipeline import ApplicationPipeline


class _FakeLlm(TailoringProvider):
    async def parse_job(
        self, raw_text: str, page_text: str, url: str | None, default_track: str = "android"
    ) -> JobProspect:
        return JobProspect(
            job_id="abc123",
            url=url,
            raw_text=raw_text,
            company="Acme GmbH",
            role="Senior Android Engineer",
            location="Berlin",
            track=default_track,
            description="Kotlin & Compose",
        )

    async def tailor_documents(
        self,
        job: JobProspect,
        candidate: CandidateConfig,
        achievements: str,
        base_cv: str,
        target_email: str | None = None,
    ) -> TailoredMaterials:
        return TailoredMaterials(
            target_email=target_email or "candidate+acmegmbh11@example.com",
            cv_markdown=f"# {candidate.name}\nPhone: {candidate.phone}\nKotlin Expert",
            cover_letter_markdown="Dear Acme team,\nExcited to apply.",
        )

    async def plan_form_actions(
        self,
        job: JobProspect,
        candidate: CandidateConfig,
        target_email: str,
        fields: list[FormFieldDescriptor],
        achievements: str,
    ) -> FormActionPlan:
        return FormActionPlan()


class _FakePdf(PdfRenderer):
    async def render_pdf(
        self,
        markdown_text: str,
        output_path: Path,
        doc_type: Literal["cv", "cover_letter"],
        forbidden_strings: list[str] | None = None,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cleaned = sanitize_forbidden_text(markdown_text, forbidden_strings)
        output_path.write_text(cleaned, encoding="utf-8")
        return output_path


class _FakeBrowser(BrowserApplicant):
    async def fetch_page_text(self, url: str) -> str:
        return "Senior Android Engineer at Acme GmbH in Berlin"

    async def apply_to_job(self, *args, **kwargs) -> ApplicationResult:
        raise AssertionError("Should not be called in dry_run")


def test_extract_first_url_and_owner_guard() -> None:
    assert extract_first_url("Check this out: https://jobs.ashbyhq.com/foo/123).") == (
        "https://jobs.ashbyhq.com/foo/123"
    )
    assert extract_first_url("no link here") is None

    cfg = AppConfig(telegram=TelegramConfig(bot_token="x", owner_user_id=42))
    bot = TelegramApplyBot(cfg)
    assert bot._is_owner(42) is True
    assert bot._is_owner(99) is False
    assert bot._is_owner(None) is False
    assert emoji_to_track("👍") == "android"
    assert emoji_to_track("💻") == "backend"
    assert emoji_to_track("⚙️") == "platform"


def test_markdown_tracker_appends_incrementing_row(tmp_path: Path) -> None:
    tracker_file = tmp_path / "applications_tracker.md"
    tracker_file.write_text(
        "| # | Company | Role | Location | Job Link | Tailored CV | Targeted Email | Status | Date |\n"
        "|---|---------|------|----------|----------|-------------|----------------|--------|------|\n"
        "| 21 | Sowelo | Senior Android | Remote | — | `CV.pdf` | `a@b.com` | Submitted | 2026-11-23 |\n",
        encoding="utf-8",
    )
    tracker = MarkdownTableTracker(tracker_file)
    tracker.record_application(
        JobProspect(job_id="1", company="Acme", role="Android", location="Berlin", url="https://x.com"),
        TailoredMaterials(
            target_email="candidate@example.com",
            cv_markdown="",
            cover_letter_markdown="",
            cv_pdf_path=tmp_path / "CV_Android_Acme.pdf",
        ),
        "Submitted",
    )
    lines = tracker_file.read_text(encoding="utf-8").splitlines()
    assert lines[-1].startswith("| 22 | Acme | Android | Berlin | https://x.com | `CV_Android_Acme.pdf` |")


def test_pipeline_dry_run_strips_phone_from_cv(tmp_path: Path) -> None:
    cfg = AppConfig(
        candidate=CandidateConfig(
            name="Jane Doe",
            phone="+491700000000",
            achievements_path=tmp_path / "ach.md",
            tracker_path=tmp_path / "tracker.md",
            output_dir=tmp_path / "out",
            base_cvs={"android": tmp_path / "base.md"},
        )
    )
    (tmp_path / "ach.md").write_text("Built Yassir monorepo", encoding="utf-8")
    (tmp_path / "base.md").write_text("# JANE", encoding="utf-8")

    pipeline = ApplicationPipeline(
        cfg=cfg,
        llm=_FakeLlm(),
        pdf=_FakePdf(),
        browser=_FakeBrowser(),
        tracker=MarkdownTableTracker(cfg.candidate.tracker_path),
    )
    result = asyncio.run(
        pipeline.run(raw_text="https://acme.example/job", url="https://acme.example/job", dry_run=True)
    )
    assert result.status == ApplicationStatus.PENDING
    assert result.cv_pdf_path is not None and result.cv_pdf_path.exists()
    assert "+491700000000" not in result.cv_pdf_path.read_text(encoding="utf-8")


def test_gemini_provider_falls_back_on_503(monkeypatch) -> None:
    milestones: list[str] = []

    async def on_ms(msg: str) -> None:
        milestones.append(msg)

    provider = GeminiTailoringProvider(
        api_key="test-key",
        model="primary-model",
        fallback_models=["backup-model"],
        retries_per_model=1,
        on_milestone=on_ms,
    )
    calls: list[str] = []

    def fake_generate(model_name: str, prompt: str) -> str:
        calls.append(model_name)
        if model_name == "primary-model":
            raise RuntimeError("503 UNAVAILABLE")
        return '{"ok": true}'

    monkeypatch.setattr(provider, "_generate_sync", fake_generate)
    assert asyncio.run(provider._complete_json("test1")) == {"ok": True}
    assert asyncio.run(provider._complete_json("test2")) == {"ok": True}
    # Second call goes straight to promoted healthy model
    assert calls == ["primary-model", "backup-model", "backup-model"]
    assert any("Promoted backup-model" in m for m in milestones)


def test_runner_service_persists_prospects_and_debug_toggle(tmp_path: Path) -> None:
    cfg = AppConfig(
        facades={"llm_provider": "command", "llm_command": "echo '{}'"},
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
    )
    svc = RunnerService(cfg)
    code, body = asyncio.run(svc.handle_request("GET", "/health", b""))
    assert code == 200 and body["debug_mode"] is False

    code, body = asyncio.run(svc.handle_request("POST", "/debug", b'{"enabled": true}'))
    assert code == 200 and body["debug_mode"] is True

    code, body = asyncio.run(
        svc.handle_request(
            "POST",
            "/prospects",
            b'{"chat_id": 1, "message_id": 2, "raw_text": "hi", "url": "https://x.com"}',
        )
    )
    assert code == 201 and "prospect_id" in body
    pid = body["prospect_id"]
    assert svc.store.get_prospect(pid)["url"] == "https://x.com"

    svc.store.create_run("run-1", pid, "android", "Failed")
    code, body = asyncio.run(svc.handle_request("GET", "/runs?limit=5", b""))
    assert code == 200 and len(body["runs"]) == 1
    assert body["runs"][0]["prospect_id"] == pid
    assert body["runs"][0]["status"] == "Failed"


def test_agy_provider_parses_json_envelope() -> None:
    raw = '{"conversation_id":"abc","status":"SUCCESS","response":"{\\"company\\": \\"Acme\\"}\\n","duration_seconds":1.2}'
    resp_text, env = parse_agy_json_envelope(raw)
    assert env["duration_seconds"] == 1.2
    assert '"Acme"' in resp_text


def test_agy_browser_applicant_confirm_flow(tmp_path: Path, monkeypatch) -> None:
    applicant = AgyBrowserApplicant(FacadesConfig(browser_driver="agy"))
    calls: list[str] = []

    async def fake_run_agy(prompt: str, work_dir=None, conversation_id: str = ""):
        calls.append(conversation_id or "initial")
        if not conversation_id:
            return {"status": "AWAITING_SUBMIT", "message": "Filled form"}, "conv-123"
        return {"status": "SUBMITTED", "message": "Done!"}, "conv-123"

    monkeypatch.setattr(applicant, "_run_agy", fake_run_agy)

    async def confirm(_shot, _anim) -> bool:
        return True

    res = asyncio.run(
        applicant.apply_to_job(
            job=JobProspect(job_id="1", url="https://example.com/job", company="Acme"),
            materials=TailoredMaterials(
                target_email="candidate@example.com", cv_markdown="", cover_letter_markdown=""
            ),
            candidate=CandidateConfig(),
            tailoring_provider=_FakeLlm(),
            achievements="",
            work_dir=tmp_path,
            confirm_submit=confirm,
        )
    )
    assert res.status == ApplicationStatus.SUBMITTED
    assert calls == ["initial", "conv-123"]


def test_extract_email_override_and_pipeline_override(tmp_path: Path) -> None:
    assert extract_email_override("Apply here https://join.com/123\nemail: alias2@example.net") == (
        "alias2@example.net"
    )
    assert extract_email_override("email: auto\nhttps://join.com/123") == ""
    assert extract_email_override("Contact jobs@company.com to apply") == ""

    cfg = AppConfig(
        candidate=CandidateConfig(
            achievements_path=tmp_path / "ach.md",
            tracker_path=tmp_path / "tracker.md",
            output_dir=tmp_path / "out",
            base_cvs={"android": tmp_path / "base.md"},
        )
    )
    (tmp_path / "ach.md").write_text("Built monorepo", encoding="utf-8")
    (tmp_path / "base.md").write_text("# JANE", encoding="utf-8")

    pipeline = ApplicationPipeline(
        cfg=cfg,
        llm=_FakeLlm(),
        pdf=_FakePdf(),
        browser=_FakeBrowser(),
        tracker=MarkdownTableTracker(cfg.candidate.tracker_path),
    )
    result = asyncio.run(
        pipeline.run(
            raw_text="https://join.com/jobs/1",
            url="https://join.com/jobs/1",
            target_email="alias1@example.com",
            dry_run=True,
        )
    )
    assert result.target_email == "alias1@example.com"


def test_runner_service_email_settings_and_prospect_override(tmp_path: Path) -> None:
    cfg = AppConfig(
        candidate=CandidateConfig(
            email_aliases=["alias1@example.com", "alias2@example.net"]
        ),
        facades={"llm_provider": "command", "llm_command": "echo '{}'"},
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
    )
    svc = RunnerService(cfg)

    code, body = asyncio.run(svc.handle_request("GET", "/email", b""))
    assert code == 200
    assert body["target_email"] == ""
    assert body["email_aliases"] == ["alias1@example.com", "alias2@example.net"]

    code, body = asyncio.run(
        svc.handle_request("POST", "/email", b'{"target_email": "alias2@example.net"}')
    )
    assert code == 200 and body["target_email"] == "alias2@example.net"

    code, body = asyncio.run(svc.handle_request("GET", "/health", b""))
    assert code == 200 and body["target_email"] == "alias2@example.net"

    code, body = asyncio.run(
        svc.handle_request(
            "POST",
            "/prospects",
            b'{"chat_id": 1, "message_id": 2, "raw_text": "hi", "url": "https://join.com/1"}',
        )
    )
    pid = body["prospect_id"]
    code, body = asyncio.run(
        svc.handle_request(
            "POST",
            f"/prospects/{pid}/email",
            b'{"target_email": "alias1@example.com"}',
        )
    )
    assert code == 200 and body["target_email"] == "alias1@example.com"
    assert svc.store.get_prospect(pid)["target_email"] == "alias1@example.com"

    code, body = asyncio.run(svc.handle_request("POST", "/email", b'{"target_email": "auto"}'))
    assert code == 200 and body["target_email"] == ""


def test_agy_browser_applicant_submit_revision_loop(tmp_path: Path, monkeypatch) -> None:
    applicant = AgyBrowserApplicant(FacadesConfig(browser_driver="agy"))
    prompts: list[str] = []

    async def fake_run_agy(prompt: str, work_dir=None, conversation_id: str = ""):
        prompts.append(prompt)
        if len(prompts) == 1:
            return {"status": "AWAITING_SUBMIT", "message": "Filled form"}, "conv-1"
        if len(prompts) == 2:
            return {"status": "AWAITING_SUBMIT", "message": "Updated salary"}, "conv-1"
        return {"status": "SUBMITTED", "message": "Submitted!"}, "conv-1"

    monkeypatch.setattr(applicant, "_run_agy", fake_run_agy)

    decisions: list[bool | str] = ["Change salary to 80k", True]

    async def confirm(_shot, _anim) -> bool | str:
        return decisions.pop(0)

    res = asyncio.run(
        applicant.apply_to_job(
            job=JobProspect(job_id="1", url="https://example.com/job", company="Acme"),
            materials=TailoredMaterials(
                target_email="candidate@example.com", cv_markdown="", cover_letter_markdown=""
            ),
            candidate=CandidateConfig(),
            tailoring_provider=_FakeLlm(),
            achievements="",
            work_dir=tmp_path,
            confirm_submit=confirm,
        )
    )
    assert res.status == ApplicationStatus.SUBMITTED
    assert len(prompts) == 3
    assert "Change salary to 80k" in prompts[1]


def test_runner_service_confirm_accepts_feedback(tmp_path: Path) -> None:
    cfg = AppConfig(
        facades={"llm_provider": "command", "llm_command": "echo '{}'"},
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
    )
    svc = RunnerService(cfg)

    async def _exercise():
        fut: asyncio.Future[bool | str] = asyncio.get_running_loop().create_future()
        svc._confirm_futures["run-fb"] = fut
        code, body = await svc.handle_request(
            "POST", "/runs/run-fb/confirm", b'{"confirm": false, "feedback": "Use 80k salary"}'
        )
        assert code == 200 and body == {"ok": True}
        assert await fut == "Use 80k salary"

    asyncio.run(_exercise())


def test_bot_thread_reply_routes_submit_feedback_vs_new_convo() -> None:
    from types import SimpleNamespace

    cfg = AppConfig(telegram=TelegramConfig(bot_token="x", owner_user_id=42))
    bot = TelegramApplyBot(cfg)
    bot._register_run_message("run-abc", 101)
    bot._thread_to_run[555] = "run-topic"

    calls: list[tuple] = []

    class _FakeClient:
        async def get_run(self, run_id: str, since: int = 0) -> dict:
            return {"run_id": run_id, "status": "Awaiting Submit", "pending_confirm": True}

        async def send_confirm(self, run_id: str, confirm: bool, feedback: str = "") -> None:
            calls.append(("confirm", run_id, confirm, feedback))

        async def create_prospect(self, chat_id, msg_id, text, url, target_email="") -> str:
            calls.append(("prospect", url))
            return "pid-new"

        async def get_email_settings(self) -> dict:
            return {"target_email": ""}

    bot._client = _FakeClient()  # type: ignore[assignment]

    replies: list[str] = []

    class _FakeMsg:
        def __init__(self, text: str, reply_to_id: int | None = None, thread_id: int | None = None):
            self.text = text
            self.caption = None
            self.entities = None
            self.caption_entities = None
            self.chat_id = 42
            self.message_id = 200
            self.message_thread_id = thread_id
            self.reply_to_message = SimpleNamespace(message_id=reply_to_id) if reply_to_id else None

        async def reply_text(self, text: str, **_kwargs):
            replies.append(text)

    class _FakeBot:
        async def edit_message_reply_markup(self, **_kwargs):
            pass

    ctx = SimpleNamespace(bot=_FakeBot())
    user = SimpleNamespace(id=42)

    # 1. Reply to a run message -> treated as submit-stage suggestion for run-abc
    asyncio.run(
        bot.on_dm_message(SimpleNamespace(effective_message=_FakeMsg("Make it shorter", reply_to_id=101), effective_user=user), ctx)
    )
    # 2. Message in a forum topic -> treated as submit-stage suggestion for run-topic
    asyncio.run(
        bot.on_dm_message(SimpleNamespace(effective_message=_FakeMsg("Change salary to 82k", thread_id=555), effective_user=user), ctx)
    )
    # 3. Standalone message -> treated as a new job prospect
    asyncio.run(
        bot.on_dm_message(SimpleNamespace(effective_message=_FakeMsg("https://jobs.example.com/123"), effective_user=user), ctx)
    )

    assert calls == [
        ("confirm", "run-abc", False, "Make it shorter"),
        ("confirm", "run-topic", False, "Change salary to 82k"),
        ("prospect", "https://jobs.example.com/123"),
    ]


def test_runner_service_resume_skips_prepare_when_materials_exist(tmp_path: Path) -> None:
    cfg = AppConfig(
        facades={"llm_provider": "command", "llm_command": "echo '{}'"},
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
    )
    svc = RunnerService(cfg)
    svc.store.save_prospect("pid-1", 42, 10, "Android role", "https://jobs.example.com/1")
    cv_pdf = tmp_path / "cv.pdf"
    cv_pdf.write_bytes(b"%PDF-1.4")

    svc.store.create_run("run-old", "pid-1", "android", "Failed")
    svc.store.finish_run(
        "run-old",
        "Failed",
        {
            "job": {"job_id": "j1", "url": "https://jobs.example.com/1", "raw_text": "Android role", "company": "Acme", "role": "Android", "track": "android"},
            "target_email": "me@example.com",
            "cv_pdf_path": str(cv_pdf),
        },
    )

    browser_calls: list[str] = []

    class _FakeBrowser:
        async def apply_to_job(self, job, materials, **_kwargs):
            browser_calls.append(str(materials.cv_pdf_path))
            return ApplicationResult(
                job=job,
                status=ApplicationStatus.SUBMITTED,
                target_email=materials.target_email,
                cv_pdf_path=materials.cv_pdf_path,
                message="ok",
            )

    svc._browser = _FakeBrowser()  # type: ignore[assignment]

    async def _exercise():
        code, body = await svc.handle_request("POST", "/runs/run-old/resume", b"{}")
        assert code == 201
        assert body["resumed_from_materials"] is True
        task = svc._run_tasks.get(body["run_id"])
        if task:
            await task

    asyncio.run(_exercise())
    assert browser_calls == [str(cv_pdf)]


def test_bot_format_topic_name_and_rename() -> None:
    from types import SimpleNamespace

    cfg = AppConfig(telegram=TelegramConfig(bot_token="x", owner_user_id=42))
    bot = TelegramApplyBot(cfg)
    assert bot._format_topic_name("TomorrowMind GmbH", "Senior Platform Engineer", "platform", "abcdef12") == "TomorrowMind GmbH — Senior Platform Engineer"
    assert len(bot._format_topic_name("A" * 100, "B" * 100, "android", "abcdef12")) == 128

    edited: list[tuple[int, int, str]] = []

    class _FakeTgBot:
        async def edit_forum_topic(self, chat_id: int, message_thread_id: int, name: str):
            edited.append((chat_id, message_thread_id, name))

    bot._run_to_thread["run-1"] = 777
    asyncio.run(bot._rename_run_thread(_FakeTgBot(), 42, "run-1", "Acme", "Android Dev", "android"))
    assert edited == [(42, 777, "Acme — Android Dev")]


def test_runner_service_mark_applied_updates_tracker(tmp_path: Path) -> None:
    tracker_path = tmp_path / "applications_tracker.md"
    cfg = AppConfig(
        candidate={"tracker_path": tracker_path},
        facades={"llm_provider": "command", "llm_command": "echo '{}'"},
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
    )
    svc = RunnerService(cfg)
    svc.store.save_prospect("pid-2", 42, 11, "Platform role", "https://jobs.example.com/2")
    svc.store.create_run("run-blk", "pid-2", "platform", "Blocked (CAPTCHA / Gate)")
    svc.store.finish_run(
        "run-blk",
        "Blocked (CAPTCHA / Gate)",
        {
            "job": {
                "job_id": "j2",
                "url": "https://jobs.example.com/2",
                "raw_text": "Platform role",
                "company": "TomorrowMind",
                "role": "Platform Eng",
                "track": "platform",
            },
            "target_email": "me@example.com",
            "cv_pdf_path": str(tmp_path / "CV_Platform.pdf"),
        },
    )

    code, body = asyncio.run(svc.handle_request("POST", "/runs/run-blk/mark_applied", b"{}"))
    assert code == 200 and body["status"] == "Submitted"
    assert svc.store.get_run("run-blk")["status"] == "Submitted"
    text = tracker_path.read_text(encoding="utf-8")
    assert "TomorrowMind" in text and "| Submitted |" in text


def test_bot_menu_button_does_not_delete_topic_and_reuses_menu_topic() -> None:
    from types import SimpleNamespace

    cfg = AppConfig(telegram=TelegramConfig(bot_token="x", owner_user_id=42))
    bot = TelegramApplyBot(cfg)
    bot._has_topics_enabled = True

    deleted: list[tuple[int, int]] = []
    sent: list[tuple[int, int, str]] = []

    class _FakeTgBot:
        async def create_forum_topic(self, chat_id: int, name: str):
            return SimpleNamespace(message_thread_id=900)

        async def delete_forum_topic(self, chat_id: int, message_thread_id: int):
            deleted.append((chat_id, message_thread_id))

        async def send_message(self, chat_id: int, text: str, message_thread_id: int = 0, **_kw):
            sent.append((chat_id, message_thread_id, text))

    class _FakeClient:
        async def list_discovered_jobs(self, **_kw) -> dict:
            return {"stats": {"total": 1, "new": 1, "alerted": 0, "applied": 0}, "jobs": []}

    bot._client = _FakeClient()  # type: ignore[assignment]
    msg = SimpleNamespace(
        text="🏦 Bank", caption=None, chat_id=42, message_id=1, message_thread_id=555
    )
    update = SimpleNamespace(effective_message=msg, effective_user=SimpleNamespace(id=42))
    ctx = SimpleNamespace(bot=_FakeTgBot())

    asyncio.run(bot.on_dm_message(update, ctx))
    assert deleted == []
    assert sent and sent[0][0] == 42 and sent[0][1] == 900


def test_is_yes_no_question():
    from tg_apply_bot.bot import _is_yes_no_question

    assert _is_yes_no_question("Do you require visa sponsorship?") is True
    assert _is_yes_no_question("Are you legally authorized to work in Germany?") is True
    assert _is_yes_no_question("Willing to relocate? (Yes/No)") is True
    assert _is_yes_no_question("What is your expected salary?") is False
    assert _is_yes_no_question("Enter the 6-digit code sent to your email.") is False
    assert _is_yes_no_question("1. Do you need a visa?\n2. What is your notice period?") is False
    assert _is_yes_no_question("- Are you in the EU?\n- LinkedIn URL?") is False


def test_enforce_target_email_and_tailor_documents() -> None:
    from tg_apply_bot.facades.base import enforce_target_email
    from tg_apply_bot.facades.llm_base import JsonLlmTailoringProvider

    candidate = CandidateConfig(
        email_template="candidate+{slug}{rand}@example.com",
        email_aliases=["alias1@example.com", "alias2@example.net"],
    )
    base_cv = (
        "# JANE DOE\n"
        "**Location:** Berlin, Germany\n"
        "**Email:** candidate+cv8@example.com\n"
        "## Summary\nEngineer\n"
    )
    sanitized = enforce_target_email(base_cv, "alias2@example.net", candidate)
    assert "**Email:** alias2@example.net" in sanitized
    assert "candidate+cv8@example.com" not in sanitized

    # Even if LLM ignores prompt and echoes base CV email or alias, tailor_documents enforces chosen email.
    class _StubProvider(JsonLlmTailoringProvider):
        def __init__(self) -> None:
            self.seen_prompt = ""

        async def _complete_json(self, prompt: str) -> dict:
            self.seen_prompt = prompt
            return {
                "cv_markdown": (
                    "# JANE DOE\n"
                    "**Email:** candidate+cv8@example.com\n"
                    "Contact: [candidate+cv8@example.com](mailto:candidate+cv8@example.com)\n"
                ),
                "cover_letter_markdown": (
                    "Jane Doe\n"
                    "Email: alias1@example.com\n\n"
                    "Dear Hiring Team at Acme (careers@acme.com),\n"
                ),
                "tailoring_notes": "ok",
            }

    provider = _StubProvider()
    job = JobProspect(company="Acme", role="Android", location="Berlin", description="desc")
    materials = asyncio.run(
        provider.tailor_documents(
            job=job,
            candidate=candidate,
            achievements="",
            base_cv=base_cv,
            target_email="alias2@example.net",
        )
    )
    assert "candidate+cv8@example.com" not in provider.seen_prompt
    assert materials.target_email == "alias2@example.net"
    assert "**Email:** alias2@example.net" in materials.cv_markdown
    assert "[alias2@example.net](mailto:alias2@example.net)" in materials.cv_markdown
    assert "candidate+cv8@example.com" not in materials.cv_markdown
    assert "Email: alias2@example.net" in materials.cover_letter_markdown
    assert "alias1@example.com" not in materials.cover_letter_markdown
    assert "careers@acme.com" in materials.cover_letter_markdown


def test_local_config_override(tmp_path: Path) -> None:
    from tg_apply_bot.config import load_config, save_local_override

    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "facades:\n  llm_provider: agy\n  browser_driver: hermes\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.facades.llm_provider == "agy"
    assert cfg.facades.browser_driver == "hermes"

    save_local_override(cfg, {"facades": {"browser_driver": "agy", "llm_model": "gemini-3.7-flash"}})
    local_file = tmp_path / "config.local.yaml"
    assert local_file.exists()

    reloaded = load_config(cfg_file)
    assert reloaded.facades.llm_provider == "agy"
    assert reloaded.facades.browser_driver == "agy"
    assert reloaded.facades.llm_model == "gemini-3.7-flash"

    # Removing keys with None prunes empty file
    save_local_override(reloaded, {"facades": {"browser_driver": None, "llm_model": None}})
    assert not local_file.exists()
    reset_cfg = load_config(cfg_file)
    assert reset_cfg.facades.browser_driver == "hermes"
