"""Tests for job bank pagination, auto-tailor prep queue, form inspector, and kit delivery."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from tg_apply_bot.bot import TelegramApplyBot
from tg_apply_bot.config import (
    AppConfig,
    CandidateConfig,
    DiscoveryConfig,
    FacadesConfig,
    RunnerConfig,
    TelegramConfig,
)
from tg_apply_bot.discovery.matcher import is_aggregator_url
from tg_apply_bot.form_inspector import (
    extract_ashby_questions,
    extract_greenhouse_questions,
    is_prose_question,
    parse_ashby_url,
    parse_greenhouse_url,
)
from tg_apply_bot.models import ApplicationStatus, FormQuestionDraft, JobProspect, TailoredMaterials
from tg_apply_bot.runner_service import RunnerService
from tg_apply_bot.store import JobStore


def _make_cfg(tmp_path: Path) -> AppConfig:
    ach = tmp_path / "achievements.md"
    ach.write_text("# Achievements\nBuilt Kotlin & Rust systems.", encoding="utf-8")
    cv = tmp_path / "base_cv.md"
    cv.write_text("# Candidate\nSenior Engineer", encoding="utf-8")
    tracker = tmp_path / "tracker.md"
    tracker.write_text("# Tracker\n", encoding="utf-8")
    return AppConfig(
        telegram=TelegramConfig(bot_token="123:abc", owner_user_id=999),
        candidate=CandidateConfig(
            name="Test User",
            email="test@example.com",
            email_template="test+{slug}{rand}@example.com",
            phone="+4912345678",
            location="Berlin",
            work_authorization="EU Blue Card",
            salary_expectation="80k",
            linkedin="https://linkedin.com/in/test-user",
            github="https://github.com/test-user",
            achievements_path=ach,
            base_cv_paths={"android": cv, "backend": cv, "platform": cv},
            tracker_path=tracker,
            output_dir=tmp_path / "out",
        ),
        facades=FacadesConfig(),
        runner=RunnerConfig(db_path=tmp_path / "jobs.db", poll_interval_seconds=0.05),
        discovery=DiscoveryConfig(enabled=True, min_match_score=60),
    )


def test_form_inspector_greenhouse_and_prose_filter() -> None:
    assert parse_greenhouse_url("https://boards.greenhouse.io/gitlab/jobs/123456") == (
        "gitlab",
        "123456",
    )
    assert parse_greenhouse_url("https://job-boards.eu.greenhouse.io/acme/jobs/98765") == (
        "acme",
        "98765",
    )
    assert parse_greenhouse_url(
        "https://sumup.com/careers/positions/8644922002?gh_jid=8644922002"
    ) == ("sumup", "8644922002")
    assert parse_greenhouse_url(
        "https://flix.careers/job/8836372002?gh_jid=8836372002"
    ) == ("flix", "8836372002")
    assert parse_greenhouse_url("https://jobs.lever.co/acme/abc") is None

    payload = {
        "questions": [
            {"label": "First Name *", "required": True, "fields": [{"type": "input_text"}]},
            {"label": "LinkedIn Profile", "required": True, "fields": [{"type": "input_text"}]},
            {
                "label": "Tell us about your last production incident*",
                "required": True,
                "fields": [{"type": "textarea"}],
            },
            {
                "label": "Why do you want to join Acme?",
                "required": True,
                "fields": [{"type": "input_text"}],
            },
            {
                "label": "Optional extra notes",
                "required": False,
                "fields": [{"type": "textarea"}],
            },
        ]
    }
    questions = extract_greenhouse_questions(payload)
    labels = [q.label for q in questions]
    assert labels == [
        "Tell us about your last production incident",
        "Why do you want to join Acme?",
    ]
    assert questions[0].max_length is None
    assert questions[1].max_length == 250
    assert is_prose_question("Describe a user-facing feature you shipped", "textarea", True)
    assert not is_prose_question("Desired Salary", "input_text", True)
    assert is_aggregator_url("https://jobicy.com/jobs/165136")
    assert is_aggregator_url("https://www.arbeitnow.co.uk/jobs/companies/gitlab/role")
    assert not is_aggregator_url("https://sumup.com/careers/positions/8789067002?gh_jid=8789067002")


def test_form_inspector_ashby() -> None:
    assert parse_ashby_url(
        "https://jobs.ashbyhq.com/supabase/3b5d54ca-741b-45ac-bd3f-31605a0d3541"
    ) == ("supabase", "3b5d54ca-741b-45ac-bd3f-31605a0d3541")
    assert parse_ashby_url(
        "https://jobs.ashbyhq.com/supabase/3b5d54ca-741b-45ac-bd3f-31605a0d3541/application"
    ) == ("supabase", "3b5d54ca-741b-45ac-bd3f-31605a0d3541")
    assert parse_ashby_url("https://boards.greenhouse.io/gitlab/jobs/123456") is None

    ashby_payload = {
        "data": {
            "jobPosting": {
                "id": "3b5d54ca-741b-45ac-bd3f-31605a0d3541",
                "title": "AI Platform Engineer",
                "applicationForm": {
                    "fieldEntries": [
                        {"isRequired": True, "field": {"type": "String", "title": "Name"}},
                        {"isRequired": True, "field": {"type": "Email", "title": "Email"}},
                        {"isRequired": True, "field": {"type": "String", "title": "Linkedin"}},
                        {"isRequired": True, "field": {"type": "String", "title": "Github Profile"}},
                        {
                            "isRequired": True,
                            "field": {
                                "type": "LongText",
                                "title": "Tell us about your experience working in an async and/or remote environment. What practices or approaches have worked well for you? What challenges have you faced?",
                            },
                        },
                        {
                            "isRequired": False,
                            "field": {
                                "type": "LongText",
                                "title": "Have you made any open source contributions in the past that you'd like to share with us?",
                            },
                        },
                    ]
                },
            }
        }
    }
    qs = extract_ashby_questions(ashby_payload)
    assert len(qs) == 1
    assert "async and/or remote environment" in qs[0].label
    assert qs[0].field_type == "textarea"
    assert qs[0].max_length is None


@pytest.mark.anyio
async def test_tailor_documents_unmasks_eu_blue_card(tmp_path: Path) -> None:
    from tg_apply_bot.facades.llm_base import JsonLlmTailoringProvider

    class _DummyProvider(JsonLlmTailoringProvider):
        async def _complete_json(self, prompt: str) -> dict:
            return {
                "cv_markdown": "Work authorization: EU *** Card, immediate start",
                "cover_letter_markdown": "I hold an EU *** Card.",
                "tailoring_notes": "",
                "question_drafts": [
                    {"question": "Visa?", "draft_answer": "I hold an EU *** Card."}
                ],
            }

    cfg = _make_cfg(tmp_path)
    provider = _DummyProvider()
    job = JobProspect(job_id="1", company="Raisin", role="Backend", description="Go")
    mat = await provider.tailor_documents(
        job, cfg.candidate, "ach", "base", target_email="a@b.com", questions=["Visa?"]
    )
    assert "EU Blue Card" in mat.cv_markdown
    assert "***" not in mat.cv_markdown
    assert "EU Blue Card" in mat.cover_letter_markdown
    assert mat.question_drafts[0].draft_answer == "I hold an EU Blue Card."

    # Verify max_length enforcement trims cleanly on short input_text questions.
    class _LongAnswerProvider(JsonLlmTailoringProvider):
        async def _complete_json(self, prompt: str) -> dict:
            return {
                "cv_markdown": "# CV",
                "cover_letter_markdown": "CL",
                "question_drafts": [
                    {
                        "question": "Tech stack?",
                        "draft_answer": "AWS (ECS, EKS, Lambda, CloudFront), Kotlin Spring Boot, TypeScript NestJS, Go, Kafka, MySQL, MongoDB, Elasticsearch, Kubernetes. "
                        + "Extra verbose filler sentence that pushes this well past eighty characters.",
                    }
                ],
            }

    long_mat = await _LongAnswerProvider().tailor_documents(
        job,
        cfg.candidate,
        "ach",
        "base",
        target_email="a@b.com",
        questions=[{"label": "Tech stack?", "field_type": "text", "max_length": 80}],
    )
    assert len(long_mat.question_drafts[0].draft_answer) <= 80


def test_store_bank_pagination_filters_and_prep_status(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs.db")
    for i in range(7):
        store.upsert_discovered_job(
            job_key=f"k{i}",
            source="greenhouse",
            external_id=str(i),
            url=f"https://boards.greenhouse.io/co/jobs/{i}",
            company=f"Co{i}",
            title=f"Engineer {i}",
            location="Berlin",
            description="Kotlin",
            track="android",
            match_score=50 + i * 5,
            match_reason="Good fit",
        )
    store.set_discovered_prep_status(
        "k6",
        "ready",
        cv_pdf_path="/tmp/cv6.pdf",
        cover_letter_pdf_path="/tmp/cl6.pdf",
        question_drafts=[{"question": "Why Co6?", "draft_answer": "Strong match."}],
    )
    store.mark_discovered_status("k5", "applied")

    assert store.count_discovered_jobs(status="unreviewed", min_score=0) == 6
    page1 = store.list_discovered_jobs(status="unreviewed", limit=5, offset=0, min_score=0)
    page2 = store.list_discovered_jobs(status="unreviewed", limit=5, offset=5, min_score=0)
    assert len(page1) == 5
    assert len(page2) == 1
    assert page1[0]["job_key"] == "k6"
    assert page1[0]["question_drafts"] == [{"question": "Why Co6?", "draft_answer": "Strong match."}]

    ready_jobs = store.list_discovered_jobs(status="ready", limit=10, offset=0, min_score=0)
    assert [j["job_key"] for j in ready_jobs] == ["k6"]

    unprepared = store.list_unprepared_matched_jobs(min_score=60, limit=10)
    assert {j["job_key"] for j in unprepared} == {"k4", "k3", "k2"}


@pytest.mark.anyio
async def test_runner_bank_prepare_mark_applied_and_kit_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _make_cfg(tmp_path)
    svc = RunnerService(cfg)

    async def fake_parse_job(raw_text, page_text, url, default_track="android"):
        return JobProspect(
            job_id="job123",
            url=url,
            raw_text=raw_text,
            company="Acme",
            role="Senior Android Engineer",
            track=default_track,
            description="Kotlin",
        )

    async def fake_tailor(job, candidate, achievements, base_cv, target_email=None, questions=None):
        return TailoredMaterials(
            target_email=target_email or "test+acme@example.com",
            cv_markdown="# Test User\nKotlin",
            cover_letter_markdown="Dear Acme,\nHello.",
            question_drafts=[
                FormQuestionDraft(question=q, draft_answer="Built resilient systems.")
                for q in (questions or ["Tell us about your last production incident"])
            ],
        )

    async def fake_render(md, out_path, doc_type, forbidden_strings=None):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"%PDF-1.4 fake")
        return out_path

    svc._llm.parse_job = fake_parse_job  # type: ignore[method-assign]
    svc._llm.tailor_documents = fake_tailor  # type: ignore[method-assign]
    svc._pdf.render_pdf = fake_render  # type: ignore[method-assign]
    svc._browser.fetch_page_text = AsyncMock(return_value="Job page")  # type: ignore[method-assign]
    monkeypatch.setattr(
        "tg_apply_bot.pipeline.inspect_application_questions",
        AsyncMock(return_value=[]),
    )

    svc.store.upsert_discovered_job(
        job_key="acme1",
        source="greenhouse",
        external_id="1",
        url="https://boards.greenhouse.io/acme/jobs/1",
        company="Acme",
        title="Android Engineer",
        location="Berlin",
        description="Kotlin",
        track="android",
        match_score=85,
        match_reason="Great fit",
    )

    code, prep_resp = await svc.handle_request("POST", "/discovery/jobs/acme1/prepare", b"")
    assert code == 200
    job = prep_resp["job"]
    assert job["prep_status"] == "ready"
    assert job["target_email"] == "test+acme@example.com"
    assert Path(job["cv_pdf_path"]).exists()
    assert Path(job["cover_letter_pdf_path"]).exists()
    assert job["question_drafts"][0]["draft_answer"] == "Built resilient systems."

    code, mark_resp = await svc.handle_request("POST", "/discovery/jobs/acme1/mark_applied", b"")
    assert code == 200
    assert mark_resp["status"] == "applied"
    assert "Acme" in cfg.candidate.tracker_path.read_text(encoding="utf-8")

    # Pasted-URL run defaults to mode="kit" and finishes as KIT_READY without browser submit.
    code, p_resp = await svc.handle_request(
        "POST",
        "/prospects",
        b'{"chat_id":1,"message_id":2,"raw_text":"https://acme.test/job","url":"https://acme.test/job"}',
    )
    assert code == 201
    pid = p_resp["prospect_id"]
    code, r_resp = await svc.handle_request(
        "POST",
        "/runs",
        f'{{"prospect_id":"{pid}","track":"android"}}'.encode(),
    )
    assert code == 201
    run_id = r_resp["run_id"]
    for _ in range(30):
        _, st = await svc.handle_request("GET", f"/runs/{run_id}", b"")
        if st["status"] == ApplicationStatus.KIT_READY.value:
            break
        await asyncio.sleep(0.05)
    assert st["status"] == ApplicationStatus.KIT_READY.value


@pytest.mark.anyio
async def test_bot_bank_pagination_and_send_kit_ui(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    cv_pdf = tmp_path / "cv.pdf"
    cl_pdf = tmp_path / "cl.pdf"
    cv_pdf.write_bytes(b"%PDF-1.4 cv")
    cl_pdf.write_bytes(b"%PDF-1.4 cl")

    fake_client = SimpleNamespace(
        list_discovered_jobs=AsyncMock(
            return_value={
                "jobs": [
                    {
                        "job_key": "k1",
                        "company": "Acme",
                        "title": "Android Engineer",
                        "location": "Berlin",
                        "match_score": 88,
                        "track": "android",
                        "prep_status": "ready",
                        "url": "https://acme.test/job",
                    }
                ],
                "total": 7,
                "stats": {"total": 7, "ready": 2, "new": 5, "alerted": 2, "applied": 0},
            }
        )
    )
    bot = TelegramApplyBot(cfg)
    bot._client = fake_client  # type: ignore[assignment]
    sent_texts: list[tuple[str, object]] = []

    class FakeMsg:
        async def reply_text(self, text, **kwargs):
            sent_texts.append((text, kwargs.get("reply_markup")))

    await bot._send_bank_list(FakeMsg(), status_filter="unreviewed", page=0)
    assert len(sent_texts) == 1
    body, markup = sent_texts[0]
    assert "page 1/2, 7 matching" in body
    assert "[Android Engineer](https://acme.test/job)" in body
    flat_callbacks = [b.callback_data for row in markup.inline_keyboard for b in row]
    assert "bank:ready:0" in flat_callbacks
    assert "bank:unreviewed:1" in flat_callbacks
    assert "dkit:k1" in flat_callbacks

    # Verify _send_job_kit sends header, 2 PDFs, and prose question drafts.
    fake_tg_bot = SimpleNamespace(
        send_message=AsyncMock(),
        send_document=AsyncMock(),
    )
    await bot._send_job_kit(
        fake_tg_bot,
        999,
        {
            "job_key": "k1",
            "company": "Acme",
            "title": "Android Engineer",
            "url": "https://acme.test/job",
            "track": "android",
            "match_score": 88,
            "target_email": "test+acme@example.com",
            "cv_pdf_path": str(cv_pdf),
            "cover_letter_pdf_path": str(cl_pdf),
            "question_drafts": [
                {"question": "Last production incident?", "draft_answer": "Fixed latency spike."}
            ],
        },
    )
    assert fake_tg_bot.send_document.call_count == 2
    assert fake_tg_bot.send_message.call_count == 2
    header_msg = fake_tg_bot.send_message.call_args_list[0].kwargs["text"]
    assert "test+acme@example.com" in header_msg
    assert "https://linkedin.com/in/test-user" in header_msg
    assert "https://github.com/test-user" in header_msg
    q_call_kwargs = fake_tg_bot.send_message.call_args_list[1].kwargs
    q_msg = q_call_kwargs["text"]
    assert "Last production incident?" in q_msg
    assert "Fixed latency spike." in q_msg
    kit_kb = q_call_kwargs["reply_markup"]
    kit_cbs = [b.callback_data for row in kit_kb.inline_keyboard for b in row]
    assert "dmark:k1:applied" in kit_cbs
    assert "ddismiss:k1" in kit_cbs

    # Verify _ensure_kit_thread creates a human-friendly forum topic when topics are enabled.
    topic_bot = SimpleNamespace(
        get_me=AsyncMock(return_value=SimpleNamespace(has_topics_enabled=True)),
        create_forum_topic=AsyncMock(return_value=SimpleNamespace(message_thread_id=777)),
    )
    tid = await bot._ensure_kit_thread(
        topic_bot,
        999,
        "k1",
        {"company": "SumUp", "title": "Backend Engineer (Golang)", "track": "backend"},
    )
    assert tid == 777
    topic_bot.create_forum_topic.assert_awaited_once_with(
        chat_id=999, name="SumUp — Backend Engineer (Golang)"
    )

    # Verify _send_markdown_safe falls back to plain text when Markdown entity parsing fails (e.g. gh_jid).
    from telegram.error import BadRequest

    calls: list[dict] = []

    async def _flaky_send_message(**kwargs):
        calls.append(kwargs)
        if kwargs.get("parse_mode") == "Markdown":
            raise BadRequest("Can't parse entities: can't find end of the entity")
        return SimpleNamespace(message_id=1)

    flaky_bot = SimpleNamespace(send_message=_flaky_send_message)
    await bot._send_markdown_safe(flaky_bot, chat_id=999, text="https://sumup.com/?gh_jid=123")
    assert len(calls) == 2
    assert calls[0].get("parse_mode") == "Markdown"
    assert "parse_mode" not in calls[1]


@pytest.mark.anyio
async def test_agy_telegram_oauth_relay(tmp_path: Path, monkeypatch) -> None:
    import json

    from tg_apply_bot.bot import TelegramApplyBot
    from tg_apply_bot.config import (
        AppConfig,
        CandidateConfig,
        DiscoveryConfig,
        FacadesConfig,
        RunnerConfig,
        TelegramConfig,
    )
    from tg_apply_bot.facades.llm_agy import AgyTailoringProvider, extract_agy_auth_url
    from tg_apply_bot.runner_service import RunnerService

    auth_url = "https://accounts.google.com/o/oauth2/auth?client_id=123&redirect_uri=https%3A%2F%2Fantigravity.google%2Foauth-callback"
    assert extract_agy_auth_url(f"Authentication required.\n  {auth_url}\n") == auth_url

    cfg = AppConfig(
        telegram=TelegramConfig(bot_token="x", owner_user_id=999),
        candidate=CandidateConfig(
            name="Test",
            email_template="test+{slug}@example.com",
            phone="+49123",
            location="Berlin",
            work_authorization="EU Blue Card",
            salary_expectation="90k",
            github="https://github.com/t",
            linkedin="https://linkedin.com/in/t",
            achievements_path=tmp_path / "ach.md",
            tracker_path=tmp_path / "tracker.md",
            output_dir=tmp_path / "out",
            base_cvs={"android": tmp_path / "cv.md"},
        ),
        facades=FacadesConfig(llm_provider="agy", pdf_renderer="playwright", browser_driver="playwright"),
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
        discovery=DiscoveryConfig(enabled=False),
    )
    service = RunnerService(cfg)

    # Start RunnerService._handle_agy_auth_required in background, check /health, and submit code via /auth/submit.
    auth_task = asyncio.create_task(service._handle_agy_auth_required(auth_url))
    await asyncio.sleep(0.05)

    status, health = await service.handle_request("GET", "/health", b"")
    assert status == 200
    assert health["pending_auth"] is not None
    assert health["pending_auth"]["auth_url"] == auth_url
    auth_id = health["pending_auth"]["auth_id"]

    status, sub = await service.handle_request(
        "POST",
        "/auth/submit",
        json.dumps({"code": "https://antigravity.google/oauth-callback?code=4/SECRET_CODE&scope=email", "auth_id": auth_id}).encode(),
    )
    assert status == 200
    assert sub["ok"] is True
    assert await auth_task == "4/SECRET_CODE"

    # Verify AgyTailoringProvider feeds returned code into proc.stdin.
    written: list[bytes] = []

    class _FakeStdin:
        def write(self, data: bytes) -> None:
            written.append(data)

        async def drain(self) -> None:
            return None

    class _FakeStream:
        def __init__(self, chunks: list[bytes]) -> None:
            self._chunks = list(chunks)

        async def read(self, _n: int = 2048) -> bytes:
            if self._chunks:
                return self._chunks.pop(0)
            await asyncio.sleep(0.01)
            return b""

    envelope = json.dumps({"status": "SUCCESS", "response": '{"ok": true}', "usage": {}}).encode()

    class _FakeProc:
        returncode = None
        stdin = _FakeStdin()
        stdout = _FakeStream([envelope])
        stderr = _FakeStream([f"Authentication required. Please visit:\n  {auth_url}\n".encode()])

        async def wait(self) -> int:
            self.returncode = 0
            return 0

    async def _fake_exec(*_args, **_kwargs):
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)
    provider = AgyTailoringProvider(
        agy_bin="agy",
        on_auth_required=AsyncMock(return_value="PASTED_CODE"),
    )
    res = await provider._complete_json("ping")
    assert res == {"ok": True}
    assert written == [b"PASTED_CODE\n"]

    # Verify TelegramApplyBot forwards DM reply when _pending_auth_id is active.
    bot = TelegramApplyBot(cfg)
    bot._pending_auth_id = "abc123"
    bot._client = SimpleNamespace(submit_agy_auth=AsyncMock(return_value={"ok": True}))
    msg = SimpleNamespace(
        text="4/CODE_FROM_TG",
        caption=None,
        chat_id=999,
        message_id=10,
        reply_to_message=None,
        entities=None,
        caption_entities=None,
        reply_text=AsyncMock(),
    )
    update = SimpleNamespace(
        effective_message=msg,
        effective_user=SimpleNamespace(id=999),
    )
    await bot.on_dm_message(update, SimpleNamespace())
    bot._client.submit_agy_auth.assert_awaited_once_with("4/CODE_FROM_TG", auth_id="abc123")
    assert bot._pending_auth_id == ""


@pytest.mark.anyio
async def test_prepare_prospect_kit_promotes_and_populates_metadata(
    tmp_path: Path, monkeypatch
) -> None:
    import json

    cfg = _make_cfg(tmp_path)
    service = RunnerService(cfg)

    cv_pdf = tmp_path / "CV_Android_Acme.pdf"
    cl_pdf = tmp_path / "CoverLetter_Android_Acme.pdf"
    cv_pdf.write_bytes(b"%PDF-1.4 cv")
    cl_pdf.write_bytes(b"%PDF-1.4 cl")

    class _StubLlm:
        async def parse_job(self, raw_text, page_text, url, default_track="android"):
            return JobProspect(
                job_id="j1",
                url=url,
                company="Acme Corp",
                role="Senior Android Engineer",
                location="Berlin",
                track=default_track,
            )

        async def tailor_documents(
            self, job, candidate, achievements, base_cv, target_email=None, **_kw
        ):
            return TailoredMaterials(
                target_email=target_email or "custom@example.com",
                cv_markdown="# CV",
                cover_letter_markdown="# CL",
                question_drafts=[
                    FormQuestionDraft(
                        question="Why Acme?",
                        answer="Love Kotlin and Acme's mobile platform.",
                    )
                ],
            )

    class _StubPdf:
        async def render_pdf(self, md, out_path, kind, forbidden_strings=None):
            return cv_pdf if kind == "cv" else cl_pdf

    class _StubBrowser:
        async def fetch_page_text(self, url):
            return "Acme Corp — Senior Android Engineer in Berlin"

    service._llm = _StubLlm()  # type: ignore[assignment]
    service._pdf = _StubPdf()  # type: ignore[assignment]
    service._browser = _StubBrowser()  # type: ignore[assignment]

    async def _no_qs(_url: str):
        return []

    monkeypatch.setattr("tg_apply_bot.pipeline.inspect_application_questions", _no_qs)
    monkeypatch.setattr("tg_apply_bot.runner_service.inspect_application_questions", _no_qs)

    code, created = await service.handle_request(
        "POST",
        "/prospects",
        json.dumps(
            {
                "chat_id": 999,
                "message_id": 12,
                "raw_text": "https://boards.greenhouse.io/acme/jobs/12345",
                "url": "https://boards.greenhouse.io/acme/jobs/12345",
                "target_email": "alias@example.com",
            }
        ).encode(),
    )
    assert code == 201
    pid = created["prospect_id"]

    code, res = await service.handle_request(
        "POST",
        f"/prospects/{pid}/prepare_kit",
        json.dumps({"track": "android"}).encode(),
    )
    assert code == 200
    assert res["ok"] is True
    job = res["job"]
    assert job["source"] == "manual"
    assert job["company"] == "Acme Corp"
    assert job["title"] == "Senior Android Engineer"
    assert job["location"] == "Berlin"
    assert job["track"] == "android"
    assert job["target_email"] == "alias@example.com"
    assert job["prep_status"] == "ready"
    assert job["cv_pdf_path"] == str(cv_pdf)
    assert job["cover_letter_pdf_path"] == str(cl_pdf)
    assert len(job["question_drafts"]) == 1
    assert job["question_drafts"][0]["question"] == "Why Acme?"


@pytest.mark.anyio
async def test_pasted_link_apply_callback_uses_kit_flow(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    bot = TelegramApplyBot(cfg)
    bot._has_topics_enabled = False

    cv_pdf = tmp_path / "CV.pdf"
    cl_pdf = tmp_path / "CL.pdf"
    cv_pdf.write_bytes(b"%PDF-1.4 cv")
    cl_pdf.write_bytes(b"%PDF-1.4 cl")

    kit_job = {
        "job_key": "manual_key_1",
        "source": "manual",
        "company": "Acme Corp",
        "title": "Senior Android Engineer",
        "url": "https://boards.greenhouse.io/acme/jobs/12345",
        "track": "android",
        "match_score": 100,
        "target_email": "alias@example.com",
        "cv_pdf_path": str(cv_pdf),
        "cover_letter_pdf_path": str(cl_pdf),
        "question_drafts": [
            {"question": "Why Acme?", "answer": "Great mobile team."}
        ],
    }
    bot._client = SimpleNamespace(
        prepare_prospect_kit=AsyncMock(return_value={"ok": True, "job": kit_job})
    )  # type: ignore[assignment]

    sent_messages: list[dict] = []
    sent_docs: list[dict] = []

    class _FakeTgBot:
        async def send_message(self, **kwargs):
            sent_messages.append(kwargs)
            return SimpleNamespace(message_id=len(sent_messages))

        async def send_document(self, **kwargs):
            sent_docs.append(kwargs)
            return SimpleNamespace(message_id=100 + len(sent_docs))

    deleted = False

    async def _delete_msg():
        nonlocal deleted
        deleted = True

    msg = SimpleNamespace(
        chat_id=999,
        chat=SimpleNamespace(type="private"),
        message_id=50,
        message_thread_id=None,
        delete=_delete_msg,
    )
    query = SimpleNamespace(
        data="apply:pid42:android",
        message=msg,
        from_user=SimpleNamespace(id=999),
        answer=AsyncMock(),
        edit_message_text=AsyncMock(),
    )
    update = SimpleNamespace(callback_query=query, effective_user=SimpleNamespace(id=999))
    ctx = SimpleNamespace(bot=_FakeTgBot())

    await bot.on_callback(update, ctx)
    assert bot._tasks
    await asyncio.gather(*list(bot._tasks))

    bot._client.prepare_prospect_kit.assert_awaited_once_with("pid42", "android")
    assert deleted is True
    assert len(sent_docs) == 2
    assert any("Application Kit: Acme Corp" in m["text"] for m in sent_messages)
    assert all("Match `100/100`" not in m["text"] for m in sent_messages)
    last_kb = sent_messages[-1]["reply_markup"]
    cb_data = [btn.callback_data for row in last_kb.inline_keyboard for btn in row]
    assert "dmark:manual_key_1:applied" in cb_data
    assert "ddismiss:manual_key_1" in cb_data
    assert "dkit_rerun:manual_key_1" in cb_data
