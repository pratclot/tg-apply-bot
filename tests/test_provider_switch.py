"""Tests for runtime LLM provider switching through the runner API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from tg_apply_bot import runner_service
from tg_apply_bot.config import AppConfig, RunnerConfig
from tg_apply_bot.runner_service import PROVIDER_SETTING_KEY, RunnerService


class _FakeProvider:
    def __init__(self, name: str) -> None:
        self.name = name

    async def _complete_json(self, prompt: str) -> dict:
        return {"ok": True}


def _cfg(tmp_path: Path, provider: str = "agy") -> AppConfig:
    return AppConfig(
        facades={"llm_provider": provider},  # type: ignore[arg-type]
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
    )


def _install_fakes(monkeypatch, probe_error: str = "") -> None:
    monkeypatch.setattr(
        runner_service,
        "build_tailoring_provider",
        lambda cfg, on_usage=None: _FakeProvider(cfg.facades.llm_provider),
    )

    async def fake_probe(provider) -> str:
        return probe_error

    monkeypatch.setattr(RunnerService, "_probe_provider", staticmethod(fake_probe))


def _post(svc: RunnerService, body: dict) -> tuple[int, dict]:
    return asyncio.run(
        svc.handle_request("POST", "/provider", json.dumps(body).encode())
    )


def test_switch_updates_live_provider_and_persists(tmp_path: Path, monkeypatch) -> None:
    _install_fakes(monkeypatch)
    svc = RunnerService(_cfg(tmp_path, "agy"))

    code, body = _post(svc, {"provider": "hermes"})
    assert code == 200
    assert body["provider"] == "hermes"
    assert body["config_provider"] == "agy"
    assert body["override"] is True
    assert svc._llm.name == "hermes"
    assert svc.discovery._llm.name == "hermes"

    # A restart keeps the runtime choice even though config.yaml still says agy.
    restarted = RunnerService(_cfg(tmp_path, "agy"))
    assert restarted.active_provider == "hermes"
    assert restarted.store.get_setting(PROVIDER_SETTING_KEY, "") == "hermes"


def test_reset_returns_to_config_provider(tmp_path: Path, monkeypatch) -> None:
    _install_fakes(monkeypatch)
    svc = RunnerService(_cfg(tmp_path, "agy"))
    _post(svc, {"provider": "gemini"})

    code, body = _post(svc, {"reset": True})
    assert code == 200
    assert body["provider"] == "agy"
    assert body["override"] is False
    assert RunnerService(_cfg(tmp_path, "agy")).active_provider == "agy"


def test_failed_probe_keeps_current_provider(tmp_path: Path, monkeypatch) -> None:
    _install_fakes(monkeypatch, probe_error="Authentication required.")
    svc = RunnerService(_cfg(tmp_path, "hermes"))

    code, body = _post(svc, {"provider": "agy"})
    assert code == 502
    assert "Authentication required." in body["error"]
    assert body["provider"] == "hermes"
    assert svc._llm.name == "hermes"
    assert svc.store.get_setting(PROVIDER_SETTING_KEY, "") == ""


def test_unknown_provider_is_rejected(tmp_path: Path, monkeypatch) -> None:
    _install_fakes(monkeypatch)
    svc = RunnerService(_cfg(tmp_path, "hermes"))

    code, body = _post(svc, {"provider": "gpt-9"})
    assert code == 400
    assert "gpt-9" in body["error"]
    assert "hermes" in body["choices"]
    assert svc.active_provider == "hermes"


def test_health_reports_active_and_config_provider(tmp_path: Path, monkeypatch) -> None:
    _install_fakes(monkeypatch)
    svc = RunnerService(_cfg(tmp_path, "agy"))
    _post(svc, {"provider": "hermes"})

    code, body = asyncio.run(svc.handle_request("GET", "/health", b""))
    assert code == 200
    assert body["llm_provider"] == "hermes"
    assert body["llm_provider_config"] == "agy"


def test_parse_agy_usage_envelope_and_provider_quota_cache(tmp_path: Path, monkeypatch) -> None:
    from tg_apply_bot.bot import TelegramApplyBot
    from tg_apply_bot.facades.llm_agy import parse_agy_usage_envelope

    sample = json.dumps(
        {
            "status": "SUCCESS",
            "command": {
                "name": "usage",
                "data": {
                    "groups": [
                        {
                            "name": "Gemini Models",
                            "buckets": [
                                {
                                    "id": "gemini-5h",
                                    "window": "5h",
                                    "remaining_fraction": 0.92,
                                    "reset_time": "2099-01-01T00:00:00Z",
                                },
                                {
                                    "id": "gemini-weekly",
                                    "window": "weekly",
                                    "remaining_fraction": 0.80,
                                    "reset_time": "2099-01-05T00:00:00Z",
                                },
                            ],
                        }
                    ]
                },
            },
        }
    )
    parsed = parse_agy_usage_envelope(sample)
    assert parsed["ok"] is True
    assert parsed["groups"][0]["buckets"][0]["remaining_pct"] == 92

    _install_fakes(monkeypatch)
    calls = 0

    async def fake_fetch_agy_usage(agy_bin: str = "agy", timeout_seconds: int = 15) -> dict:
        nonlocal calls
        calls += 1
        return parsed

    monkeypatch.setattr("tg_apply_bot.runner_service.fetch_agy_usage", fake_fetch_agy_usage)
    svc = RunnerService(_cfg(tmp_path, "agy"))

    code, body1 = asyncio.run(svc.handle_request("GET", "/provider?quota=1", b""))
    assert code == 200
    assert calls == 1
    assert body1["quotas"]["agy"]["groups"][0]["buckets"][1]["remaining_pct"] == 80
    assert body1["quotas"]["hermes"]["note"] == "No remote quota API"

    # Cached on second call without refresh=1
    code, body2 = asyncio.run(svc.handle_request("GET", "/provider?quota=1", b""))
    assert code == 200
    assert calls == 1

    # Forced refresh bypasses cache
    code, body3 = asyncio.run(svc.handle_request("GET", "/provider?quota=1&refresh=1", b""))
    assert code == 200
    assert calls == 2

    rendered = TelegramApplyBot._provider_text(body3)
    assert "agy · Gemini Models" in rendered
    assert "5h `92%`" in rendered
    assert "weekly `80%`" in rendered
    assert "hermes:" in rendered
    kb = TelegramApplyBot._provider_markup(body3)
    callbacks = [btn.callback_data for row in kb.inline_keyboard for btn in row]
    assert "setprov:__quota__" in callbacks
    assert "setmodmenu:agy" in callbacks
    assert "setmodmenu:hermes" in callbacks


def test_model_selection_persists_per_provider_and_updates_browser(tmp_path: Path, monkeypatch):
    from tg_apply_bot.facades.browser_hermes import HermesBrowserApplicant
    from tg_apply_bot.facades.llm_agy import parse_agy_models_output

    raw = (
        "Fetching available models...\n"
        "gemini-4-neon-high\tGemini 4 Neon (High)\n"
        "gemini-4-carbon-high\tGemini 4 Carbon (High)\n"
    )
    parsed = parse_agy_models_output(raw)
    assert [m["id"] for m in parsed] == ["gemini-4-neon-high", "gemini-4-carbon-high"]

    _install_fakes(monkeypatch)
    cfg = _cfg(tmp_path, "agy")
    cfg.facades.browser_driver = "hermes"
    svc = RunnerService(cfg)

    code, res = asyncio.run(
        svc.handle_request("POST", "/models", b'{"provider":"agy","model":"gemini-4-carbon-high"}')
    )
    assert code == 200
    assert res["model"] == "gemini-4-carbon-high"
    assert svc.get_provider_model("agy") == "gemini-4-carbon-high"

    code, res_h = asyncio.run(
        svc.handle_request("POST", "/models", b'{"provider":"hermes","model":"claude-sonnet-5-5"}')
    )
    assert code == 200
    assert res_h["model"] == "claude-sonnet-5-5"
    assert isinstance(svc._browser, HermesBrowserApplicant)
    assert svc._browser._model_override == "claude-sonnet-5-5"


def test_fuzzy_search_applications_matches_email_slug_company_and_description(tmp_path: Path):
    from tg_apply_bot.store import JobStore

    store = JobStore(tmp_path / "jobs.db")
    store.upsert_discovered_job(
        job_key="jk1",
        source="greenhouse:sumup",
        external_id="1",
        url="https://boards.greenhouse.io/sumup/jobs/1",
        company="SumUp",
        title="Senior Android Engineer",
        location="Berlin",
        description="Jetpack Compose Kotlin payments SDK",
        track="android",
        match_score=90,
        match_reason="great",
    )
    store.set_discovered_prep_status(
        "jk1",
        "ready",
        target_email="candidate+sumup42@example.com",
        cv_pdf_path="/tmp/CV_SumUp.pdf",
        cover_letter_pdf_path="/tmp/CL_SumUp.pdf",
        question_drafts=[],
    )
    store.save_prospect("p1", 1, 2, "Kubernetes Terraform AWS platform", "https://acme.io/jobs/9")
    store.create_run("r1", "p1", "platform", "submitted")
    store.finish_run(
        "r1",
        "submitted",
        {
            "job": {"company": "Acme Cloud", "role": "Platform SRE", "url": "https://acme.io/jobs/9"},
            "target_email": "candidate+acme99@example.com",
            "cv_pdf_path": "/tmp/CV_Acme.pdf",
            "cover_letter_pdf_path": "/tmp/CL_Acme.pdf",
        },
    )

    by_slug = store.search_applications("sumup42")
    assert by_slug and by_slug[0]["company"] == "SumUp"
    assert by_slug[0]["target_email"] == "candidate+sumup42@example.com"

    by_desc = store.search_applications("terrafom kuberntes")
    assert by_desc and by_desc[0]["company"] == "Acme Cloud"
    assert by_desc[0]["cv_pdf_path"] == "/tmp/CV_Acme.pdf"

    assert store.get_application("d", "jk1")["company"] == "SumUp"
    assert store.get_application("r", "r1")["company"] == "Acme Cloud"
    assert store.get_application("d", "missing") is None


def test_cleanup_job_topic_never_deletes_topics(tmp_path: Path):
    from unittest.mock import AsyncMock

    from tg_apply_bot.bot import TelegramApplyBot

    cfg = _cfg(tmp_path, "agy")
    bot_inst = TelegramApplyBot(cfg)
    bot_inst._menu_thread_id = 100
    fake_tg_bot = AsyncMock()

    assert asyncio.run(bot_inst._cleanup_job_topic(fake_tg_bot, 1, None)) is False
    assert asyncio.run(bot_inst._cleanup_job_topic(fake_tg_bot, 1, 100)) is False
    assert asyncio.run(bot_inst._cleanup_job_topic(fake_tg_bot, 1, 555)) is False
    fake_tg_bot.delete_forum_topic.assert_not_called()


def test_resolve_readable_pdf_handles_permission_error_and_remaps(tmp_path: Path, monkeypatch):
    from tg_apply_bot.bot import TelegramApplyBot

    cfg = _cfg(tmp_path, "agy")
    out_dir = tmp_path / "generated_applications"
    sub = out_dir / "sumup_123"
    sub.mkdir(parents=True)
    remapped = sub / "CV_Android_sumup.pdf"
    remapped.write_bytes(b"%PDF")
    cfg.candidate.output_dir = out_dir

    bot_inst = TelegramApplyBot(cfg)
    orig_is_file = Path.is_file

    def fake_is_file(self: Path) -> bool:
        if str(self).startswith("/home/chief/"):
            raise PermissionError(13, "Permission denied", str(self))
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", fake_is_file)

    assert (
        bot_inst._resolve_readable_pdf(
            "/home/chief/Documents/job_search/tg_apply_bot/generated_applications/sumup_123/CV_Android_sumup.pdf"
        )
        == remapped
    )
    assert bot_inst._resolve_readable_pdf("/home/chief/secret/missing.pdf") is None


def test_switch_browser_driver_and_persists(tmp_path: Path, monkeypatch) -> None:
    _install_fakes(monkeypatch)

    class _FakeBrowser:
        def __init__(self, driver: str) -> None:
            self.driver = driver

    monkeypatch.setattr(
        runner_service,
        "build_browser_applicant",
        lambda cfg, on_usage=None: _FakeBrowser(cfg.facades.browser_driver),
    )

    cfg = AppConfig(
        facades={"llm_provider": "agy", "browser_driver": "hermes"},  # type: ignore[arg-type]
        runner=RunnerConfig(db_path=tmp_path / "jobs.db"),
    )
    svc = RunnerService(cfg)
    assert svc.active_browser == "hermes"

    code, body = asyncio.run(
        svc.handle_request("POST", "/browser", json.dumps({"browser_driver": "agy"}).encode())
    )
    assert code == 200
    assert body["browser_driver"] == "agy"
    assert body["config_browser_driver"] == "hermes"
    assert body["override"] is True
    assert svc._browser.driver == "agy"

    # Switching LLM provider preserves the browser driver override.
    code, _ = _post(svc, {"provider": "gemini"})
    assert code == 200
    assert svc.active_browser == "agy"

    # Restart preserves browser driver override.
    restarted = RunnerService(cfg)
    assert restarted.active_browser == "agy"

    # Reset returns to config.yaml default.
    code, body = asyncio.run(
        restarted.handle_request("POST", "/browser", json.dumps({"reset": True}).encode())
    )
    assert code == 200
    assert body["browser_driver"] == "hermes"
    assert body["override"] is False

    # Unknown browser driver rejected.
    code, body = asyncio.run(
        restarted.handle_request("POST", "/browser", json.dumps({"browser_driver": "bogus"}).encode())
    )
    assert code == 400
    assert "Unknown browser driver" in body["error"]
