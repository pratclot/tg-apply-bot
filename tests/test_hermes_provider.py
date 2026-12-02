"""Tests for the Hermes CLI tailoring provider."""

from __future__ import annotations

import asyncio

from tg_apply_bot.config import FacadesConfig
from tg_apply_bot.facades.browser_hermes import BROWSER_TOOLSETS, HermesBrowserApplicant
from tg_apply_bot.facades.llm_hermes import (
    ZERO_TOOL_TOOLSET,
    HermesTailoringProvider,
    clean_hermes_stdout,
    extract_hermes_session_id,
)


def test_clean_hermes_stdout_drops_session_line():
    raw = '{"score": 10}\n\nsession_id: local-abc123\n'
    assert clean_hermes_stdout(raw) == '{"score": 10}'


def test_build_cmd_uses_zero_tool_toolset_by_default():
    cmd = HermesTailoringProvider()._build_cmd(ZERO_TOOL_TOOLSET)
    assert cmd[0].endswith("hermes")
    assert cmd[1:3] == ["chat", "--query-file"]
    assert "--oneshot" in cmd and "-Q" in cmd
    assert "--error-format" not in cmd
    idx = cmd.index("--toolsets")
    assert cmd[idx + 1] == ZERO_TOOL_TOOLSET


def test_build_cmd_omits_toolsets_when_empty():
    cmd = HermesTailoringProvider()._build_cmd("")
    assert "--toolsets" not in cmd


def test_build_cmd_passes_model_provider_reasoning():
    p = HermesTailoringProvider(model="m1", provider="deepseek", reasoning="low")
    cmd = p._build_cmd(ZERO_TOOL_TOOLSET)
    assert cmd[cmd.index("--model") + 1] == "m1"
    assert cmd[cmd.index("--provider") + 1] == "deepseek"
    assert cmd[cmd.index("--reasoning") + 1] == "low"


def test_complete_json_falls_back_to_default_toolsets(monkeypatch):
    p = HermesTailoringProvider(toolsets="bogus", max_attempts=2)
    seen: list[str] = []

    async def fake_run(prompt: str, toolsets: str) -> str:
        seen.append(toolsets)
        if toolsets:
            raise RuntimeError(
                "hermes exited with 1: invalid_params (toolsets: unknown or invalid toolset name: 'bogus')"
            )
        return '{"score": 42, "track": "android", "reason": "ok"}'

    monkeypatch.setattr(p, "_run_once", fake_run)
    out = asyncio.run(p._complete_json("prompt"))
    assert out["score"] == 42
    assert seen == ["bogus", ""]


def test_complete_json_retries_transient_failure(monkeypatch):
    p = HermesTailoringProvider(max_attempts=2)
    calls = {"n": 0}

    async def fake_run(prompt: str, toolsets: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("hermes exited with 1: 429 rate limited")
        return '{"score": 5}'

    monkeypatch.setattr(p, "_run_once", fake_run)
    assert asyncio.run(p._complete_json("prompt")) == {"score": 5}
    assert calls["n"] == 2


def test_build_cmd_wraps_ssh_and_sudo_when_remote():
    p = HermesTailoringProvider(
        hermes_bin="/home/hermes/.local/bin/hermes",
        ssh_host="remote-host",
        ssh_user="hermes",
    )
    cmd = p._build_cmd(ZERO_TOOL_TOOLSET)
    assert cmd[:6] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "remote-host"]
    assert "sudo -iu hermes /home/hermes/.local/bin/hermes chat --query-file -" in cmd[6]
    assert f"--toolsets {ZERO_TOOL_TOOLSET}" in cmd[6]


def test_build_cmd_wraps_ssh_without_sudo_when_user_empty():
    p = HermesTailoringProvider(hermes_bin="hermes", ssh_host="remote-host")
    cmd = p._build_cmd("")
    assert cmd[:6] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "remote-host"]
    assert cmd[6].startswith("hermes chat --query-file -")
    assert "sudo" not in cmd[6]


def test_build_cmd_uses_local_sudo_when_host_empty_and_user_set():
    p = HermesTailoringProvider(hermes_bin="hermes", ssh_host="", ssh_user="hermes")
    cmd = p._build_cmd("")
    assert cmd[:4] == ["sudo", "-iu", "hermes", "hermes"]
    b = HermesBrowserApplicant(FacadesConfig(hermes_bin="hermes", hermes_ssh_host="", hermes_ssh_user="hermes"))
    assert b._ssh_exec_argv("echo ok")[:4] == ["sudo", "-iu", "hermes", "bash"]


def test_extract_hermes_session_id():
    text, sid = extract_hermes_session_id('{"ok": true}\n\nsession_id: local-xyz\n')
    assert text == '{"ok": true}'
    assert sid == "local-xyz"


def test_hermes_browser_build_cmd_uses_yolo_browser_toolsets_and_resume():
    cfg = FacadesConfig(
        hermes_bin="/home/hermes/.local/bin/hermes",
        hermes_ssh_host="remote-host",
        hermes_ssh_user="hermes",
        hermes_display=":99",
    )
    b = HermesBrowserApplicant(cfg)
    cmd = b._build_cmd("local-123")
    assert cmd[:6] == ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "remote-host"]
    assert "env DISPLAY=:99" in cmd[6]
    assert "--yolo" in cmd[6]
    assert f"--toolsets {BROWSER_TOOLSETS}" in cmd[6]
    assert "--resume local-123" in cmd[6]


def test_hermes_browser_handles_verification_code_needs_input_loop(monkeypatch, tmp_path):
    from tg_apply_bot.config import CandidateConfig
    from tg_apply_bot.models import ApplicationStatus, JobProspect, TailoredMaterials

    b = HermesBrowserApplicant(FacadesConfig(hermes_bin="hermes"))
    prompts: list[str] = []
    responses = iter(
        [
            (
                {
                    "status": "NEEDS_INPUT",
                    "message": "Sent code",
                    "unanswered_questions": ["Enter the verification code sent to alias1@example.com"],
                },
                "sess-1",
            ),
            ({"status": "AWAITING_SUBMIT", "message": "Ready"}, "sess-1"),
            ({"status": "SUBMITTED", "message": "Done"}, "sess-1"),
        ]
    )

    async def fake_run(prompt: str, session_id: str = ""):
        prompts.append(prompt)
        return next(responses)

    async def fake_ask(_q: str) -> str:
        return "123456"

    async def fake_confirm(_s, _a):
        return True

    monkeypatch.setattr(b, "_run_hermes", fake_run)
    job = JobProspect(job_id="j1", url="https://join.com/companies/acme/1", raw_text="desc")
    materials = TailoredMaterials(
        target_email="candidate+acme@example.com",
        cv_markdown="cv",
        cover_letter_markdown="cl",
    )
    cand = CandidateConfig(email_aliases=["alias1@example.com", "alias2@example.net"])

    res = asyncio.run(
        b.apply_to_job(
            job=job,
            materials=materials,
            candidate=cand,
            tailoring_provider=None,  # type: ignore[arg-type]
            achievements="",
            work_dir=tmp_path,
            ask_user=fake_ask,
            confirm_submit=fake_confirm,
        )
    )
    assert res.status == ApplicationStatus.SUBMITTED
    assert "alias1@example.com" in prompts[0]
    assert "Aggregator rule:" in prompts[0]
    assert "LinkedIn Easy Apply" in prompts[0]
    assert "123456" in prompts[1]
