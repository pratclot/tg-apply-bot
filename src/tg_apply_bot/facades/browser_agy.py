"""Antigravity CLI (`agy`) browser automation facade with screenshot-to-GIF stitching."""

from __future__ import annotations

import asyncio
import logging
import shutil
from contextvars import ContextVar
from pathlib import Path

from tg_apply_bot.config import CandidateConfig, FacadesConfig
from tg_apply_bot.facades.base import (
    AskUserCallback,
    BrowserApplicant,
    ConfirmSubmitCallback,
    ProgressCallback,
    TailoringProvider,
    build_browser_apply_prompt,
)
from tg_apply_bot.facades.llm_agy import parse_agy_json_envelope, resolve_agy_cmd_prefix
from tg_apply_bot.facades.llm_base import extract_json_object
from tg_apply_bot.usage import TokenUsageEvent, UsageCallback, get_usage_context
from tg_apply_bot.models import (
    ApplicationResult,
    ApplicationStatus,
    JobProspect,
    ProgressEvent,
    TailoredMaterials,
)

logger = logging.getLogger(__name__)
_browser_op_ctx: ContextVar[str] = ContextVar("tg_apply_bot_browser_op", default="browser_apply")


async def stitch_screenshots_to_gif(
    screenshots: list[Path], gif_path: Path, width: int = 960
) -> Path | None:
    """Stitch ordered PNG screenshots into a Telegram-ready animated GIF using ffmpeg."""
    existing = [p for p in screenshots if p.exists()]
    if not existing or shutil.which("ffmpeg") is None:
        return None
    concat_file = gif_path.with_suffix(".txt")
    lines = []
    for p in existing:
        lines.append(f"file '{p.resolve()}'")
        lines.append("duration 1.5")
    lines.append(f"file '{existing[-1].resolve()}'")
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-vf",
        f"scale={width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
        "-loop",
        "0",
        str(gif_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
    )
    await proc.communicate()
    return gif_path if proc.returncode == 0 and gif_path.exists() else None


class AgyBrowserApplicant(BrowserApplicant):
    """Delegates web page reading and form filling to `agy --print` (browser subagent)."""

    def __init__(
        self, facades_cfg: FacadesConfig, on_usage: UsageCallback | None = None
    ) -> None:
        self._cfg = facades_cfg
        self._cmd_prefix = resolve_agy_cmd_prefix(facades_cfg.agy_bin, use_rtk=facades_cfg.agy_use_rtk)
        self.on_usage = on_usage

    def _emit_usage(self, operation: str, envelope: dict) -> None:
        if self.on_usage is None:
            return
        usage = envelope.get("usage") or {}
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        think_tok = int(usage.get("thinking_tokens") or 0)
        cache_tok = int(usage.get("cache_read_tokens") or 0)
        total_tok = int(usage.get("total_tokens") or (in_tok + out_tok + think_tok))
        ctx = get_usage_context()
        try:
            self.on_usage(
                TokenUsageEvent(
                    operation=operation,
                    provider="agy_browser",
                    model=self._cfg.llm_model or "default",
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    thinking_tokens=think_tok,
                    cache_read_tokens=cache_tok,
                    total_tokens=total_tok,
                    duration_seconds=float(envelope.get("duration_seconds") or 0.0),
                    num_turns=int(envelope.get("num_turns") or 1),
                    run_id=ctx.run_id,
                    source_type=ctx.source_type,
                    label=ctx.label,
                )
            )
        except Exception:
            logger.debug("Failed to record agy browser token usage", exc_info=True)

    async def _run_agy(
        self,
        prompt: str,
        work_dir: Path | None = None,
        conversation_id: str = "",
    ) -> tuple[dict, str]:
        cmd = [
            *self._cmd_prefix,
            "--print",
            prompt,
            "--output-format",
            "json",
            "--mode",
            "auto",
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--print-timeout",
            "900s",
        ]
        if conversation_id:
            cmd.extend(["--conversation", conversation_id])
        if work_dir is not None:
            cmd.extend(["--add-dir", str(work_dir)])
        if self._cfg.llm_model:
            cmd.extend(["--model", self._cfg.llm_model])

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            err = stderr.decode("utf-8", "replace").strip() or stdout.decode("utf-8", "replace").strip()
            raise RuntimeError(f"agy browser run exited with {proc.returncode}: {err[:400]}")

        resp_text, envelope = parse_agy_json_envelope(stdout.decode("utf-8"))
        self._emit_usage(_browser_op_ctx.get(), envelope)
        conv_id = str(envelope.get("conversation_id") or "")
        return extract_json_object(resp_text), conv_id

    async def fetch_page_text(self, url: str) -> str:
        prompt = (
            f"Open {url} using your browser tool and extract the full job posting text "
            "(company, role, location, requirements, description). "
            'Return ONLY valid JSON: {"page_text": "..."}.'
        )
        tok = _browser_op_ctx.set("browser_fetch")
        try:
            data, _ = await self._run_agy(prompt)
        finally:
            _browser_op_ctx.reset(tok)
        return str(data.get("page_text") or "")

    async def apply_to_job(
        self,
        job: JobProspect,
        materials: TailoredMaterials,
        candidate: CandidateConfig,
        tailoring_provider: TailoringProvider,
        achievements: str,
        work_dir: Path,
        on_progress: ProgressCallback | None = None,
        ask_user: AskUserCallback | None = None,
        confirm_submit: ConfirmSubmitCallback | None = None,
    ) -> ApplicationResult:
        if not job.url:
            return ApplicationResult(
                job=job,
                status=ApplicationStatus.FAILED,
                target_email=materials.target_email,
                message="No job URL provided to automate.",
            )

        work_dir.mkdir(parents=True, exist_ok=True)
        if on_progress is not None:
            await on_progress(
                ProgressEvent(
                    status=ApplicationStatus.FILLING,
                    message=f"Delegating browser application to agy for {job.url}",
                )
            )

        pause_before_submit = confirm_submit is not None
        submit_rule = (
            "DO NOT click the final Submit button yet. Stop on the filled review screen and save "
            f"a screenshot to {work_dir / 'preview.png'}."
            if pause_before_submit
            else f"Submit the application and save a screenshot to {work_dir / 'submitted.png'}."
        )

        prompt = build_browser_apply_prompt(
            job=job,
            candidate=candidate,
            target_email=materials.target_email,
            work_dir_str=str(work_dir),
            cv_pdf_str=str(materials.cv_pdf_path or ""),
            cover_letter_pdf_str=str(materials.cover_letter_pdf_path or ""),
            submit_rule=submit_rule,
            tool_label="browser subagent",
        )

        tok = _browser_op_ctx.set("browser_apply")
        try:
            data, conv_id = await self._run_agy(prompt, work_dir=work_dir)
        finally:
            _browser_op_ctx.reset(tok)
        raw_status = str(data.get("status") or "FAILED").upper()
        message = str(data.get("message") or "")

        if raw_status == "NEEDS_INPUT" and ask_user is not None:
            questions = data.get("unanswered_questions") or ["Additional input required"]
            answer = await ask_user("\n".join(f"- {q}" for q in questions))
            tok = _browser_op_ctx.set("browser_answer")
            try:
                data, conv_id = await self._run_agy(
                    f"User answered: {answer}\nContinue filling the form. {submit_rule} "
                    'Return ONLY valid JSON: {"status": "...", "message": "..."}.',
                    work_dir=work_dir,
                    conversation_id=conv_id,
                )
            finally:
                _browser_op_ctx.reset(tok)
            raw_status = str(data.get("status") or "FAILED").upper()
            message = str(data.get("message") or "")

        preview_shot = work_dir / "preview.png"
        if not preview_shot.exists():
            pngs = sorted(work_dir.glob("*.png"))
            preview_shot = pngs[-1] if pngs else preview_shot

        for _ in range(10):
            if raw_status != "AWAITING_SUBMIT" or confirm_submit is None:
                break
            if on_progress is not None and preview_shot.exists():
                await on_progress(
                    ProgressEvent(
                        status=ApplicationStatus.AWAITING_SUBMIT,
                        message="Form filled by agy. Ready for submission preview.",
                        screenshot_path=preview_shot,
                    )
                )
            decision = await confirm_submit(preview_shot if preview_shot.exists() else None, None)
            if isinstance(decision, str) and decision.strip():
                feedback = decision.strip()
                if on_progress is not None:
                    await on_progress(
                        ProgressEvent(
                            status=ApplicationStatus.FILLING,
                            message=f"Applying suggestions: {feedback[:120]}",
                        )
                    )
                tok = _browser_op_ctx.set("browser_update")
                try:
                    data, conv_id = await self._run_agy(
                        f"Owner reviewed the preview and requested changes before submitting:\n{feedback}\n\n"
                        f"Update the open form in the browser accordingly. {submit_rule} "
                        "Return ONLY valid JSON: "
                        '{"status": "AWAITING_SUBMIT|SUBMITTED|BLOCKED|NEEDS_INPUT|FAILED", '
                        '"message": "...", "unanswered_questions": ["..."]}.',
                        work_dir=work_dir,
                        conversation_id=conv_id,
                    )
                finally:
                    _browser_op_ctx.reset(tok)
                raw_status = str(data.get("status") or "FAILED").upper()
                message = str(data.get("message") or "")
                if raw_status == "NEEDS_INPUT" and ask_user is not None:
                    questions = data.get("unanswered_questions") or ["Additional input required"]
                    answer = await ask_user("\n".join(f"- {q}" for q in questions))
                    tok = _browser_op_ctx.set("browser_answer")
                    try:
                        data, conv_id = await self._run_agy(
                            f"User answered: {answer}\nContinue filling the form. {submit_rule} "
                            'Return ONLY valid JSON: {"status": "...", "message": "..."}.',
                            work_dir=work_dir,
                            conversation_id=conv_id,
                        )
                    finally:
                        _browser_op_ctx.reset(tok)
                    raw_status = str(data.get("status") or "FAILED").upper()
                    message = str(data.get("message") or "")
                preview_shot = work_dir / "preview.png"
                if not preview_shot.exists():
                    pngs = sorted(work_dir.glob("*.png"))
                    preview_shot = pngs[-1] if pngs else preview_shot
                continue

            if not decision:
                raw_status = "CANCELLED"
                message = "Cancelled by owner before submission."
                break

            tok = _browser_op_ctx.set("browser_submit")
            try:
                submit_data, conv_id = await self._run_agy(
                    "Owner confirmed submission. Click the final Submit button in the open browser tab, "
                    f"wait 3 seconds, save {work_dir / 'submitted.png'}. "
                    "If clicking Submit triggers an email verification code or security code input "
                    "(for example Greenhouse's 8-character code), keep the browser tab open and return "
                    "status='NEEDS_INPUT' with unanswered_questions=['Enter the verification code']. "
                    "Otherwise return ONLY valid JSON: "
                    '{"status": "SUBMITTED|NEEDS_INPUT|FAILED", "message": "...", "unanswered_questions": ["..."]}.',
                    work_dir=work_dir,
                    conversation_id=conv_id,
                )
            finally:
                _browser_op_ctx.reset(tok)
            raw_status = str(submit_data.get("status") or "SUBMITTED").upper()
            message = str(submit_data.get("message") or "Submitted via agy browser.")

            for _ in range(2):
                if raw_status != "NEEDS_INPUT" or ask_user is None:
                    break
                questions = submit_data.get("unanswered_questions") or ["Enter verification code"]
                answer = await ask_user("\n".join(f"- {q}" for q in questions))
                tok = _browser_op_ctx.set("browser_submit")
                try:
                    submit_data, conv_id = await self._run_agy(
                        f"User provided: {answer}\nEnter this code/answer in the open browser tab, "
                        f"click Submit, wait 3 seconds, save {work_dir / 'submitted.png'}, and return ONLY valid JSON: "
                        '{"status": "SUBMITTED|NEEDS_INPUT|FAILED", "message": "...", "unanswered_questions": ["..."]}.',
                        work_dir=work_dir,
                        conversation_id=conv_id,
                    )
                finally:
                    _browser_op_ctx.reset(tok)
                raw_status = str(submit_data.get("status") or "SUBMITTED").upper()
                message = str(submit_data.get("message") or "Submitted via agy browser.")
            break

        status_map = {s.name: s for s in ApplicationStatus}
        final_status = status_map.get(raw_status, ApplicationStatus.FAILED)

        all_shots = sorted(work_dir.glob("*.png"))
        gif_path = await stitch_screenshots_to_gif(
            all_shots, work_dir / "application.gif", width=self._cfg.gif_width
        )
        final_shot = all_shots[-1] if all_shots else None

        return ApplicationResult(
            job=job,
            status=final_status,
            target_email=materials.target_email,
            cv_pdf_path=materials.cv_pdf_path,
            cover_letter_pdf_path=materials.cover_letter_pdf_path,
            gif_path=gif_path,
            final_screenshot_path=final_shot,
            message=message,
        )
