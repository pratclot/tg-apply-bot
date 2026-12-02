"""Hermes Agent CLI browser automation facade with optional remote SSH staging."""

from __future__ import annotations

import asyncio
import logging
import shlex
import shutil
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
from tg_apply_bot.facades.browser_agy import stitch_screenshots_to_gif
from tg_apply_bot.facades.llm_base import extract_json_object
from tg_apply_bot.facades.llm_hermes import extract_hermes_session_id, wrap_hermes_ssh_cmd
from tg_apply_bot.models import (
    ApplicationResult,
    ApplicationStatus,
    JobProspect,
    ProgressEvent,
    TailoredMaterials,
)

logger = logging.getLogger(__name__)
BROWSER_TOOLSETS = "browser,web,file,terminal,vision"


class HermesBrowserApplicant(BrowserApplicant):
    """Delegates web page reading and job form filling to `hermes chat --oneshot`."""

    def __init__(self, facades_cfg: FacadesConfig, timeout_seconds: int = 600) -> None:
        self._cfg = facades_cfg
        self._ssh_host = facades_cfg.hermes_ssh_host.strip()
        self._ssh_user = facades_cfg.hermes_ssh_user.strip()
        self._hermes_bin = (
            facades_cfg.hermes_bin
            if self._ssh_host
            else (shutil.which(facades_cfg.hermes_bin) or facades_cfg.hermes_bin)
        )
        self._timeout = max(timeout_seconds, facades_cfg.hermes_timeout_seconds)
        self._model_override: str | None = None

    def set_model(self, model: str) -> None:
        """Override the model used for Hermes browser automation."""
        self._model_override = model.strip()

    def _build_cmd(self, session_id: str = "") -> list[str]:
        cmd = [
            self._hermes_bin,
            "chat",
            "--query-file",
            "-",
            "--oneshot",
            "-Q",
            "--no-restore-cwd",
            "--ignore-rules",
            "--yolo",
            "--toolsets",
            BROWSER_TOOLSETS,
        ]
        if session_id:
            cmd.extend(["--resume", session_id])
        effective_model = self._cfg.llm_model if self._model_override is None else self._model_override
        if effective_model:
            cmd.extend(["--model", effective_model])
        if self._cfg.hermes_provider:
            cmd.extend(["--provider", self._cfg.hermes_provider])
        if self._cfg.hermes_base_url.strip():
            cmd.extend(["--base-url", self._cfg.hermes_base_url.strip()])
        if self._cfg.hermes_reasoning:
            cmd.extend(["--reasoning", self._cfg.hermes_reasoning])
        env_vars = {"DISPLAY": self._cfg.hermes_display.strip()} if self._cfg.hermes_display.strip() else None
        return wrap_hermes_ssh_cmd(cmd, self._ssh_host, self._ssh_user, env_vars=env_vars)

    def _ssh_exec_argv(self, remote_shell_cmd: str) -> list[str]:
        remote_argv = (
            ["sudo", "-iu", self._ssh_user, "bash", "-lc", remote_shell_cmd]
            if self._ssh_user
            else ["bash", "-lc", remote_shell_cmd]
        )
        if not self._ssh_host:
            return remote_argv
        return [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=15",
            self._ssh_host,
            shlex.join(remote_argv),
        ]

    async def _run_remote_shell(self, remote_shell_cmd: str, stdin_bytes: bytes = b"") -> bytes:
        proc = await asyncio.create_subprocess_exec(
            *self._ssh_exec_argv(remote_shell_cmd),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(stdin_bytes), timeout=120)
        if proc.returncode != 0:
            err = stderr.decode("utf-8", "replace").strip()
            raise RuntimeError(f"Remote staging command failed ({proc.returncode}): {err[:300]}")
        return stdout

    async def _stage_inputs(
        self, work_dir: Path, materials: TailoredMaterials
    ) -> tuple[str, str, str]:
        """Return (remote_work_dir, remote_cv_pdf, remote_cover_letter_pdf)."""
        if not self._ssh_host:
            return (
                str(work_dir),
                str(materials.cv_pdf_path or ""),
                str(materials.cover_letter_pdf_path or ""),
            )

        remote_dir = f"/tmp/tg_apply_bot/{work_dir.name}"
        await self._run_remote_shell(f"mkdir -p {shlex.quote(remote_dir)}")

        async def _upload(local_path: Path | None, remote_name: str) -> str:
            if local_path is None or not local_path.exists():
                return ""
            dest = f"{remote_dir}/{remote_name}"
            await self._run_remote_shell(
                f"cat > {shlex.quote(dest)}", stdin_bytes=local_path.read_bytes()
            )
            return dest

        remote_cv = await _upload(materials.cv_pdf_path, materials.cv_pdf_path.name if materials.cv_pdf_path else "cv.pdf")
        remote_cl = await _upload(
            materials.cover_letter_pdf_path,
            materials.cover_letter_pdf_path.name if materials.cover_letter_pdf_path else "cover_letter.pdf",
        )
        return remote_dir, remote_cv, remote_cl

    async def _sync_screenshots(self, remote_dir: str, local_dir: Path) -> None:
        if not self._ssh_host:
            return
        tar_bytes = await self._run_remote_shell(
            f"cd {shlex.quote(remote_dir)} && shopt -s nullglob && files=(*.png) && "
            'if [ ${#files[@]} -gt 0 ]; then tar -cf - "${files[@]}"; fi'
        )
        if not tar_bytes:
            return
        proc = await asyncio.create_subprocess_exec(
            "tar",
            "-C",
            str(local_dir),
            "-xf",
            "-",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        _, stderr = await proc.communicate(tar_bytes)
        if proc.returncode != 0:
            logger.warning("Failed to extract synced screenshots: %s", stderr.decode("utf-8", "replace"))

    async def _run_hermes(self, prompt: str, session_id: str = "") -> tuple[dict, str]:
        proc = await asyncio.create_subprocess_exec(
            *self._build_cmd(session_id),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(prompt.encode("utf-8")), timeout=self._timeout
            )
        except TimeoutError as exc:
            proc.kill()
            await proc.communicate()
            raise RuntimeError(f"hermes browser timed out after {self._timeout}s") from exc

        if proc.returncode != 0:
            err = (
                stderr.decode("utf-8", "replace").strip()
                or stdout.decode("utf-8", "replace").strip()
            )
            raise RuntimeError(f"hermes browser exited with {proc.returncode}: {err[:400]}")

        clean_text, new_session_id = extract_hermes_session_id(stdout.decode("utf-8", "replace"))
        return extract_json_object(clean_text), new_session_id or session_id

    async def fetch_page_text(self, url: str) -> str:
        prompt = (
            f"Open {url} using your browser or web tool and extract the full job posting text "
            "(company, role, location, requirements, description). "
            'Return ONLY valid JSON: {"page_text": "..."}.'
        )
        data, _ = await self._run_hermes(prompt)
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
        target = f" on {self._ssh_host}" if self._ssh_host else ""
        if on_progress is not None:
            await on_progress(
                ProgressEvent(
                    status=ApplicationStatus.FILLING,
                    message=f"Delegating browser application to hermes{target} for {job.url}",
                )
            )

        remote_dir, remote_cv, remote_cl = await self._stage_inputs(work_dir, materials)
        candidate_ctx = (
            "Use ONLY these Candidate Details directly (NEVER query browser_vault or claim details are missing): "
            f"Name={candidate.name}, Email={materials.target_email}, Phone={candidate.phone}, "
            f"Location={candidate.location}, WorkAuth={candidate.work_authorization}, "
            f"GitHub={candidate.github}, LinkedIn={candidate.linkedin}, "
            f"CV={remote_cv}, CoverLetter={remote_cl}."
        )
        pause_before_submit = confirm_submit is not None
        submit_rule = (
            "DO NOT click the final Submit button yet. Verify every required field is filled and the "
            "Submit button is enabled/active (not disabled), then save a FULL-PAGE screenshot "
            f"(pass full=True to screenshot tool) to {remote_dir}/preview.png. If Submit is still "
            "disabled because a required field is missing/invalid, fill it from Candidate Details or "
            "return status='NEEDS_INPUT' with that specific missing field instead of AWAITING_SUBMIT."
            if pause_before_submit
            else (
                "Verify every required field is filled, click Submit, wait 3 seconds, and save a "
                f"FULL-PAGE screenshot (full=True) to {remote_dir}/submitted.png."
            )
        )

        prompt = build_browser_apply_prompt(
            job=job,
            candidate=candidate,
            target_email=materials.target_email,
            work_dir_str=remote_dir,
            cv_pdf_str=remote_cv,
            cover_letter_pdf_str=remote_cl,
            submit_rule=submit_rule,
            tool_label="browser tool",
        )

        data, session_id = await self._run_hermes(prompt)
        await self._sync_screenshots(remote_dir, work_dir)
        raw_status = str(data.get("status") or "FAILED").upper()
        message = str(data.get("message") or "")

        async def _resolve_needs_input(
            cur_data: dict, cur_status: str, cur_msg: str, cur_sid: str
        ) -> tuple[dict, str, str, str]:
            for _ in range(4):
                if cur_status != "NEEDS_INPUT" or ask_user is None:
                    break
                questions = cur_data.get("unanswered_questions") or ["Additional input required"]
                answer = await ask_user("\n".join(f"- {q}" for q in questions))
                cur_data, cur_sid = await self._run_hermes(
                    f"User answered: {answer}\n{candidate_ctx}\n"
                    "Fill all known and optional EEO fields (Decline / Prefer not to say) without asking. "
                    f"Continue the login/verification or form filling (re-open {job.url} if the browser closed). "
                    f"{submit_rule} "
                    "Return ONLY valid JSON: "
                    '{"status": "AWAITING_SUBMIT|SUBMITTED|BLOCKED|NEEDS_INPUT|FAILED", '
                    '"message": "...", "unanswered_questions": ["..."]}.',
                    session_id=cur_sid,
                )
                await self._sync_screenshots(remote_dir, work_dir)
                cur_status = str(cur_data.get("status") or "FAILED").upper()
                cur_msg = str(cur_data.get("message") or "")
            return cur_data, cur_status, cur_msg, cur_sid

        data, raw_status, message, session_id = await _resolve_needs_input(
            data, raw_status, message, session_id
        )

        def _latest_preview() -> Path:
            shot = work_dir / "preview.png"
            if shot.exists():
                return shot
            pngs = sorted(work_dir.glob("*.png"))
            return pngs[-1] if pngs else shot

        preview_shot = _latest_preview()
        for _ in range(10):
            if raw_status != "AWAITING_SUBMIT" or confirm_submit is None:
                break
            if on_progress is not None and preview_shot.exists():
                await on_progress(
                    ProgressEvent(
                        status=ApplicationStatus.AWAITING_SUBMIT,
                        message="Form filled by hermes. Ready for submission preview.",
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
                data, session_id = await self._run_hermes(
                    f"Owner reviewed the preview and requested changes before submitting:\n{feedback}\n\n"
                    f"{candidate_ctx}\n"
                    f"Update the form (re-open {job.url} and re-fill if the browser session closed). {submit_rule} "
                    "Return ONLY valid JSON: "
                    '{"status": "AWAITING_SUBMIT|SUBMITTED|BLOCKED|NEEDS_INPUT|FAILED", '
                    '"message": "...", "unanswered_questions": ["..."]}.',
                    session_id=session_id,
                )
                await self._sync_screenshots(remote_dir, work_dir)
                raw_status = str(data.get("status") or "FAILED").upper()
                message = str(data.get("message") or "")
                data, raw_status, message, session_id = await _resolve_needs_input(
                    data, raw_status, message, session_id
                )
                preview_shot = _latest_preview()
                continue

            if not decision:
                raw_status = "CANCELLED"
                message = "Cancelled by owner before submission."
                break

            submit_data, session_id = await self._run_hermes(
                f"Owner confirmed submission.\n{candidate_ctx}\n"
                "Click the final Submit button in the open browser tab "
                f"(or re-open {job.url}, re-fill ALL fields/files from Candidate Details above, and submit if the browser closed), "
                f"wait 3 seconds, save a FULL-PAGE screenshot (full=True) to {remote_dir}/submitted.png. "
                "If clicking Submit triggers an email verification code input, keep it open and return "
                "status='NEEDS_INPUT' with unanswered_questions=['Enter the verification code']. "
                "Otherwise return ONLY valid JSON: "
                '{"status": "SUBMITTED|NEEDS_INPUT|FAILED", "message": "...", "unanswered_questions": ["..."]}.',
                session_id=session_id,
            )
            await self._sync_screenshots(remote_dir, work_dir)
            raw_status = str(submit_data.get("status") or "SUBMITTED").upper()
            message = str(submit_data.get("message") or "Submitted via hermes browser.")

            for _ in range(2):
                if raw_status != "NEEDS_INPUT" or ask_user is None:
                    break
                questions = submit_data.get("unanswered_questions") or ["Enter verification code"]
                answer = await ask_user("\n".join(f"- {q}" for q in questions))
                submit_data, session_id = await self._run_hermes(
                    f"User provided: {answer}\n{candidate_ctx}\n"
                    "Enter this code/answer (and any missing fields from Candidate Details above), "
                    "click Submit, wait 3 seconds, "
                    f"save a FULL-PAGE screenshot (full=True) to {remote_dir}/submitted.png, and return ONLY valid JSON: "
                    '{"status": "SUBMITTED|NEEDS_INPUT|FAILED", "message": "...", "unanswered_questions": ["..."]}.',
                    session_id=session_id,
                )
                await self._sync_screenshots(remote_dir, work_dir)
                raw_status = str(submit_data.get("status") or "SUBMITTED").upper()
                message = str(submit_data.get("message") or "Submitted via hermes browser.")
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
