"""Playwright / CDP browser automation facade with video & GIF capture."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from playwright.async_api import Page, async_playwright

from tg_apply_bot.config import CandidateConfig, FacadesConfig
from tg_apply_bot.facades.base import (
    AskUserCallback,
    BrowserApplicant,
    ConfirmSubmitCallback,
    ProgressCallback,
    TailoringProvider,
)
from tg_apply_bot.models import (
    ApplicationResult,
    ApplicationStatus,
    FormFieldDescriptor,
    JobProspect,
    ProgressEvent,
    TailoredMaterials,
)

_EXTRACT_FIELDS_JS = """
() => {
  const fields = [];
  const els = document.querySelectorAll('input, textarea, select');
  let idx = 0;
  for (const el of els) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden' || el.type === 'hidden') {
      continue;
    }
    idx += 1;
    const id = el.id || '';
    const name = el.name || '';
    let label = el.getAttribute('aria-label') || '';
    if (!label && id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(id)}"]`);
      if (lbl) label = lbl.innerText.trim();
    }
    if (!label) {
      const parentLabel = el.closest('label');
      if (parentLabel) label = parentLabel.innerText.trim();
    }
    let selector = '';
    if (id) selector = `#${CSS.escape(id)}`;
    else if (name) selector = `${el.tagName.toLowerCase()}[name="${CSS.escape(name)}"]`;
    else {
      el.setAttribute('data-tg-apply-idx', String(idx));
      selector = `[data-tg-apply-idx="${idx}"]`;
    }
    const options = el.tagName === 'SELECT'
      ? Array.from(el.options).map(o => o.text.trim()).filter(Boolean)
      : [];
    fields.push({
      field_id: id || name || `field_${idx}`,
      selector,
      tag: el.tagName.toLowerCase(),
      input_type: (el.type || 'text').toLowerCase(),
      name,
      label: label.slice(0, 200),
      placeholder: (el.placeholder || '').slice(0, 120),
      required: Boolean(el.required || el.getAttribute('aria-required') === 'true'),
      options: options.slice(0, 30),
    });
  }
  return fields;
}
"""


async def convert_video_to_gif(
    video_path: Path, gif_path: Path, fps: int = 6, width: int = 960
) -> Path | None:
    """Convert Playwright .webm recording to a lightweight Telegram GIF using ffmpeg."""
    if not video_path.exists() or shutil.which("ffmpeg") is None:
        return None
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps={fps},scale={width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse",
        "-loop",
        "0",
        str(gif_path),
    ]
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
    )
    await proc.communicate()
    return gif_path if proc.returncode == 0 and gif_path.exists() else None


class PlaywrightBrowserApplicant(BrowserApplicant):
    """Automates job page inspection, form filling, and video/GIF recording via Playwright."""

    def __init__(self, facades_cfg: FacadesConfig) -> None:
        self._cfg = facades_cfg

    async def _open_browser(self, p):
        if self._cfg.browser_driver == "cdp" and self._cfg.cdp_url:
            return await p.chromium.connect_over_cdp(self._cfg.cdp_url), False
        return await p.chromium.launch(headless=self._cfg.headless), True

    async def fetch_page_text(self, url: str) -> str:
        async with async_playwright() as p:
            browser, should_close = await self._open_browser(p)
            context = await browser.new_context()
            try:
                page = await context.new_page()
                await page.goto(url, wait_until="domcontentloaded", timeout=30000)
                await page.wait_for_timeout(1500)
                return await page.inner_text("body")
            finally:
                await context.close()
                if should_close:
                    await browser.close()

    async def _detect_captcha_or_gate(self, page: Page) -> str | None:
        html = (await page.content()).lower()
        for marker in ("recaptcha", "hcaptcha", "cf-turnstile", "verify you are human"):
            if marker in html:
                return f"Detected anti-bot/CAPTCHA gate ({marker}). Manual completion required."
        return None

    async def _maybe_click_apply_cta(self, page: Page) -> None:
        for text in ("Apply for this job", "Apply now", "Apply for this position", "Apply"):
            btn = page.get_by_role("button", name=text)
            if await btn.count() > 0:
                await btn.first.click()
                await page.wait_for_timeout(1200)
                return
            link = page.get_by_role("link", name=text)
            if await link.count() > 0:
                await link.first.click()
                await page.wait_for_timeout(1200)
                return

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
        video_dir = work_dir / "video"
        video_dir.mkdir(parents=True, exist_ok=True)

        async def emit(status: ApplicationStatus, msg: str, page: Page | None = None, name: str = "step.png") -> Path | None:
            shot_path: Path | None = None
            if page is not None:
                shot_path = work_dir / name
                await page.screenshot(path=str(shot_path), full_page=False)
            if on_progress is not None:
                await on_progress(ProgressEvent(status=status, message=msg, screenshot_path=shot_path))
            return shot_path

        final_status = ApplicationStatus.FAILED
        final_message = ""
        final_shot: Path | None = None
        recorded_video: Path | None = None

        async with async_playwright() as p:
            browser, should_close = await self._open_browser(p)
            ctx_kwargs = {"viewport": {"width": 1280, "height": 860}}
            if self._cfg.record_video:
                ctx_kwargs["record_video_dir"] = str(video_dir)
                ctx_kwargs["record_video_size"] = {"width": 1280, "height": 860}
            context = await browser.new_context(**ctx_kwargs)

            try:
                page = await context.new_page()
                await emit(ApplicationStatus.FILLING, f"Opening {job.url}")
                await page.goto(job.url, wait_until="domcontentloaded", timeout=30000)
                await page.wait_for_timeout(1500)

                if gate_msg := await self._detect_captcha_or_gate(page):
                    final_shot = await emit(ApplicationStatus.BLOCKED, gate_msg, page, "blocked.png")
                    final_status = ApplicationStatus.BLOCKED
                    final_message = gate_msg
                else:
                    await self._maybe_click_apply_cta(page)
                    raw_fields = await page.evaluate(_EXTRACT_FIELDS_JS)
                    fields = [FormFieldDescriptor.model_validate(f) for f in raw_fields]
                    await emit(
                        ApplicationStatus.FILLING,
                        f"Found {len(fields)} form fields. Planning values...",
                        page,
                        "form_detected.png",
                    )

                    plan = await tailoring_provider.plan_form_actions(
                        job=job,
                        candidate=candidate,
                        target_email=materials.target_email,
                        fields=fields,
                        achievements=achievements,
                    )

                    for act in plan.actions:
                        if act.action == "skip":
                            continue
                        loc = page.locator(act.selector).first
                        if await loc.count() == 0:
                            continue
                        if act.action == "fill":
                            await loc.fill(act.value)
                        elif act.action == "select":
                            await loc.select_option(label=act.value)
                        elif act.action == "check":
                            await loc.check()
                        elif act.action == "upload_cv" and materials.cv_pdf_path:
                            await loc.set_input_files(str(materials.cv_pdf_path))
                        elif act.action == "upload_cl" and materials.cover_letter_pdf_path:
                            await loc.set_input_files(str(materials.cover_letter_pdf_path))

                    if plan.unanswered_questions and ask_user is not None:
                        q_text = "\n".join(f"- {q}" for q in plan.unanswered_questions)
                        await emit(
                            ApplicationStatus.NEEDS_INPUT,
                            f"Need your input for:\n{q_text}",
                            page,
                            "needs_input.png",
                        )
                        _ = await ask_user(
                            f"Some form questions need your review:\n{q_text}\n\n"
                            "Reply with notes or 'continue' to proceed."
                        )

                    for _ in range(10):
                        final_shot = await emit(
                            ApplicationStatus.AWAITING_SUBMIT,
                            "Form filled. Ready for submission preview.",
                            page,
                            "preview.png",
                        )

                        decision: bool | str = True
                        if confirm_submit is not None:
                            decision = await confirm_submit(final_shot, None)

                        if isinstance(decision, str) and decision.strip():
                            feedback = decision.strip()
                            await emit(
                                ApplicationStatus.FILLING,
                                f"Applying suggestions: {feedback[:120]}",
                            )
                            raw_fields = await page.evaluate(_EXTRACT_FIELDS_JS)
                            fields = [FormFieldDescriptor.model_validate(f) for f in raw_fields]
                            plan = await tailoring_provider.plan_form_actions(
                                job=job,
                                candidate=candidate,
                                target_email=materials.target_email,
                                fields=fields,
                                achievements=f"{achievements}\n\nOWNER REVISION REQUEST (apply these changes):\n{feedback}",
                            )
                            for act in plan.actions:
                                if act.action == "skip":
                                    continue
                                loc = page.locator(act.selector).first
                                if await loc.count() == 0:
                                    continue
                                if act.action == "fill":
                                    await loc.fill(act.value)
                                elif act.action == "select":
                                    await loc.select_option(label=act.value)
                                elif act.action == "check":
                                    await loc.check()
                                elif act.action == "upload_cv" and materials.cv_pdf_path:
                                    await loc.set_input_files(str(materials.cv_pdf_path))
                                elif act.action == "upload_cl" and materials.cover_letter_pdf_path:
                                    await loc.set_input_files(str(materials.cover_letter_pdf_path))
                            continue

                        if not decision:
                            final_status = ApplicationStatus.CANCELLED
                            final_message = "Cancelled by owner before submission."
                        elif plan.submit_selector:
                            submit_btn = page.locator(plan.submit_selector).first
                            if await submit_btn.count() > 0:
                                await submit_btn.click()
                                await page.wait_for_timeout(3000)
                                final_shot = await emit(
                                    ApplicationStatus.SUBMITTED,
                                    "Application submitted!",
                                    page,
                                    "submitted.png",
                                )
                                final_status = ApplicationStatus.SUBMITTED
                                final_message = "Application submitted via browser."
                            else:
                                final_status = ApplicationStatus.AWAITING_SUBMIT
                                final_message = "Submit button selector not found; left ready for manual submit."
                        else:
                            final_status = ApplicationStatus.AWAITING_SUBMIT
                            final_message = "No submit button identified; form filled and saved."
                        break

                video_obj = page.video
                await context.close()
                if video_obj is not None:
                    recorded_video = Path(await video_obj.path())
            except Exception as exc:
                final_status = ApplicationStatus.FAILED
                final_message = f"Browser automation error: {exc}"
                await context.close()
            finally:
                if should_close:
                    await browser.close()

        gif_path: Path | None = None
        if recorded_video and recorded_video.exists():
            gif_path = await convert_video_to_gif(
                recorded_video,
                work_dir / "application.gif",
                fps=self._cfg.gif_fps,
                width=self._cfg.gif_width,
            )

        return ApplicationResult(
            job=job,
            status=final_status,
            target_email=materials.target_email,
            cv_pdf_path=materials.cv_pdf_path,
            cover_letter_pdf_path=materials.cover_letter_pdf_path,
            video_path=recorded_video,
            gif_path=gif_path,
            final_screenshot_path=final_shot,
            message=final_message,
        )
