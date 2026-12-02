"""End-to-end job application orchestration pipeline."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from pathlib import Path

from tg_apply_bot.config import AppConfig
from tg_apply_bot.form_inspector import inspect_application_questions
from tg_apply_bot.facades.base import (
    ApplicationTracker,
    AskUserCallback,
    BrowserApplicant,
    ConfirmSubmitCallback,
    PdfRenderer,
    ProgressCallback,
    TailoringProvider,
)
from tg_apply_bot.models import (
    ApplicationResult,
    ApplicationStatus,
    JobProspect,
    ProgressEvent,
    TailoredMaterials,
)
from tg_apply_bot.usage import update_usage_label


def _slugify(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")[:40] or "Company"


class ApplicationPipeline:
    """Coordinates job parsing, CV/CL tailoring, PDF rendering, browser apply, and tracking."""

    def __init__(
        self,
        cfg: AppConfig,
        llm: TailoringProvider,
        pdf: PdfRenderer,
        browser: BrowserApplicant,
        tracker: ApplicationTracker,
    ) -> None:
        self._cfg = cfg
        self._llm = llm
        self._pdf = pdf
        self._browser = browser
        self._tracker = tracker

    def _load_achievements(self) -> str:
        path = self._cfg.candidate.achievements_path
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def _load_base_cv(self, track: str) -> str:
        cvs = self._cfg.candidate.base_cvs
        path = cvs.get(track) or next(iter(cvs.values()), None)
        if path and path.exists():
            return path.read_text(encoding="utf-8")
        return ""

    async def prepare_materials(
        self,
        raw_text: str,
        url: str | None,
        track: str = "android",
        target_email: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> tuple[JobProspect, TailoredMaterials, Path]:
        async def emit(
            status: ApplicationStatus, msg: str, *, is_debug: bool = False
        ) -> None:
            if on_progress is not None:
                await on_progress(ProgressEvent(status=status, message=msg, is_debug=is_debug))

        if hasattr(self._llm, "on_milestone"):
            self._llm.on_milestone = lambda m: emit(
                ApplicationStatus.PARSING, f"[LLM] {m}", is_debug=True
            )

        try:
            await emit(ApplicationStatus.PARSING, "Fetching & parsing job prospect...")
            page_text = ""
            if url:
                try:
                    page_text = await self._browser.fetch_page_text(url)
                except Exception as exc:
                    page_text = f"(Failed to fetch page text: {exc})"

            job = await self._llm.parse_job(raw_text, page_text, url, default_track=track)
            job.track = track
            update_usage_label(f"{job.company} — {job.role}")

            form_questions = []
            if url:
                try:
                    form_questions = await asyncio.wait_for(
                        inspect_application_questions(url), timeout=25.0
                    )
                except Exception:
                    form_questions = []

            await emit(
                ApplicationStatus.TAILORING,
                f"Tailoring CV & Cover Letter for {job.company} — {job.role} ({track})...",
            )
            achievements = self._load_achievements()
            base_cv = self._load_base_cv(track)
            extra_kwargs = (
                {
                    "questions": [
                        {
                            "label": q.label,
                            "field_type": q.field_type,
                            "max_length": q.max_length,
                        }
                        for q in form_questions
                    ]
                }
                if form_questions
                else {}
            )
            materials = await self._llm.tailor_documents(
                job=job,
                candidate=self._cfg.candidate,
                achievements=achievements,
                base_cv=base_cv,
                target_email=target_email,
                **extra_kwargs,
            )
        finally:
            if hasattr(self._llm, "on_milestone"):
                self._llm.on_milestone = None

        company_slug = _slugify(job.company)
        track_title = track.capitalize()
        work_dir = self._cfg.candidate.output_dir / f"{company_slug}_{job.job_id}"
        work_dir.mkdir(parents=True, exist_ok=True)

        cv_pdf = work_dir / f"CV_{track_title}_{company_slug}.pdf"
        cl_pdf = work_dir / f"CoverLetter_{track_title}_{company_slug}.pdf"

        await emit(ApplicationStatus.RENDERING, "Rendering tailored PDFs (phone stripped from CV)...")
        forbidden = [self._cfg.candidate.phone] if self._cfg.candidate.phone else []
        materials.cv_pdf_path = await self._pdf.render_pdf(
            materials.cv_markdown, cv_pdf, "cv", forbidden_strings=forbidden
        )
        if on_progress is not None and materials.cv_pdf_path:
            await on_progress(
                ProgressEvent(
                    status=ApplicationStatus.RENDERING,
                    message="Tailored CV PDF ready for review.",
                    document_path=materials.cv_pdf_path,
                )
            )
        if materials.cover_letter_markdown.strip():
            materials.cover_letter_pdf_path = await self._pdf.render_pdf(
                materials.cover_letter_markdown, cl_pdf, "cover_letter", forbidden_strings=forbidden
            )
            if on_progress is not None and materials.cover_letter_pdf_path:
                await on_progress(
                    ProgressEvent(
                        status=ApplicationStatus.RENDERING,
                        message="Tailored Cover Letter PDF ready for review.",
                        document_path=materials.cover_letter_pdf_path,
                    )
                )

        return job, materials, work_dir

    async def prepare_kit_only(
        self,
        raw_text: str,
        url: str | None,
        track: str = "android",
        target_email: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> ApplicationResult:
        """Prepare tailored CV, cover letter, and draft answers without browser submit."""
        job, materials, _work_dir = await self.prepare_materials(
            raw_text=raw_text,
            url=url,
            track=track,
            target_email=target_email,
            on_progress=on_progress,
        )
        return ApplicationResult(
            job=job,
            status=ApplicationStatus.KIT_READY,
            target_email=materials.target_email,
            cv_pdf_path=materials.cv_pdf_path,
            cover_letter_pdf_path=materials.cover_letter_pdf_path,
            question_drafts=materials.question_drafts,
            message="Application kit ready (CV, Cover Letter, and prose question drafts).",
        )

    async def run(
        self,
        raw_text: str,
        url: str | None,
        track: str = "android",
        target_email: str | None = None,
        dry_run: bool = False,
        on_progress: ProgressCallback | None = None,
        ask_user: AskUserCallback | None = None,
        confirm_submit: ConfirmSubmitCallback | None = None,
        on_materials_ready: Callable[[JobProspect, TailoredMaterials], None] | None = None,
    ) -> ApplicationResult:
        job, materials, work_dir = await self.prepare_materials(
            raw_text=raw_text,
            url=url,
            track=track,
            target_email=target_email,
            on_progress=on_progress,
        )
        if on_materials_ready is not None:
            on_materials_ready(job, materials)

        if dry_run or not job.url:
            status = ApplicationStatus.AWAITING_SUBMIT if not dry_run else ApplicationStatus.PENDING
            return ApplicationResult(
                job=job,
                status=status,
                target_email=materials.target_email,
                cv_pdf_path=materials.cv_pdf_path,
                cover_letter_pdf_path=materials.cover_letter_pdf_path,
                message="Tailored CV & Cover Letter generated (dry-run / no URL).",
            )

        return await self.apply_prepared_materials(
            job=job,
            materials=materials,
            work_dir=work_dir,
            on_progress=on_progress,
            ask_user=ask_user,
            confirm_submit=confirm_submit,
        )

    async def apply_prepared_materials(
        self,
        job: JobProspect,
        materials: TailoredMaterials,
        work_dir: Path,
        on_progress: ProgressCallback | None = None,
        ask_user: AskUserCallback | None = None,
        confirm_submit: ConfirmSubmitCallback | None = None,
    ) -> ApplicationResult:
        """Run browser application and tracker update using already-generated materials."""
        result = await self._browser.apply_to_job(
            job=job,
            materials=materials,
            candidate=self._cfg.candidate,
            tailoring_provider=self._llm,
            achievements=self._load_achievements(),
            work_dir=work_dir,
            on_progress=on_progress,
            ask_user=ask_user,
            confirm_submit=confirm_submit,
        )

        if result.status in {
            ApplicationStatus.SUBMITTED,
            ApplicationStatus.BLOCKED,
            ApplicationStatus.AWAITING_SUBMIT,
        }:
            self._tracker.record_application(job, materials, result.status.value)

        return result
