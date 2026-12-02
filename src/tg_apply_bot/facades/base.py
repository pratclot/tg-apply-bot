"""Abstract interfaces and shared prompt builders for tg_apply_bot facades."""

from __future__ import annotations

import json
import random
import re
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Literal

from tg_apply_bot.config import CandidateConfig
from tg_apply_bot.models import (
    ApplicationResult,
    DiscoveredJobCandidate,
    FormActionPlan,
    FormFieldDescriptor,
    JobMatchScore,
    JobProspect,
    ProgressEvent,
    TailoredMaterials,
)

ProgressCallback = Callable[[ProgressEvent], Awaitable[None]]
AskUserCallback = Callable[[str], Awaitable[str]]
ConfirmSubmitCallback = Callable[[Path | None, Path | None], Awaitable[bool | str]]


def build_target_email(template: str, company: str) -> str:
    """Generate a company-specific plus-addressed email from template."""
    slug = re.sub(r"[^a-z0-9]", "", company.lower())[:20] or "job"
    rand = f"{random.randint(10, 99)}"
    return template.format(slug=slug, rand=rand)


_EMAIL_HEADER_LINE_RE = re.compile(
    r"(?im)^(\s*(?:[-*]\s*)?(?:\*\*)?email(?:\*\*)?:\s*(?:\*\*)?\s*)([^\s|,;<>()\[\]]+@[^\s|,;<>()\[\]]+)"
)
_EMAIL_ADDR_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def enforce_target_email(
    markdown: str,
    target_email: str,
    candidate: CandidateConfig | None = None,
    *,
    replace_header_emails: bool = True,
) -> str:
    """Replace any base/alias/header email in generated markdown with target_email."""
    cleaned_email = target_email.strip()
    if not markdown or not cleaned_email:
        return markdown

    updated = _EMAIL_HEADER_LINE_RE.sub(lambda m: f"{m.group(1)}{cleaned_email}", markdown)

    if candidate is not None:
        aliases = {a.strip().lower() for a in candidate.email_aliases if a.strip()}
        tmpl = (candidate.email_template or "").strip()
        tmpl_pattern: re.Pattern[str] | None = None
        if "@" in tmpl:
            local_part, domain = tmpl.split("@", 1)
            local_prefix = local_part.split("{", 1)[0]
            if local_prefix and domain:
                base_local = local_prefix[:-1] if local_prefix.endswith("+") else local_prefix
                tmpl_pattern = re.compile(
                    rf"(?:{re.escape(local_prefix)}[^\s|,;<>()\[\]]*|{re.escape(base_local)})@{re.escape(domain)}",
                    re.IGNORECASE,
                )
        if tmpl_pattern is not None:
            updated = tmpl_pattern.sub(cleaned_email, updated)
        if aliases:
            updated = _EMAIL_ADDR_RE.sub(
                lambda m: cleaned_email if m.group(0).lower() in aliases else m.group(0),
                updated,
            )

    if replace_header_emails:
        lines = updated.splitlines(keepends=True)
        head = "".join(lines[:12])
        tail = "".join(lines[12:])
        head = _EMAIL_ADDR_RE.sub(cleaned_email, head)
        updated = head + tail

    return updated


def build_parse_job_prompt(raw_text: str, page_text: str, url: str | None) -> str:
    return (
        "Extract structured job details from the following job posting. "
        "Return ONLY valid JSON with keys: company, role, location, track, salary_band, description.\n"
        "`track` must be one of: android, backend, platform.\n"
        "`salary_band` should be the posted salary range (e.g. '€50,000–€80,000') or empty string if not stated.\n\n"
        f"URL: {url or 'N/A'}\n"
        f"Group Message Text:\n{raw_text[:1500]}\n\n"
        f"Fetched Page Text:\n{page_text[:8000]}"
    )


def _format_question_spec(item: dict | str) -> str:
    if isinstance(item, str):
        return f"- {item.strip()}"
    label = str(item.get("label") or "").strip()
    max_len = item.get("max_length")
    ftype = str(item.get("field_type") or "").lower()
    if max_len:
        return f"- {label} [SINGLE-LINE INPUT, STRICT MAX {max_len} CHARS]"
    if ftype == "textarea":
        return f"- {label} [MULTI-LINE TEXTAREA, 2-4 concise sentences]"
    return f"- {label}"


def build_tailor_prompt(
    job: JobProspect,
    candidate: CandidateConfig,
    achievements: str,
    base_cv: str,
    target_email: str,
    questions: list[dict | str] | None = None,
) -> str:
    q_list = [
        item
        for item in (questions or [])
        if (item.strip() if isinstance(item, str) else str(item.get("label") or "").strip())
    ]
    questions_rule = (
        "5. Return ONLY valid JSON with keys: cv_markdown, cover_letter_markdown, tailoring_notes, "
        "question_drafts.\n"
        "   - `question_drafts` MUST be a list of objects `{\"question\": \"...\", \"draft_answer\": \"...\"}` "
        "covering EVERY question in REQUIRED APPLICATION QUESTIONS below.\n"
        "   - Copy each `question` string verbatim (without the `[...]` bracket hint).\n"
        "   - Respect each field's character limit strictly: for `STRICT MAX N CHARS`, write a crisp, "
        "ready-to-paste 1-2 sentence or compact list answer strictly <= N characters.\n"
        "   - NEVER use bracketed placeholders like `[CONFIRM ...]` or `[X]`. Derive honest, concrete "
        "estimates from Candidate Achievements and Base CV (never invent companies or roles).\n"
        "   - Answer ONLY what each question asks: do NOT mention EU Blue Card, visa, or location unless "
        "the question asks about work authorization or location.\n\n"
        if q_list
        else "5. Return ONLY valid JSON with keys: cv_markdown, cover_letter_markdown, tailoring_notes.\n\n"
    )
    questions_section = (
        "REQUIRED APPLICATION QUESTIONS:\n"
        + "\n".join(_format_question_spec(q) for q in q_list)
        + "\n\n"
        if q_list
        else ""
    )
    return (
        "You are an expert technical career writer. Tailor the candidate's CV and write a concise, "
        "authentic cover letter for this specific job.\n\n"
        "STRICT RULES:\n"
        "1. NEVER include the candidate's phone number anywhere in the CV or Cover Letter.\n"
        f"2. Use this exact email in the CV and Cover Letter header: {target_email}\n"
        "3. Base EVERY claim strictly on the provided Candidate Achievements and Base CV. Never invent experience.\n"
        "4. Write work authorization verbatim (e.g. \"EU Blue Card\"); never mask or redact it as \"***\".\n"
        "4. Formatting for readability (avoid walls of text):\n"
        "   - For `cv_markdown`: use clean headings (`# Name`, `## Summary`, `## Technical Skills`, "
        "`## Professional Experience`, `### Role | Company (Location | Dates)`), concise scannable bullets "
        "(1-2 lines each), and clean line breaks in the header.\n"
        "   - For `cover_letter_markdown`: format as a clean business letter with blank lines between "
        "every paragraph (header/contact, greeting, 3-4 short focused paragraphs with optional 2-3 bullets, "
        "closing, and signature on separate lines).\n"
        f"{questions_rule}"
        f"TARGET JOB:\nCompany: {job.company}\nRole: {job.role}\nLocation: {job.location}\n"
        f"Description:\n{job.description[:6000]}\n\n"
        f"{questions_section}"
        f"CANDIDATE PROFILE:\nName: {candidate.name}\nLocation: {candidate.location}\n"
        f"Work Authorization: {candidate.work_authorization}\nGitHub: {candidate.github}\n"
        f"LinkedIn: {candidate.linkedin}\n\n"
        f"BASE CV:\n{base_cv[:8000]}\n\n"
        f"CANDIDATE ACHIEVEMENTS:\n{achievements[:50000]}"
    )


def build_form_plan_prompt(
    job: JobProspect,
    candidate: CandidateConfig,
    target_email: str,
    fields: list[FormFieldDescriptor],
    achievements: str,
    feedback: str = "",
) -> str:
    fields_json = json.dumps([f.model_dump() for f in fields], indent=2)
    feedback_section = (
        f"\nOWNER REVISION REQUEST (apply these changes):\n{feedback.strip()}\n"
        if feedback.strip()
        else ""
    )
    return (
        "Map the candidate's data to the extracted web application form fields.\n"
        "Return ONLY valid JSON matching schema:\n"
        '{"actions": [{"selector": "...", "action": "fill|select|check|upload_cv|upload_cl|skip", '
        '"value": "...", "reason": "..."}], "unanswered_questions": ["..."], "submit_selector": "..."}\n\n'
        "RULES:\n"
        f"- Email: {target_email}\n"
        f"- Full Name: {candidate.name}\n"
        f"- Phone (allowed ONLY in form fields): {candidate.phone}\n"
        f"- Location: {candidate.location}\n"
        f"- Work Authorization: {candidate.work_authorization}\n"
        f"- Salary Expectation (default): {candidate.salary_expectation}\n"
        f"- Posted Salary Band: {job.salary_band or 'Not specified'}\n"
        "- Salary rule: If the job posting or form specifies a salary band and the default expectation "
        "exceeds the top of that band, use the top of the posted band (e.g. 80000 for 50–80k) instead; "
        "for range dropdowns, pick the highest option within the posted band.\n"
        f"- GitHub: {candidate.github}\n"
        f"- LinkedIn: {candidate.linkedin}\n"
        "- For resume/CV file input use action='upload_cv'. For cover letter file input use action='upload_cl'.\n"
        "- If a required custom question cannot be answered confidently from achievements, add the question "
        "text to unanswered_questions and set action='skip'.\n"
        f"{feedback_section}\n"
        f"JOB: {job.company} - {job.role}\n"
        f"ACHIEVEMENTS SUMMARY:\n{achievements[:4000]}\n\n"
        f"FORM FIELDS:\n{fields_json[:8000]}"
    )


def build_score_job_prompt(
    job: DiscoveredJobCandidate,
    candidate: CandidateConfig,
    achievements: str,
) -> str:
    return (
        "Evaluate how well this job matches the candidate's profile and target roles.\n"
        "Return ONLY valid JSON with keys: score (integer 0-100), track (android|backend|platform), "
        "reason (concise 1-2 sentence explanation).\n\n"
        "SCORING RUBRIC:\n"
        "- 80-100: Strong match for Senior/Mid-Senior Android/Kotlin, Backend (Kotlin/Spring/Node/NestJS/Go), "
        "or Platform/DevOps/SRE (AWS/K8s/Terraform/CI/CD) in Berlin, Germany, or Remote EU.\n"
        "- 50-79: Partial match (adjacent stack, unclear location/seniority, or general SWE).\n"
        "- 0-49: Poor match (wrong stack e.g. pure frontend/iOS/C++ embedded, requires non-EU location, "
        "junior/intern, or non-engineering).\n\n"
        f"CANDIDATE:\nLocation: {candidate.location}\n"
        f"Work Authorization: {candidate.work_authorization}\n"
        f"Salary Expectation: {candidate.salary_expectation}\n"
        f"ACHIEVEMENTS SUMMARY:\n{achievements[:4000]}\n\n"
        f"JOB:\nCompany: {job.company}\nTitle: {job.title}\nLocation: {job.location}\n"
        f"Remote: {job.remote}\nSource: {job.source}\n"
        f"Description:\n{job.description[:2500]}"
    )


class TailoringProvider(ABC):
    """Facade for LLM-powered job parsing, CV/CL tailoring, and form mapping."""

    async def score_job(
        self,
        job: DiscoveredJobCandidate,
        candidate: CandidateConfig,
        achievements: str,
    ) -> JobMatchScore:
        """Optional LLM job-fit scoring; subclasses may override."""
        raise NotImplementedError("score_job not implemented for this provider")

    @abstractmethod
    async def parse_job(
        self, raw_text: str, page_text: str, url: str | None, default_track: str = "android"
    ) -> JobProspect:
        ...

    @abstractmethod
    async def tailor_documents(
        self,
        job: JobProspect,
        candidate: CandidateConfig,
        achievements: str,
        base_cv: str,
        target_email: str | None = None,
        questions: list[dict | str] | None = None,
    ) -> TailoredMaterials:
        ...

    @abstractmethod
    async def plan_form_actions(
        self,
        job: JobProspect,
        candidate: CandidateConfig,
        target_email: str,
        fields: list[FormFieldDescriptor],
        achievements: str,
    ) -> FormActionPlan:
        ...


class PdfRenderer(ABC):
    """Facade for rendering Markdown documents into PDFs."""

    @abstractmethod
    async def render_pdf(
        self,
        markdown_text: str,
        output_path: Path,
        doc_type: Literal["cv", "cover_letter"],
        forbidden_strings: list[str] | None = None,
    ) -> Path:
        ...


class BrowserApplicant(ABC):
    """Facade for fetching job pages and automating application form submission."""

    @abstractmethod
    async def fetch_page_text(self, url: str) -> str:
        ...

    @abstractmethod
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
        ...


class ApplicationTracker(ABC):
    """Facade for persisting job application records."""

    @abstractmethod
    def record_application(
        self,
        job: JobProspect,
        materials: TailoredMaterials,
        status: str,
    ) -> None:
        ...


def build_browser_apply_prompt(
    *,
    job: JobProspect,
    candidate: CandidateConfig,
    target_email: str,
    work_dir_str: str,
    cv_pdf_str: str,
    cover_letter_pdf_str: str,
    submit_rule: str,
    tool_label: str = "browser tool",
) -> str:
    """Shared prompt for AI browser-automation facades (`hermes` and `agy`)."""
    aliases = ", ".join(candidate.email_aliases) if candidate.email_aliases else "None"
    return (
        f"Apply for the job at {job.url} using your {tool_label}.\n"
        f"Save any step screenshots (PNG) inside {work_dir_str}.\n\n"
        "CANDIDATE DETAILS FOR FORM FIELDS:\n"
        f"- Full Name: {candidate.name}\n"
        f"- Email: {target_email}\n"
        f"- Email aliases (use for join.com / JOIN, or if '+' email is rejected): {aliases}\n"
        f"- Phone: {candidate.phone}\n"
        f"- Location: {candidate.location}\n"
        f"- Work Authorization: {candidate.work_authorization}\n"
        f"- Salary Expectation (default): {candidate.salary_expectation}\n"
        f"- Posted Salary Band: {job.salary_band or 'Not specified'}\n"
        f"- GitHub: {candidate.github}\n"
        f"- LinkedIn: {candidate.linkedin}\n"
        f"- CV PDF to upload: {cv_pdf_str}\n"
        f"- Cover Letter PDF to upload: {cover_letter_pdf_str}\n\n"
        "RULES:\n"
        "- Aggregator rule: NEVER fill or submit an application form hosted directly on a job "
        "aggregator (such as arbeitnow.com, remotive.com, jobicy.com, himalayas.app, "
        "berlinstartupjobs.com, welcometothejungle.com, indeed, glassdoor, stepstone, xing, "
        "or non-Easy-Apply linkedin.com). You MUST "
        "locate and follow the original employer / ATS application link (company career page, "
        "Greenhouse, Lever, Ashby, Personio, Workable, JOIN, etc.). Exception: join.com (JOIN) "
        "and LinkedIn Easy Apply on linkedin.com are allowed. If the aggregator page has no external/original "
        "application link (only an aggregator-hosted form), or only leads to another job aggregator, "
        "STOP immediately and return "
        "status='FAILED' with message='Aggregator-only listing with no original employer "
        "application link.'\n"
        "- Salary rule: If the job posting or form displays a salary band and the candidate's "
        "default expectation exceeds the top of that band, enter the top of the posted band "
        f"instead of {candidate.salary_expectation}; for range dropdowns, select the highest "
        "option within the posted band.\n"
        "- Email verification / login code rule: If the application opens on join.com (JOIN) or "
        "asks for an email + verification/magic code (NOT a CAPTCHA or password-only login), "
        "enter the candidate's JOIN alias email (preferring the first address in Email aliases if "
        "Email contains '+') and submit the email so the verification code is sent, then return "
        "status='NEEDS_INPUT' with unanswered_questions=['Enter the verification code sent to <email>']. "
        "Keep the session ready to receive the code.\n"
        "- If a CAPTCHA, anti-bot challenge, or password/OAuth-only wall with no email-code option "
        "blocks you, STOP immediately and return status='BLOCKED'. Never bypass CAPTCHAs.\n"
        "- Pre-filled & default fields rule: NEVER query browser_vault or claim personal details are "
        "missing — ALWAYS use the CANDIDATE DETAILS FOR FORM FIELDS provided above directly. "
        "NEVER put Name, Email, Phone, Location/Country, "
        "Work Authorization / Visa Sponsorship, Salary, GitHub, LinkedIn, Resume/CV PDF, "
        "Cover Letter PDF, or optional fields (preferred name, accessibility, EEO/gender/ethnicity/veteran) "
        "into unanswered_questions — you already have all of them above. Fill all known fields "
        "(use Germany for Country/residence, 'No' for visa sponsorship since EU Blue Card requires "
        "none in Germany, 'Decline' / 'Prefer not to say' for optional EEO fields, and attach the "
        "provided CV/Cover Letter PDFs without asking for confirmation).\n"
        "- Only return status='NEEDS_INPUT' for genuinely unknown REQUIRED custom questions that "
        "cannot be inferred from Candidate Details (for example: prior employment at the company, "
        "non-compete/employment restrictions, or country-specific work eligibility outside Germany). "
        "Keep unanswered_questions concise and human-readable; NEVER include local/tmp file paths.\n"
        f"- {submit_rule}\n\n"
        "Return ONLY valid JSON:\n"
        '{"status": "AWAITING_SUBMIT|SUBMITTED|BLOCKED|NEEDS_INPUT|FAILED", '
        '"message": "...", "unanswered_questions": ["..."]}'
    )
