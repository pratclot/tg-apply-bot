"""Domain models for job prospects, tailored materials, form actions, and status."""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class ApplicationStatus(str, Enum):
    PENDING = "Pending"
    PARSING = "Parsing Job"
    TAILORING = "Tailoring CV & Cover Letter"
    RENDERING = "Rendering PDFs"
    FILLING = "Filling Application Form"
    NEEDS_INPUT = "Needs User Input"
    AWAITING_SUBMIT = "Awaiting Submit Confirmation"
    BLOCKED = "Blocked (CAPTCHA / Gate)"
    KIT_READY = "Kit Ready"
    SUBMITTED = "Submitted"
    FAILED = "Failed"
    CANCELLED = "Cancelled"


class JobProspect(BaseModel):
    job_id: str
    url: str | None = None
    raw_text: str = ""
    company: str = "Unknown"
    role: str = "Software Engineer"
    location: str = ""
    track: str = "android"
    salary_band: str = ""
    description: str = ""


class FormQuestionDraft(BaseModel):
    """A required open-ended prose question from an application form and its draft answer."""

    question: str
    draft_answer: str = ""


class TailoredMaterials(BaseModel):
    target_email: str
    cv_markdown: str
    cover_letter_markdown: str
    cv_pdf_path: Path | None = None
    cover_letter_pdf_path: Path | None = None
    tailoring_notes: str = ""
    question_drafts: list[FormQuestionDraft] = Field(default_factory=list)


class FormFieldDescriptor(BaseModel):
    """Describes an interactive form field extracted from the job page DOM."""

    field_id: str
    selector: str
    tag: str
    input_type: str = "text"
    name: str = ""
    label: str = ""
    placeholder: str = ""
    required: bool = False
    options: list[str] = Field(default_factory=list)


class FormAction(BaseModel):
    """Action planned by LLM for a specific form field."""

    selector: str
    action: Literal["fill", "select", "check", "upload_cv", "upload_cl", "skip"]
    value: str = ""
    reason: str = ""


class FormActionPlan(BaseModel):
    actions: list[FormAction] = Field(default_factory=list)
    unanswered_questions: list[str] = Field(default_factory=list)
    submit_selector: str = ""


class ProgressEvent(BaseModel):
    status: ApplicationStatus
    message: str
    screenshot_path: Path | None = None
    animation_path: Path | None = None
    document_path: Path | None = None
    is_debug: bool = False


class ApplicationResult(BaseModel):
    job: JobProspect
    status: ApplicationStatus
    target_email: str = ""
    cv_pdf_path: Path | None = None
    cover_letter_pdf_path: Path | None = None
    video_path: Path | None = None
    gif_path: Path | None = None
    final_screenshot_path: Path | None = None
    message: str = ""
    question_drafts: list[FormQuestionDraft] = Field(default_factory=list)


class DiscoveredJobCandidate(BaseModel):
    """Raw job listing fetched from an external board or API before scoring."""

    job_key: str
    source: str
    external_id: str
    url: str
    company: str
    title: str
    location: str = ""
    description: str = ""
    remote: bool = False


class JobMatchScore(BaseModel):
    """Relevance score and recommended track for a discovered job."""

    score: int = Field(ge=0, le=100)
    track: Literal["android", "backend", "platform"] = "android"
    reason: str = ""
