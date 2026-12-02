"""Shared JSON-LLM base implementation for TailoringProvider adapters."""

from __future__ import annotations

import json
import logging
import re
import uuid
from abc import abstractmethod
from contextvars import ContextVar

from tg_apply_bot.config import CandidateConfig
from tg_apply_bot.facades.base import (
    TailoringProvider,
    build_form_plan_prompt,
    build_parse_job_prompt,
    build_score_job_prompt,
    build_tailor_prompt,
    build_target_email,
    enforce_target_email,
)
from tg_apply_bot.models import (
    DiscoveredJobCandidate,
    FormActionPlan,
    FormFieldDescriptor,
    FormQuestionDraft,
    JobMatchScore,
    JobProspect,
    TailoredMaterials,
)
from tg_apply_bot.usage import TokenUsageEvent, UsageCallback, get_usage_context

logger = logging.getLogger(__name__)
_op_ctx: ContextVar[str] = ContextVar("tg_apply_bot_llm_op", default="llm_call")


def extract_json_object(raw: str) -> dict:
    """Parse JSON from raw LLM text, stripping optional markdown code fences."""
    cleaned = raw.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class JsonLlmTailoringProvider(TailoringProvider):
    """Base class for any text/JSON LLM backend implementing `_complete_json`."""

    on_usage: UsageCallback | None = None

    def _emit_usage(
        self,
        *,
        provider: str,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
        cache_read_tokens: int = 0,
        total_tokens: int = 0,
        duration_seconds: float = 0.0,
        num_turns: int = 1,
    ) -> None:
        if self.on_usage is None:
            return
        ctx = get_usage_context()
        resolved_total = total_tokens or (input_tokens + output_tokens + thinking_tokens)
        try:
            self.on_usage(
                TokenUsageEvent(
                    operation=_op_ctx.get(),
                    provider=provider,
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    thinking_tokens=thinking_tokens,
                    cache_read_tokens=cache_read_tokens,
                    total_tokens=resolved_total,
                    duration_seconds=duration_seconds,
                    num_turns=num_turns,
                    run_id=ctx.run_id,
                    source_type=ctx.source_type,
                    label=ctx.label,
                )
            )
        except Exception:
            logger.debug("Failed to record token usage", exc_info=True)

    @abstractmethod
    async def _complete_json(self, prompt: str) -> dict:
        ...

    async def parse_job(
        self, raw_text: str, page_text: str, url: str | None, default_track: str = "android"
    ) -> JobProspect:
        prompt = build_parse_job_prompt(raw_text, page_text, url)
        tok = _op_ctx.set("parse_job")
        try:
            data = await self._complete_json(prompt)
        finally:
            _op_ctx.reset(tok)
        track = str(data.get("track") or default_track).lower()
        if track not in {"android", "backend", "platform"}:
            track = default_track
        return JobProspect(
            job_id=uuid.uuid4().hex[:10],
            url=url,
            raw_text=raw_text,
            company=str(data.get("company") or "Unknown"),
            role=str(data.get("role") or "Software Engineer"),
            location=str(data.get("location") or ""),
            track=track,
            salary_band=str(data.get("salary_band") or ""),
            description=str(data.get("description") or page_text or raw_text),
        )

    @staticmethod
    def _fit_max_length(text: str, max_len: int | None) -> str:
        if not max_len or len(text) <= max_len:
            return text
        cut = text[:max_len]
        for sep in (". ", "; ", ", ", " "):
            pos = cut.rfind(sep)
            if pos >= max_len // 2:
                return cut[: pos + (1 if sep == ". " else 0)].strip()
        return cut.rstrip()

    async def tailor_documents(
        self,
        job: JobProspect,
        candidate: CandidateConfig,
        achievements: str,
        base_cv: str,
        target_email: str | None = None,
        questions: list[dict | str] | None = None,
    ) -> TailoredMaterials:
        resolved_email = (target_email or "").strip()
        if not resolved_email or resolved_email.lower() == "auto":
            resolved_email = build_target_email(candidate.email_template, job.company)
        sanitized_base_cv = enforce_target_email(base_cv, resolved_email, candidate)
        prompt = build_tailor_prompt(
            job, candidate, achievements, sanitized_base_cv, resolved_email, questions=questions
        )
        tok = _op_ctx.set("tailor_documents")
        try:
            data = await self._complete_json(prompt)
        finally:
            _op_ctx.reset(tok)
        cv_md = enforce_target_email(
            str(data.get("cv_markdown") or sanitized_base_cv),
            resolved_email,
            candidate,
            replace_header_emails=True,
        )
        cl_md = enforce_target_email(
            str(data.get("cover_letter_markdown") or ""),
            resolved_email,
            candidate,
            replace_header_emails=False,
        )
        max_len_by_q: dict[str, int] = {}
        for q_item in questions or []:
            if isinstance(q_item, dict) and q_item.get("max_length"):
                lbl = str(q_item.get("label") or "").strip().lower()
                if lbl:
                    max_len_by_q[lbl] = int(q_item["max_length"])

        raw_drafts = data.get("question_drafts") or []
        drafts: list[FormQuestionDraft] = []
        if isinstance(raw_drafts, list):
            for item in raw_drafts:
                if isinstance(item, dict) and str(item.get("question") or "").strip():
                    q_txt = str(item["question"]).strip()
                    ans_txt = str(item.get("draft_answer") or "").strip()
                    max_len = max_len_by_q.get(q_txt.lower())
                    ans_txt = self._fit_max_length(ans_txt, max_len)
                    drafts.append(
                        FormQuestionDraft(
                            question=q_txt,
                            draft_answer=ans_txt,
                        )
                    )
        if "eu blue card" in (candidate.work_authorization or "").lower():
            fix_blue = lambda s: re.sub(r"\bEU\s+\*{2,}\s+Card\b", "EU Blue Card", s, flags=re.IGNORECASE)
            cv_md = fix_blue(cv_md)
            cl_md = fix_blue(cl_md)
            for d in drafts:
                d.draft_answer = fix_blue(d.draft_answer)
        return TailoredMaterials(
            target_email=resolved_email,
            cv_markdown=cv_md,
            cover_letter_markdown=cl_md,
            tailoring_notes=str(data.get("tailoring_notes") or ""),
            question_drafts=drafts,
        )

    async def plan_form_actions(
        self,
        job: JobProspect,
        candidate: CandidateConfig,
        target_email: str,
        fields: list[FormFieldDescriptor],
        achievements: str,
    ) -> FormActionPlan:
        prompt = build_form_plan_prompt(job, candidate, target_email, fields, achievements)
        tok = _op_ctx.set("plan_form_actions")
        try:
            data = await self._complete_json(prompt)
        finally:
            _op_ctx.reset(tok)
        return FormActionPlan.model_validate(data)

    async def score_job(
        self,
        job: DiscoveredJobCandidate,
        candidate: CandidateConfig,
        achievements: str,
    ) -> JobMatchScore:
        prompt = build_score_job_prompt(job, candidate, achievements)
        tok = _op_ctx.set("score_job")
        try:
            data = await self._complete_json(prompt)
        finally:
            _op_ctx.reset(tok)
        track = str(data.get("track") or "android").lower()
        if track not in {"android", "backend", "platform"}:
            track = "android"
        raw_score = data.get("score", 0)
        try:
            score = max(0, min(100, int(raw_score)))
        except (TypeError, ValueError):
            score = 0
        return JobMatchScore(
            score=score,
            track=track,  # type: ignore[arg-type]
            reason=str(data.get("reason") or "")[:300],
        )
