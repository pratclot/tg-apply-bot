"""Factory functions wiring configured facade implementations."""

from __future__ import annotations

from tg_apply_bot.config import AppConfig
from tg_apply_bot.facades.base import (
    ApplicationTracker,
    BrowserApplicant,
    PdfRenderer,
    TailoringProvider,
)
from tg_apply_bot.facades.browser_agy import AgyBrowserApplicant
from tg_apply_bot.facades.browser_hermes import HermesBrowserApplicant
from tg_apply_bot.facades.browser_playwright import PlaywrightBrowserApplicant
from tg_apply_bot.facades.llm_agy import AgyTailoringProvider
from tg_apply_bot.facades.llm_command import CommandTailoringProvider
from tg_apply_bot.facades.llm_gemini import GeminiTailoringProvider
from tg_apply_bot.facades.llm_hermes import HermesTailoringProvider
from tg_apply_bot.facades.llm_openai import OpenAICompatibleTailoringProvider
from tg_apply_bot.facades.pdf_playwright import CommandPdfRenderer, PlaywrightHtmlPdfRenderer
from tg_apply_bot.facades.tracker_markdown import MarkdownTableTracker
from tg_apply_bot.usage import UsageCallback


def build_tailoring_provider(
    cfg: AppConfig, on_usage: UsageCallback | None = None
) -> TailoringProvider:
    f = cfg.facades
    if f.llm_provider == "agy":
        return AgyTailoringProvider(
            agy_bin=f.agy_bin,
            model=f.llm_model,
            effort=f.agy_effort,
            use_rtk=f.agy_use_rtk,
            on_usage=on_usage,
        )
    if f.llm_provider == "hermes":
        return HermesTailoringProvider(
            hermes_bin=f.hermes_bin,
            ssh_host=f.hermes_ssh_host,
            ssh_user=f.hermes_ssh_user,
            model=f.llm_model,
            provider=f.hermes_provider,
            base_url=f.hermes_base_url,
            reasoning=f.hermes_reasoning,
            toolsets=f.hermes_toolsets,
            timeout_seconds=f.hermes_timeout_seconds,
            on_usage=on_usage,
        )
    if f.llm_provider == "gemini":
        return GeminiTailoringProvider(
            api_key=f.gemini_api_key,
            model=f.llm_model,
            fallback_models=f.llm_fallback_models,
            on_usage=on_usage,
        )
    if f.llm_provider == "openai_compatible":
        return OpenAICompatibleTailoringProvider(
            api_key=f.openai_api_key,
            base_url=f.openai_base_url,
            model=f.llm_model,
            on_usage=on_usage,
        )
    if f.llm_provider == "command":
        return CommandTailoringProvider(command=f.llm_command)
    raise ValueError(f"Unsupported llm_provider: {f.llm_provider}")


def build_pdf_renderer(cfg: AppConfig) -> PdfRenderer:
    f = cfg.facades
    if f.pdf_renderer == "playwright":
        return PlaywrightHtmlPdfRenderer()
    if f.pdf_renderer == "command":
        return CommandPdfRenderer(command=f.pdf_command)
    raise ValueError(f"Unsupported pdf_renderer: {f.pdf_renderer}")


def build_browser_applicant(
    cfg: AppConfig, on_usage: UsageCallback | None = None
) -> BrowserApplicant:
    if cfg.facades.browser_driver == "agy":
        return AgyBrowserApplicant(cfg.facades, on_usage=on_usage)
    if cfg.facades.browser_driver == "hermes":
        return HermesBrowserApplicant(cfg.facades)
    return PlaywrightBrowserApplicant(cfg.facades)


def build_tracker(cfg: AppConfig) -> ApplicationTracker:
    return MarkdownTableTracker(cfg.candidate.tracker_path)
