"""Standalone local HTTP runner service + client for decoupled job execution."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

from tg_apply_bot import get_commit_message, get_version_banner
from tg_apply_bot.config import BROWSER_DRIVERS, LLM_PROVIDERS, AppConfig, save_local_override
from tg_apply_bot.discovery import DiscoveryService
from tg_apply_bot.discovery.sources import (
    is_aggregator_url,
    make_job_key,
    resolve_candidates_original_urls,
)
from tg_apply_bot.facades.base import build_target_email
from tg_apply_bot.facades.browser_hermes import HermesBrowserApplicant
from tg_apply_bot.facades.llm_agy import AgyTailoringProvider, fetch_agy_models, fetch_agy_usage
from tg_apply_bot.facades.llm_hermes import HERMES_PRESET_MODELS
from tg_apply_bot.factory import (
    build_browser_applicant,
    build_pdf_renderer,
    build_tailoring_provider,
    build_tracker,
)
from tg_apply_bot.form_inspector import inspect_application_questions
from tg_apply_bot.models import (
    ApplicationStatus,
    DiscoveredJobCandidate,
    JobProspect,
    ProgressEvent,
    TailoredMaterials,
)
from tg_apply_bot.pipeline import ApplicationPipeline
from tg_apply_bot.store import JobStore
from tg_apply_bot.usage import reset_usage_context, set_usage_context

logger = logging.getLogger(__name__)

PROVIDER_SETTING_KEY = "llm_provider"
BROWSER_SETTING_KEY = "browser_driver"
PROBE_PROMPT = 'Reply with only compact JSON and nothing else: {"ok": true}'
PROBE_TIMEOUT_SECONDS = 90
QUOTA_CACHE_TTL_SECONDS = 60.0


def _extract_oauth_code(raw: str) -> str:
    """Extract an OAuth authorization code from a raw token string or callback URL."""
    text = (raw or "").strip()
    if not text:
        return ""
    if "code=" in text and text.startswith(("http://", "https://")):
        parsed = urlparse(text)
        codes = parse_qs(parsed.query).get("code")
        if codes and codes[0].strip():
            return codes[0].strip()
    return text


class RunnerService:
    """Executes job application pipelines in the background and persists state in SQLite."""

    def __init__(self, cfg: AppConfig) -> None:
        self.store = JobStore(cfg.runner.db_path)
        self.store.mark_stale_runs_failed(
            (
                ApplicationStatus.KIT_READY.value,
                ApplicationStatus.SUBMITTED.value,
                ApplicationStatus.FAILED.value,
                ApplicationStatus.CANCELLED.value,
                ApplicationStatus.BLOCKED.value,
                ApplicationStatus.AWAITING_SUBMIT.value,
            )
        )
        # Provider chosen at runtime through the bot; config.yaml stays the fallback default.
        self._base_cfg = cfg
        self._config_provider = cfg.facades.llm_provider
        self._config_browser = cfg.facades.browser_driver
        stored = self.store.get_setting(PROVIDER_SETTING_KEY, "").strip().lower()
        active = stored if stored in LLM_PROVIDERS else self._config_provider
        stored_browser = self.store.get_setting(BROWSER_SETTING_KEY, "").strip().lower()
        active_browser = stored_browser if stored_browser in BROWSER_DRIVERS else self._config_browser
        self._cfg = self._with_browser(
            self._with_provider(cfg, active, model=self.get_provider_model(active)),
            active_browser,
        )
        if active != self._config_provider:
            logger.info("LLM provider override from settings: %s (config: %s)", active, self._config_provider)
        if active_browser != self._config_browser:
            logger.info("Browser driver override from settings: %s (config: %s)", active_browser, self._config_browser)
        self._llm = build_tailoring_provider(self._cfg, on_usage=self.store.record_token_usage)
        self._pdf = build_pdf_renderer(cfg)
        self._browser = build_browser_applicant(self._cfg, on_usage=self.store.record_token_usage)
        if isinstance(self._browser, HermesBrowserApplicant):
            hm = self.get_provider_model("hermes")
            if hm:
                self._browser.set_model(hm)
        self._tracker = build_tracker(cfg)
        self._answer_futures: dict[str, asyncio.Future[str]] = {}
        self._confirm_futures: dict[str, asyncio.Future[bool | str]] = {}
        self._tasks: set[asyncio.Task] = set()
        self._run_tasks: dict[str, asyncio.Task] = {}
        self._prep_queue: asyncio.Queue[str] = asyncio.Queue()
        self._prep_queued_keys: set[str] = set()
        self._prep_inflight: dict[str, asyncio.Future[dict]] = {}
        self._agy_auth_lock = asyncio.Lock()
        self._pending_agy_auth: dict[str, Any] | None = None
        self._agy_quota_cache: tuple[float, dict] | None = None
        self._attach_auth_callback(self._llm)
        self.discovery = DiscoveryService(self._cfg, self.store, self._llm)

    def _attach_auth_callback(self, provider: Any) -> None:
        if isinstance(provider, AgyTailoringProvider):
            provider.on_auth_required = self._handle_agy_auth_required

    async def _handle_agy_auth_required(self, auth_url: str) -> str:
        """Expose a pending `agy` OAuth URL and wait up to 58s for a Telegram-supplied code."""
        async with self._agy_auth_lock:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[str] = loop.create_future()
            auth_id = uuid.uuid4().hex[:8]
            self._pending_agy_auth = {
                "auth_id": auth_id,
                "auth_url": auth_url,
                "created_at": time.time(),
                "future": fut,
            }
            logger.warning("agy authentication required (auth_id=%s); waiting for code", auth_id)
            try:
                return await asyncio.wait_for(fut, timeout=58.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                return ""
            finally:
                self._pending_agy_auth = None

    @staticmethod
    def _with_provider(cfg: AppConfig, provider: str, *, model: str | None = None) -> AppConfig:
        """Copy `cfg` with a different `facades.llm_provider` (and optional model)."""
        updates: dict[str, Any] = {"llm_provider": provider}
        if model is not None:
            updates["llm_model"] = model
        facades = cfg.facades.model_copy(update=updates)
        return cfg.model_copy(update={"facades": facades})

    @staticmethod
    def _with_browser(cfg: AppConfig, driver: str) -> AppConfig:
        """Copy `cfg` with a different `facades.browser_driver`."""
        facades = cfg.facades.model_copy(update={"browser_driver": driver})
        return cfg.model_copy(update={"facades": facades})

    @property
    def active_browser(self) -> str:
        return self._cfg.facades.browser_driver

    def browser_state(self) -> dict:
        return {
            "browser_driver": self.active_browser,
            "config_browser_driver": self._config_browser,
            "override": self.active_browser != self._config_browser,
            "choices": list(BROWSER_DRIVERS),
        }

    def switch_browser(self, name: str, *, reset: bool = False) -> tuple[int, dict]:
        """Build and install a new browser driver without a service restart."""
        target = self._config_browser if reset else (name or "").strip().lower()
        if target not in BROWSER_DRIVERS:
            return 400, {
                "error": f"Unknown browser driver {target!r}",
                "choices": list(BROWSER_DRIVERS),
            }
        if target == self.active_browser:
            if reset:
                self.store.set_setting(BROWSER_SETTING_KEY, "")
                save_local_override(self._base_cfg, {"facades": {"browser_driver": None}})
            return 200, {
                "changed": False,
                **self.browser_state(),
                "detail": f"Already on {target}",
            }
        candidate_cfg = self._with_browser(self._cfg, target)
        try:
            candidate = build_browser_applicant(
                candidate_cfg, on_usage=self.store.record_token_usage
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Browser driver %s failed to build: %s", target, exc)
            return 502, {
                "error": f"{target} could not be built: {exc}",
                **self.browser_state(),
            }
        if isinstance(candidate, HermesBrowserApplicant):
            hm = self.get_provider_model("hermes")
            if hm:
                candidate.set_model(hm)
        self._cfg = candidate_cfg
        self._browser = candidate
        self.store.set_setting(BROWSER_SETTING_KEY, "" if reset else target)
        save_local_override(
            self._base_cfg, {"facades": {"browser_driver": None if reset else target}}
        )
        logger.info("Browser driver switched to %s (config default: %s)", target, self._config_browser)
        return 200, {
            "changed": True,
            **self.browser_state(),
            "detail": f"Switched to {target}",
        }

    def get_provider_model(self, provider: str) -> str:
        p = provider.strip().lower()
        key = f"model_{p}"
        stored = self.store.get_setting(key, "").strip()
        if stored == "__default__":
            return ""
        if stored:
            return stored
        if p == self._config_provider:
            return self._base_cfg.facades.llm_model.strip()
        return ""

    async def get_available_models(self, provider: str) -> dict:
        p = provider.strip().lower()
        if p not in {"agy", "hermes"}:
            return {"error": f"Model selection not supported for {p!r}", "models": []}
        if p == "agy":
            models = await fetch_agy_models(self._base_cfg.facades.agy_bin)
        else:
            models = list(HERMES_PRESET_MODELS)
        return {
            "provider": p,
            "model": self.get_provider_model(p),
            "models": models,
        }

    def set_provider_model(self, provider: str, model: str) -> tuple[int, dict]:
        p = provider.strip().lower()
        if p not in {"agy", "hermes"}:
            return 400, {"error": f"Unknown model provider {p!r}"}
        cleaned = model.strip()
        self.store.set_setting(f"model_{p}", cleaned if cleaned else "__default__")
        if p == self.active_provider:
            self._cfg = self._with_provider(self._base_cfg, p, model=cleaned)
            self._llm = build_tailoring_provider(self._cfg, on_usage=self.store.record_token_usage)
            self._attach_auth_callback(self._llm)
            self.discovery.set_llm(self._llm)
            save_local_override(self._base_cfg, {"facades": {"llm_model": cleaned}})
        if p == "hermes" and isinstance(self._browser, HermesBrowserApplicant):
            self._browser.set_model(cleaned)
        return 200, {
            "ok": True,
            "provider": p,
            "model": self.get_provider_model(p),
            **self.provider_state(),
        }

    @property
    def active_provider(self) -> str:
        return self._cfg.facades.llm_provider

    def provider_state(self) -> dict:
        return {
            "provider": self.active_provider,
            "config_provider": self._config_provider,
            "override": self.active_provider != self._config_provider,
            "choices": list(LLM_PROVIDERS),
            "models": {
                "agy": self.get_provider_model("agy"),
                "hermes": self.get_provider_model("hermes"),
            },
        }

    async def get_provider_quotas(self, *, refresh: bool = False) -> dict:
        """Return live `agy` quota buckets (cached 60s) plus `hermes` target info."""
        now = time.monotonic()
        cached = self._agy_quota_cache
        if not refresh and cached is not None and (now - cached[0]) < QUOTA_CACHE_TTL_SECONDS:
            agy_quota = cached[1]
        else:
            agy_quota = await fetch_agy_usage(self._base_cfg.facades.agy_bin)
            self._agy_quota_cache = (now, agy_quota)

        f = self._base_cfg.facades
        hermes_info = {
            "host": f.hermes_ssh_host or "local",
            "model": self.get_provider_model("hermes") or "default",
            "provider": f.hermes_provider or "default",
            "note": "No remote quota API",
        }
        return {"agy": agy_quota, "hermes": hermes_info}

    async def switch_provider(self, name: str, *, reset: bool = False) -> tuple[int, dict]:
        """Build, probe, and install a new provider without a service restart."""
        target = self._config_provider if reset else (name or "").strip().lower()
        if target not in LLM_PROVIDERS:
            return 400, {
                "error": f"Unknown provider {target!r}",
                "choices": list(LLM_PROVIDERS),
            }
        if target == self.active_provider:
            if reset:
                self.store.set_setting(PROVIDER_SETTING_KEY, "")
                save_local_override(self._base_cfg, {"facades": {"llm_provider": None}})
            return 200, {
                "changed": False,
                **self.provider_state(),
                "detail": f"Already on {target}",
            }

        candidate_cfg = self._with_provider(
            self._cfg, target, model=self.get_provider_model(target)
        )
        try:
            candidate = build_tailoring_provider(
                candidate_cfg, on_usage=self.store.record_token_usage
            )
        except Exception as exc:  # noqa: BLE001 - reported to the caller
            logger.warning("Provider %s failed to build: %s", target, exc)
            return 502, {"error": f"{target} could not be built: {exc}", **self.provider_state()}

        error = await self._probe_provider(candidate)
        if error:
            logger.warning("Provider %s failed probe: %s", target, error)
            return 502, {
                "error": f"{target} probe failed: {error}",
                **self.provider_state(),
            }

        self._cfg = candidate_cfg
        self._llm = candidate
        self._attach_auth_callback(candidate)
        self.discovery.set_llm(candidate)
        self.store.set_setting(PROVIDER_SETTING_KEY, "" if reset else target)
        save_local_override(
            self._base_cfg,
            {
                "facades": {
                    "llm_provider": None if reset else target,
                    "llm_model": None if reset else self.get_provider_model(target),
                }
            },
        )
        logger.info("LLM provider switched to %s (config default: %s)", target, self._config_provider)
        return 200, {
            "changed": True,
            **self.provider_state(),
            "detail": f"Switched to {target}",
        }

    @staticmethod
    async def _probe_provider(provider) -> str:
        """Return an error string when the provider cannot answer, else empty string."""
        complete = getattr(provider, "_complete_json", None)
        if complete is None:
            return ""
        try:
            await asyncio.wait_for(complete(PROBE_PROMPT), timeout=PROBE_TIMEOUT_SECONDS)
        except TimeoutError:
            return f"no answer within {PROBE_TIMEOUT_SECONDS}s"
        except Exception as exc:  # noqa: BLE001 - surfaced to the caller
            return str(exc)[:300]
        return ""

    async def _run_discovery_bg(self) -> None:
        try:
            await self.discovery.run_once()
            self.enqueue_matched_prep()
        except Exception:
            logger.exception("Background discovery scan failed")

    def enqueue_matched_prep(self, limit: int = 50) -> int:
        """Queue unreviewed matched jobs for background CV/CL/question prep."""
        jobs = self.store.list_unprepared_matched_jobs(
            min_score=self._cfg.discovery.min_match_score,
            limit=limit,
        )
        added = 0
        for job in jobs:
            key = job["job_key"]
            if key in self._prep_queued_keys or key in self._prep_inflight:
                continue
            self.store.set_discovered_prep_status(key, "queued", prep_error="")
            self._prep_queued_keys.add(key)
            self._prep_queue.put_nowait(key)
            added += 1
        return added

    async def _ensure_direct_discovered_job(self, job: dict) -> dict:
        """Resolve aggregator/LinkedIn URLs before prep or apply, or dismiss & raise."""
        url = str(job.get("url") or "")
        if not is_aggregator_url(url):
            return job
        cand = DiscoveredJobCandidate(
            job_key=job["job_key"],
            source=str(job.get("source") or ""),
            external_id=str(job.get("external_id") or ""),
            url=url,
            company=str(job.get("company") or ""),
            title=str(job.get("title") or ""),
            location=str(job.get("location") or ""),
            description=str(job.get("description") or ""),
        )
        resolved = await resolve_candidates_original_urls([cand])
        if not resolved:
            self.store.mark_discovered_status(job["job_key"], "dismissed")
            raise ValueError(
                "Aggregator / non-Easy-Apply LinkedIn listing with no direct application URL."
            )
        item = resolved[0]
        if item.url != url:
            self.store.update_discovered_url(job["job_key"], item.url, item.job_key)
            return self.store.get_discovered_job(item.job_key) or {
                **job,
                "url": item.url,
                "job_key": item.job_key,
            }
        return job

    async def _prepare_discovered_job(
        self,
        job_key: str,
        *,
        force: bool = False,
        target_email: str | None = None,
    ) -> dict:
        """Prepare CV, cover letter, and prose question drafts for a bank job."""
        job = self.store.get_discovered_job(job_key)
        if not job:
            raise ValueError(f"Discovered job not found: {job_key}")
        orig_url = str(job.get("url") or "")
        job = await self._ensure_direct_discovered_job(job)
        job_key = job["job_key"]
        if str(job.get("url") or "") != orig_url:
            force = True

        cv_path = str(job.get("cv_pdf_path") or "")
        if not force and job.get("prep_status") == "ready" and cv_path and Path(cv_path).exists():
            stale_empty_drafts = False
            if not job.get("question_drafts") and job.get("url"):
                try:
                    found_qs = await asyncio.wait_for(
                        inspect_application_questions(str(job["url"])), timeout=15.0
                    )
                    stale_empty_drafts = bool(found_qs)
                except Exception:
                    stale_empty_drafts = False
            if not stale_empty_drafts:
                return job

        existing = self._prep_inflight.get(job_key)
        if existing is not None and not existing.done():
            return await asyncio.shield(existing)

        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict] = loop.create_future()
        self._prep_inflight[job_key] = fut

        self.store.set_discovered_prep_status(job_key, "preparing", prep_error="")
        header = " — ".join(p for p in (job.get("company"), job.get("title")) if p)
        if header:
            raw_text = f"{header} ({job.get('location') or 'Remote'})\n\n{job.get('description') or ''}"
        else:
            raw_text = str(job.get("description") or "")
        track = str(job.get("track") or "android")
        resolved_email = (target_email or "").strip() or self.store.get_target_email()
        if not resolved_email and "join.com" in str(job.get("url") or "").lower() and self._cfg.candidate.email_aliases:
            resolved_email = self._cfg.candidate.email_aliases[0]

        pipeline = ApplicationPipeline(
            cfg=self._cfg,
            llm=self._llm,
            pdf=self._pdf,
            browser=self._browser,
            tracker=self._tracker,
        )
        tok = set_usage_context(
            source_type="prep",
            label=header or str(job.get("url") or job_key),
        )
        try:
            result = await pipeline.prepare_kit_only(
                raw_text=raw_text,
                url=job.get("url"),
                track=track,
                target_email=resolved_email or None,
            )
            drafts = [d.model_dump() for d in result.question_drafts]
            meta_kw: dict[str, Any] = {}
            if job.get("source") == "manual" or not str(job.get("company") or "").strip():
                if result.job.company:
                    meta_kw["company"] = result.job.company
                if result.job.role:
                    meta_kw["title"] = result.job.role
                if result.job.location:
                    meta_kw["location"] = result.job.location
            self.store.set_discovered_prep_status(
                job_key,
                "ready",
                target_email=result.target_email,
                cv_pdf_path=str(result.cv_pdf_path or ""),
                cover_letter_pdf_path=str(result.cover_letter_pdf_path or ""),
                question_drafts=drafts,
                prep_error="",
                **meta_kw,
            )
            updated = self.store.get_discovered_job(job_key) or job
            if not fut.done():
                fut.set_result(updated)
            return updated
        except Exception as exc:
            logger.exception("Failed to prepare kit for bank job %s", job_key)
            self.store.set_discovered_prep_status(job_key, "failed", prep_error=str(exc))
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            reset_usage_context(tok)
            self._prep_inflight.pop(job_key, None)

    async def _prepare_prospect_kit(
        self,
        prospect_id: str,
        track: str,
        target_email: str = "",
    ) -> dict:
        """Promote a manual pasted link/prospect into discovered_jobs and prepare its kit."""
        prospect = self.store.get_prospect(prospect_id)
        if not prospect:
            raise LookupError(f"Prospect not found: {prospect_id}")
        url = str(prospect.get("url") or "").strip()
        raw_text = str(prospect.get("raw_text") or "").strip()
        effective_email = (target_email or str(prospect.get("target_email") or "")).strip()
        job_key = make_job_key(url, f"manual:{prospect_id}")
        existing = self.store.get_discovered_job(job_key)
        force = False
        if existing:
            if existing.get("track") != track:
                self.store.update_discovered_track(job_key, track)
                force = True
            if effective_email and effective_email != str(existing.get("target_email") or "").strip():
                force = True
            if existing.get("status") == "dismissed":
                self.store.mark_discovered_status(job_key, "alerted", prospect_id=prospect_id)
                force = True
        else:
            self.store.upsert_discovered_job(
                job_key=job_key,
                source="manual",
                external_id=prospect_id,
                url=url,
                company="",
                title="",
                location="",
                description=raw_text,
                track=track,
                match_score=100,
                match_reason="Manual link",
            )
            self.store.mark_discovered_status(job_key, "alerted", prospect_id=prospect_id)
        return await self._prepare_discovered_job(
            job_key,
            force=force,
            target_email=effective_email or None,
        )

    async def _prep_worker_loop(self) -> None:
        """Background worker that auto-tailors matched bank jobs one at a time."""
        self.enqueue_matched_prep()
        while True:
            try:
                try:
                    job_key = await asyncio.wait_for(self._prep_queue.get(), timeout=30.0)
                except asyncio.TimeoutError:
                    self.enqueue_matched_prep()
                    continue
                self._prep_queued_keys.discard(job_key)
                try:
                    await self._prepare_discovered_job(job_key)
                except Exception:
                    pass
                finally:
                    self._prep_queue.task_done()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Prep worker loop error: %s", exc)
                await asyncio.sleep(5.0)

    def _build_run_callbacks(self, run_id: str):
        async def on_progress(event: ProgressEvent) -> None:
            self.store.append_event(
                run_id,
                event.status.value,
                {
                    "status": event.status.value,
                    "message": event.message,
                    "screenshot_path": str(event.screenshot_path) if event.screenshot_path else None,
                    "document_path": str(event.document_path) if event.document_path else None,
                    "is_debug": event.is_debug,
                },
            )

        async def ask_user(question: str) -> str:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[str] = loop.create_future()
            self._answer_futures[run_id] = fut
            self.store.set_pending_question(run_id, question)
            try:
                return await fut
            finally:
                self._answer_futures.pop(run_id, None)
                self.store.set_pending_question(run_id, None)

        async def confirm_submit(_shot, _anim) -> bool | str:
            if not self._cfg.telegram.require_submit_confirmation:
                return True
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[bool | str] = loop.create_future()
            self._confirm_futures[run_id] = fut
            self.store.set_pending_confirm(run_id, True)
            try:
                return await fut
            finally:
                self._confirm_futures.pop(run_id, None)
                self.store.set_pending_confirm(run_id, False)

        return on_progress, ask_user, confirm_submit

    def _cancel_active_run_task(self, run_id: str) -> None:
        cfut = self._confirm_futures.get(run_id)
        if cfut and not cfut.done():
            cfut.set_result(False)
        task = self._run_tasks.get(run_id)
        if task and not task.done():
            task.cancel()

    def _save_run_materials(
        self, run_id: str, job: JobProspect, materials: TailoredMaterials
    ) -> None:
        self.store.save_run_materials(
            run_id,
            {
                "job": job.model_dump(mode="json"),
                "target_email": materials.target_email,
                "cv_pdf_path": str(materials.cv_pdf_path) if materials.cv_pdf_path else None,
                "cover_letter_pdf_path": (
                    str(materials.cover_letter_pdf_path)
                    if materials.cover_letter_pdf_path
                    else None
                ),
            },
        )

    def _spawn_run(
        self,
        prospect_id: str,
        track: str,
        label: str,
        coro_fn,
    ) -> str:
        run_id = uuid.uuid4().hex[:10]
        self.store.create_run(run_id, prospect_id, track, ApplicationStatus.PENDING.value)

        async def _runner() -> None:
            pipeline = ApplicationPipeline(
                cfg=self._cfg,
                llm=self._llm,
                pdf=self._pdf,
                browser=self._browser,
                tracker=self._tracker,
            )
            on_progress, ask_user, confirm_submit = self._build_run_callbacks(run_id)
            on_materials_ready = lambda job, materials: self._save_run_materials(
                run_id, job, materials
            )
            tok = set_usage_context(run_id=run_id, source_type="apply", label=label)
            try:
                result = await coro_fn(
                    pipeline, on_progress, ask_user, confirm_submit, on_materials_ready
                )
                self.store.finish_run(run_id, result.status.value, result.model_dump(mode="json"))
            except Exception as exc:
                logger.exception("Runner job %s failed", run_id)
                self.store.finish_run(
                    run_id,
                    ApplicationStatus.FAILED.value,
                    {"error": str(exc)},
                )
            finally:
                reset_usage_context(tok)

        task = asyncio.create_task(_runner())
        self._tasks.add(task)
        self._run_tasks[run_id] = task
        task.add_done_callback(self._tasks.discard)
        task.add_done_callback(lambda _t: self._run_tasks.pop(run_id, None))
        return run_id

    def _start_run(
        self,
        prospect: dict,
        track: str,
        target_email: str = "",
        mode: str = "kit",
    ) -> str:
        resolved_email = (
            target_email.strip()
            or str(prospect.get("target_email") or "").strip()
            or self.store.get_target_email()
        )
        url_lower = str(prospect.get("url") or "").lower()
        if not resolved_email and "join.com" in url_lower and self._cfg.candidate.email_aliases:
            resolved_email = self._cfg.candidate.email_aliases[0]
        initial_label = str(prospect.get("url") or prospect.get("prospect_id") or "")
        if mode == "kit":
            return self._spawn_run(
                prospect["prospect_id"],
                track,
                initial_label,
                lambda pipeline, on_progress, _ask, _confirm, _on_mat: pipeline.prepare_kit_only(
                    raw_text=prospect["raw_text"],
                    url=prospect["url"],
                    track=track,
                    target_email=resolved_email or None,
                    on_progress=on_progress,
                ),
            )
        return self._spawn_run(
            prospect["prospect_id"],
            track,
            initial_label,
            lambda pipeline, on_progress, ask_user, confirm_submit, on_mat: pipeline.run(
                raw_text=prospect["raw_text"],
                url=prospect["url"],
                track=track,
                target_email=resolved_email or None,
                on_progress=on_progress,
                ask_user=ask_user,
                confirm_submit=confirm_submit,
                on_materials_ready=on_mat,
            ),
        )

    def _resume_run(self, old_run: dict, prospect: dict) -> tuple[str, bool]:
        """Continue from prepared materials if available; otherwise restart from step 1."""
        track = str(old_run["track"])
        old_result = old_run.get("result") or {}
        job_data = old_result.get("job")
        cv_pdf_raw = old_result.get("cv_pdf_path")
        cv_pdf = Path(cv_pdf_raw) if cv_pdf_raw else None
        if job_data and cv_pdf and cv_pdf.exists():
            job = JobProspect.model_validate(job_data)
            cl_raw = old_result.get("cover_letter_pdf_path")
            cl_pdf = Path(cl_raw) if cl_raw and Path(cl_raw).exists() else None
            materials = TailoredMaterials(
                target_email=str(old_result.get("target_email") or ""),
                cv_markdown="",
                cover_letter_markdown="",
                cv_pdf_path=cv_pdf,
                cover_letter_pdf_path=cl_pdf,
            )
            work_dir = cv_pdf.parent
            label = f"{job.company} — {job.role}"
            run_id = self._spawn_run(
                prospect["prospect_id"],
                track,
                label,
                lambda pipeline, on_progress, ask_user, confirm_submit, _on_mat: pipeline.apply_prepared_materials(
                    job=job,
                    materials=materials,
                    work_dir=work_dir,
                    on_progress=on_progress,
                    ask_user=ask_user,
                    confirm_submit=confirm_submit,
                ),
            )
            self._save_run_materials(run_id, job, materials)
            return run_id, True

        run_id = self._start_run(
            prospect,
            track,
            target_email=str(old_result.get("target_email") or ""),
        )
        return run_id, False

    def _switch_email_run(
        self, old_run: dict, prospect: dict, target_email: str
    ) -> tuple[str, str, bool]:
        """Switch target email, update saved CV/CL files if present, and repeat browser apply."""
        old_run_id = str(old_run["run_id"])
        track = str(old_run["track"])
        old_result = old_run.get("result") or {}
        old_email = str(
            old_run.get("target_email")
            or old_result.get("target_email")
            or prospect.get("target_email")
            or ""
        ).strip()
        job_data = old_result.get("job")

        requested = target_email.strip()
        if requested:
            new_email = requested
        else:
            company = str((job_data or {}).get("company") or old_run.get("company") or "job")
            new_email = build_target_email(self._cfg.candidate.email_template, company)
            for _ in range(5):
                if new_email != old_email:
                    break
                new_email = build_target_email(self._cfg.candidate.email_template, company)

        self._cancel_active_run_task(old_run_id)
        self.store.cancel_run(old_run_id)
        self.store.set_prospect_email(prospect["prospect_id"], new_email)

        cv_pdf_raw = old_result.get("cv_pdf_path") or old_run.get("cv_pdf_path")
        cl_raw = old_result.get("cover_letter_pdf_path") or old_run.get("cover_letter_pdf_path")
        cv_pdf = Path(cv_pdf_raw) if cv_pdf_raw else None
        if job_data and cv_pdf and cv_pdf.exists():
            job = JobProspect.model_validate(job_data)
            cl_pdf = Path(cl_raw) if cl_raw and Path(cl_raw).exists() else None
            materials = TailoredMaterials(
                target_email=new_email,
                cv_markdown="",
                cover_letter_markdown="",
                cv_pdf_path=cv_pdf,
                cover_letter_pdf_path=cl_pdf,
            )
            work_dir = cv_pdf.parent
            label = f"{job.company} — {job.role}"

            new_run_id = self._spawn_run(
                prospect["prospect_id"],
                track,
                label,
                lambda pipeline, on_progress, ask_user, confirm_submit, _on_mat: pipeline.apply_prepared_materials(
                    job=job,
                    materials=materials,
                    work_dir=work_dir,
                    on_progress=on_progress,
                    ask_user=ask_user,
                    confirm_submit=confirm_submit,
                ),
            )
            self._save_run_materials(new_run_id, job, materials)
            return new_run_id, new_email, True

        new_run_id = self._start_run(
            prospect,
            track,
            target_email=new_email,
            mode="apply",
        )
        return new_run_id, new_email, False

    async def handle_request(self, method: str, target: str, body: bytes) -> tuple[int, dict]:
        parsed = urlparse(target)
        path = parsed.path
        qs = parse_qs(parsed.query)
        payload = json.loads(body.decode("utf-8")) if body else {}

        if method == "GET" and path == "/health":
            menu_tid_raw = self.store.get_setting("menu_thread_id", "")
            dep_tid_raw = self.store.get_setting("deployments_thread_id", "")
            pending_auth = None
            if self._pending_agy_auth is not None:
                pending_auth = {
                    "auth_id": self._pending_agy_auth["auth_id"],
                    "auth_url": self._pending_agy_auth["auth_url"],
                    "created_at": self._pending_agy_auth["created_at"],
                }
            return 200, {
                "ok": True,
                "version": get_version_banner(),
                "commit_message": get_commit_message(),
                "hostname": socket.gethostname(),
                "debug_mode": self.store.get_debug_mode(),
                "target_email": self.store.get_target_email(),
                "menu_thread_id": int(menu_tid_raw) if menu_tid_raw.isdigit() else None,
                "deployments_thread_id": int(dep_tid_raw) if dep_tid_raw.isdigit() else None,
                "last_deployed_version": self.store.get_setting("last_deployed_version", ""),
                "discovery_enabled": self._cfg.discovery.enabled,
                "is_scanning": self.discovery.is_scanning,
                "bank_stats": self.store.get_discovery_stats(),
                "llm_provider": self.active_provider,
                "llm_provider_config": self._config_provider,
                "llm_model": self.get_provider_model(self.active_provider),
                "browser_driver": self.active_browser,
                "browser_driver_config": self._config_browser,
                "pending_auth": pending_auth,
            }

        if method == "POST" and path == "/auth/submit":
            pending = self._pending_agy_auth
            if pending is None:
                return 404, {"ok": False, "error": "No pending auth request"}
            req_id = str(payload.get("auth_id") or "").strip()
            if req_id and req_id != pending["auth_id"]:
                return 409, {"ok": False, "error": "Auth request expired or superseded"}
            code = _extract_oauth_code(str(payload.get("code") or ""))
            if not code:
                return 400, {"ok": False, "error": "Empty authorization code"}
            fut = pending["future"]
            if not fut.done():
                fut.set_result(code)
            return 200, {"ok": True, "auth_id": pending["auth_id"]}

        if method == "POST" and path == "/menu_thread":
            tid = payload.get("thread_id")
            if tid is not None:
                self.store.set_setting("menu_thread_id", str(int(tid)))
            return 200, {"menu_thread_id": int(tid) if tid is not None else None}

        if method == "POST" and path == "/deployments_thread":
            tid = payload.get("thread_id")
            if tid is not None:
                self.store.set_setting("deployments_thread_id", str(int(tid)))
            last_ver = payload.get("last_deployed_version")
            if last_ver is not None:
                self.store.set_setting("last_deployed_version", str(last_ver))
            dep_raw = self.store.get_setting("deployments_thread_id", "")
            return 200, {
                "deployments_thread_id": int(dep_raw) if dep_raw.isdigit() else None,
                "last_deployed_version": self.store.get_setting("last_deployed_version", ""),
            }

        if method == "GET" and path == "/provider":
            state = self.provider_state()
            refresh = qs.get("refresh") == ["1"]
            if refresh or qs.get("quota") == ["1"]:
                state["quotas"] = await self.get_provider_quotas(refresh=refresh)
            return 200, state

        if method == "POST" and path == "/provider":
            return await self.switch_provider(
                str(payload.get("provider") or ""),
                reset=bool(payload.get("reset", False)),
            )

        if method == "GET" and path == "/browser":
            return 200, self.browser_state()

        if method == "POST" and path == "/browser":
            return self.switch_browser(
                str(payload.get("browser_driver") or ""),
                reset=bool(payload.get("reset", False)),
            )

        if method == "GET" and path == "/models":
            p = (qs.get("provider") or [self.active_provider])[0]
            return 200, await self.get_available_models(p)

        if method == "POST" and path == "/models":
            return self.set_provider_model(
                str(payload.get("provider") or self.active_provider),
                str(payload.get("model") or ""),
            )

        if method == "GET" and path == "/applications/search":
            q = (qs.get("q") or [""])[0]
            limit_raw = (qs.get("limit") or ["5"])[0]
            limit = max(1, min(20, int(limit_raw) if limit_raw.isdigit() else 5))
            return 200, {"items": self.store.search_applications(q, limit=limit)}

        if method == "GET" and path == "/applications/item":
            origin = (qs.get("origin") or [""])[0]
            item_id = (qs.get("id") or [""])[0]
            item = self.store.get_application(origin, item_id)
            if not item:
                return 404, {"error": "Application not found"}
            return 200, {"item": item}

        if method == "GET" and path == "/email":
            return 200, {
                "target_email": self.store.get_target_email(),
                "email_template": self._cfg.candidate.email_template,
                "email_aliases": self._cfg.candidate.email_aliases,
            }

        if method == "POST" and path == "/email":
            self.store.set_target_email(str(payload.get("target_email") or ""))
            return 200, {"target_email": self.store.get_target_email()}

        if method == "POST" and path == "/debug":
            enabled = bool(payload.get("enabled", not self.store.get_debug_mode()))
            self.store.set_debug_mode(enabled)
            return 200, {"debug_mode": enabled}

        if method == "POST" and path == "/prospects":
            pid = uuid.uuid4().hex[:8]
            self.store.save_prospect(
                prospect_id=pid,
                chat_id=int(payload.get("chat_id", 0)),
                message_id=int(payload.get("message_id", 0)),
                raw_text=str(payload.get("raw_text", "")),
                url=payload.get("url"),
                target_email=str(payload.get("target_email") or ""),
            )
            return 201, {"prospect_id": pid}

        if method == "POST" and path.startswith("/prospects/") and path.endswith("/email"):
            parts = path.strip("/").split("/")
            if len(parts) == 3:
                pid = parts[1]
                email = str(payload.get("target_email") or "")
                if not self.store.set_prospect_email(pid, email):
                    return 404, {"error": "Prospect not found"}
                prospect = self.store.get_prospect(pid)
                return 200, {
                    "prospect_id": pid,
                    "target_email": prospect["target_email"] if prospect else "",
                }

        if method == "POST" and path.startswith("/prospects/") and path.endswith("/prepare_kit"):
            parts = path.strip("/").split("/")
            if len(parts) == 3:
                pid = parts[1]
                track = str(payload.get("track") or "android")
                target_email = str(payload.get("target_email") or "")
                try:
                    updated = await self._prepare_prospect_kit(
                        pid, track, target_email=target_email
                    )
                except LookupError as exc:
                    return 404, {"error": str(exc)}
                except ValueError as exc:
                    return 400, {"error": str(exc)}
                return 200, {"ok": True, "job": updated}

        if method == "POST" and path == "/runs":
            pid = str(payload.get("prospect_id", ""))
            track = str(payload.get("track", "android"))
            target_email = str(payload.get("target_email") or "")
            mode = str(payload.get("mode") or "kit")
            prospect = self.store.get_prospect(pid)
            if not prospect:
                return 404, {"error": "Prospect not found"}
            run_id = self._start_run(prospect, track, target_email=target_email, mode=mode)
            return 201, {"run_id": run_id}

        if method == "GET" and path == "/runs":
            limit = int(qs.get("limit", ["10"])[0])
            return 200, {
                "runs": self.store.list_runs(limit=limit),
                "debug_mode": self.store.get_debug_mode(),
            }

        if method == "GET" and path.startswith("/runs/"):
            run_id = path.split("/", 2)[2]
            run = self.store.get_run(run_id)
            if not run:
                return 404, {"error": "Run not found"}
            prospect = self.store.get_prospect(run["prospect_id"]) or {}
            djob = self.store.get_discovered_job_by_prospect(run["prospect_id"])
            since = int(qs.get("since", ["0"])[0])
            events = run["events"]
            return 200, {
                "run_id": run_id,
                "prospect_id": run["prospect_id"],
                "track": run["track"],
                "status": run["status"],
                "url": run.get("url") or prospect.get("url") or "",
                "company": run.get("company") or "",
                "role": run.get("role") or "",
                "target_email": (
                    run.get("target_email")
                    or (run.get("result") or {}).get("target_email")
                    or prospect.get("target_email")
                    or ""
                ),
                "discovered_job_key": djob["job_key"] if djob else "",
                "events": events[since:],
                "next_since": len(events),
                "pending_question": run["pending_question"],
                "pending_confirm": run["pending_confirm"],
                "result": run["result"],
                "debug_mode": self.store.get_debug_mode(),
            }

        if method == "POST" and path.startswith("/runs/") and path.endswith("/answer"):
            run_id = path.split("/")[2]
            fut = self._answer_futures.get(run_id)
            if fut and not fut.done():
                fut.set_result(str(payload.get("answer", "")))
            return 200, {"ok": True}

        if method == "POST" and path.startswith("/runs/") and path.endswith("/confirm"):
            run_id = path.split("/")[2]
            fut = self._confirm_futures.get(run_id)
            if fut and not fut.done():
                feedback = str(payload.get("feedback") or "").strip()
                if feedback:
                    fut.set_result(feedback)
                else:
                    fut.set_result(bool(payload.get("confirm", False)))
            return 200, {"ok": True}

        if method == "POST" and path.startswith("/runs/") and path.endswith("/cancel"):
            run_id = path.split("/")[2]
            self._cancel_active_run_task(run_id)
            ok = self.store.cancel_run(run_id)
            return (200, {"ok": True}) if ok else (404, {"error": "Run not found"})

        if method == "POST" and path.startswith("/runs/") and path.endswith("/scrap"):
            run_id = path.split("/")[2]
            run = self.store.get_run(run_id)
            if not run:
                return 404, {"error": "Run not found"}
            self._cancel_active_run_task(run_id)
            self.store.cancel_run(run_id)
            djob = self.store.get_discovered_job_by_prospect(run["prospect_id"])
            if djob:
                self.store.mark_discovered_status(djob["job_key"], "dismissed")
            return 200, {"ok": True, "discovered_job_key": djob["job_key"] if djob else ""}

        if method == "POST" and path.startswith("/runs/") and path.endswith("/keep_in_bank"):
            run_id = path.split("/")[2]
            run = self.store.get_run(run_id)
            if not run:
                return 404, {"error": "Run not found"}
            self._cancel_active_run_task(run_id)
            self.store.cancel_run(run_id)
            djob = self.store.get_discovered_job_by_prospect(run["prospect_id"])
            if djob:
                self.store.mark_discovered_status(djob["job_key"], "alerted")
            return 200, {
                "ok": True,
                "restored": bool(djob),
                "discovered_job_key": djob["job_key"] if djob else "",
            }

        if method == "POST" and path.startswith("/runs/") and path.endswith("/kit"):
            run_id = path.split("/")[2]
            run = self.store.get_run(run_id)
            if not run:
                return 404, {"error": "Run not found"}
            prospect = self.store.get_prospect(run["prospect_id"])
            if not prospect:
                return 404, {"error": "Prospect not found"}
            new_run_id = self._start_run(
                prospect,
                str(run["track"]),
                target_email=str(run.get("target_email") or ""),
                mode="kit",
            )
            return 201, {
                "run_id": new_run_id,
                "prospect_id": prospect["prospect_id"],
                "track": run["track"],
            }

        if method == "POST" and path.startswith("/runs/") and path.endswith("/resume"):
            old_run_id = path.split("/")[2]
            old_run = self.store.get_run(old_run_id)
            if not old_run:
                return 404, {"error": "Run not found"}
            prospect = self.store.get_prospect(old_run["prospect_id"])
            if not prospect:
                return 404, {"error": "Prospect not found"}
            new_run_id, resumed_from_materials = self._resume_run(old_run, prospect)
            return 201, {
                "run_id": new_run_id,
                "prospect_id": prospect["prospect_id"],
                "track": old_run["track"],
                "resumed_from_materials": resumed_from_materials,
            }

        if method == "POST" and path.startswith("/runs/") and path.endswith("/switch_email"):
            old_run_id = path.split("/")[2]
            old_run = self.store.get_run(old_run_id)
            if not old_run:
                return 404, {"error": "Run not found"}
            prospect = self.store.get_prospect(old_run["prospect_id"])
            if not prospect:
                return 404, {"error": "Prospect not found"}
            target_email = str(payload.get("target_email") or "")
            new_run_id, new_email, resumed_from_materials = self._switch_email_run(
                old_run, prospect, target_email
            )
            return 201, {
                "run_id": new_run_id,
                "prospect_id": prospect["prospect_id"],
                "track": old_run["track"],
                "target_email": new_email,
                "resumed_from_materials": resumed_from_materials,
            }

        if method == "POST" and path.startswith("/runs/") and path.endswith("/mark_applied"):
            run_id = path.split("/")[2]
            run = self.store.get_run(run_id)
            if not run:
                return 404, {"error": "Run not found"}
            result = dict(run.get("result") or {})
            prospect = self.store.get_prospect(run["prospect_id"]) or {}
            if result.get("job"):
                job = JobProspect.model_validate(result["job"])
            else:
                job = JobProspect(
                    job_id=run_id,
                    url=prospect.get("url"),
                    raw_text=str(prospect.get("raw_text") or ""),
                    company=str(prospect.get("url") or "Manual Application"),
                    role=str(run.get("track") or "Software Engineer"),
                    track=str(run.get("track") or "android"),
                )
            cv_raw = result.get("cv_pdf_path")
            cl_raw = result.get("cover_letter_pdf_path")
            materials = TailoredMaterials(
                target_email=str(result.get("target_email") or prospect.get("target_email") or ""),
                cv_markdown="",
                cover_letter_markdown="",
                cv_pdf_path=Path(cv_raw) if cv_raw else None,
                cover_letter_pdf_path=Path(cl_raw) if cl_raw else None,
            )
            self._tracker.record_application(job, materials, ApplicationStatus.SUBMITTED.value)
            result["status"] = ApplicationStatus.SUBMITTED.value
            result["message"] = "Marked as Submitted by owner."
            self.store.finish_run(run_id, ApplicationStatus.SUBMITTED.value, result)
            return 200, {"ok": True, "run_id": run_id, "status": ApplicationStatus.SUBMITTED.value}

        if method == "POST" and path == "/discovery/run":
            if self.discovery.is_scanning:
                return 202, {"started": False, "is_scanning": True}
            if payload.get("wait"):
                summary = await self.discovery.run_once()
                self.enqueue_matched_prep()
                return 200, {"started": True, "summary": summary.to_dict()}
            task = asyncio.create_task(self._run_discovery_bg())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return 202, {"started": True, "is_scanning": True}

        if method == "GET" and path == "/discovery/jobs":
            status_filter = qs.get("status", [None])[0]
            limit = max(1, min(50, int(qs.get("limit", ["20"])[0])))
            offset = max(0, int(qs.get("offset", ["0"])[0]))
            min_score = int(qs.get("min_score", ["0"])[0])
            return 200, {
                "jobs": self.store.list_discovered_jobs(
                    status=status_filter, limit=limit, offset=offset, min_score=min_score
                ),
                "total": self.store.count_discovered_jobs(
                    status=status_filter, min_score=min_score
                ),
                "limit": limit,
                "offset": offset,
                "stats": self.store.get_discovery_stats(),
                "is_scanning": self.discovery.is_scanning,
            }

        if method == "GET" and path == "/discovery/alerts":
            jobs = self.store.list_pending_alerts(
                min_score=self._cfg.discovery.min_match_score,
                limit=self._cfg.discovery.max_alerts_per_cycle,
            )
            return 200, {"jobs": jobs}

        if method == "POST" and path.startswith("/discovery/jobs/"):
            parts = path.strip("/").split("/")
            if len(parts) == 4:
                _, _, job_key, action = parts
                job = self.store.get_discovered_job(job_key)
                if not job:
                    return 404, {"error": "Discovered job not found"}
                if action == "alerted":
                    self.store.mark_discovered_status(job_key, "alerted")
                    return 200, {"ok": True}
                if action == "dismiss":
                    self.store.mark_discovered_status(job_key, "dismissed")
                    return 200, {"ok": True}
                if action == "mark_applied":
                    self.store.mark_discovered_status(job_key, "applied")
                    cv_raw = str(job.get("cv_pdf_path") or "")
                    cl_raw = str(job.get("cover_letter_pdf_path") or "")
                    prospect_job = JobProspect(
                        job_id=job_key[:10],
                        url=job.get("url"),
                        company=str(job.get("company") or "Unknown"),
                        role=str(job.get("title") or "Software Engineer"),
                        location=str(job.get("location") or ""),
                        track=str(job.get("track") or "android"),
                    )
                    materials = TailoredMaterials(
                        target_email=self.store.get_target_email()
                        or (
                            self._cfg.candidate.email_aliases[0]
                            if self._cfg.candidate.email_aliases
                            else ""
                        ),
                        cv_markdown="",
                        cover_letter_markdown="",
                        cv_pdf_path=Path(cv_raw) if cv_raw else None,
                        cover_letter_pdf_path=Path(cl_raw) if cl_raw else None,
                    )
                    self._tracker.record_application(
                        prospect_job, materials, ApplicationStatus.SUBMITTED.value
                    )
                    return 200, {"ok": True, "status": "applied"}
                if action == "prepare":
                    force = bool(payload.get("force", False))
                    updated = await self._prepare_discovered_job(job_key, force=force)
                    return 200, {"ok": True, "job": updated}
                if action == "apply":
                    try:
                        job = await self._ensure_direct_discovered_job(job)
                    except ValueError as exc:
                        return 400, {"error": str(exc)}
                    job_key = job["job_key"]
                    pid = uuid.uuid4().hex[:8]
                    track = str(payload.get("track") or job["track"] or "android")
                    raw_text = (
                        f"{job['company']} — {job['title']} ({job['location']})\n\n"
                        f"{job['description']}"
                    )
                    self.store.save_prospect(
                        prospect_id=pid,
                        chat_id=int(payload.get("chat_id", 0)),
                        message_id=int(payload.get("message_id", 0)),
                        raw_text=raw_text,
                        url=job["url"],
                    )
                    self.store.mark_discovered_status(job_key, "applied", prospect_id=pid)
                    prospect = self.store.get_prospect(pid)
                    assert prospect is not None
                    target_email = str(payload.get("target_email") or "")
                    run_id = self._start_run(prospect, track, target_email=target_email)
                    return 201, {"prospect_id": pid, "run_id": run_id, "track": track}

        if method == "GET" and path == "/tokens/summary":
            return 200, self.store.get_token_usage_summary()

        if method == "GET" and path == "/tokens/history":
            mode = qs.get("mode", ["calls"])[0]
            limit = max(1, min(50, int(qs.get("limit", ["8"])[0])))
            offset = max(0, int(qs.get("offset", ["0"])[0]))
            if mode == "runs":
                return 200, self.store.list_token_usage_by_run(limit=limit, offset=offset)
            return 200, self.store.list_token_usage_history(limit=limit, offset=offset)

        return 404, {"error": f"Unknown endpoint: {method} {path}"}

    async def serve(self) -> None:
        async def _client_cb(
            reader: asyncio.StreamReader, writer: asyncio.StreamWriter
        ) -> None:
            try:
                raw_head = await reader.readuntil(b"\r\n\r\n")
                head_lines = raw_head.decode("utf-8", "replace").split("\r\n")
                req_line = head_lines[0].split(" ")
                method, target = req_line[0], req_line[1]
                content_len = 0
                for line in head_lines[1:]:
                    if line.lower().startswith("content-length:"):
                        content_len = int(line.split(":", 1)[1].strip())
                body = await reader.readexactly(content_len) if content_len > 0 else b""
                status_code, resp_obj = await self.handle_request(method, target, body)
            except Exception as exc:
                status_code, resp_obj = 500, {"error": str(exc)}

            resp_bytes = json.dumps(resp_obj).encode("utf-8")
            reason = {200: "OK", 201: "Created", 400: "Bad Request", 404: "Not Found"}.get(
                status_code, "Error"
            )
            header = (
                f"HTTP/1.1 {status_code} {reason}\r\n"
                f"Content-Type: application/json\r\n"
                f"Content-Length: {len(resp_bytes)}\r\n"
                f"Connection: close\r\n\r\n"
            ).encode("utf-8")
            writer.write(header + resp_bytes)
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(_client_cb, self._cfg.runner.host, self._cfg.runner.port)
        logger.info("RunnerService listening on http://%s:%d", self._cfg.runner.host, self._cfg.runner.port)
        sanitize_task = asyncio.create_task(self.discovery.sanitize_existing_aggregator_jobs())
        scheduler_task = asyncio.create_task(self.discovery.scheduler_loop())
        prep_task = asyncio.create_task(self._prep_worker_loop())
        try:
            async with server:
                await server.serve_forever()
        finally:
            sanitize_task.cancel()
            scheduler_task.cancel()
            prep_task.cancel()
            await asyncio.gather(sanitize_task, scheduler_task, prep_task, return_exceptions=True)


class RunnerClient:
    """Async HTTP client used by the Telegram controller to talk to RunnerService."""

    def __init__(self, base_url: str) -> None:
        self._base_url = base_url.rstrip("/")

    async def health(self) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{self._base_url}/health")
            r.raise_for_status()
            return r.json()

    async def get_menu_thread_id(self) -> int | None:
        data = await self.health()
        tid = data.get("menu_thread_id")
        return int(tid) if tid is not None else None

    async def set_menu_thread_id(self, thread_id: int) -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{self._base_url}/menu_thread", json={"thread_id": thread_id}
            )
            r.raise_for_status()

    async def get_deployments_thread_id(self) -> int | None:
        data = await self.health()
        tid = data.get("deployments_thread_id")
        return int(tid) if tid is not None else None

    async def set_deployments_state(
        self,
        *,
        thread_id: int | None = None,
        last_deployed_version: str | None = None,
    ) -> None:
        body: dict[str, object] = {}
        if thread_id is not None:
            body["thread_id"] = thread_id
        if last_deployed_version is not None:
            body["last_deployed_version"] = last_deployed_version
        if not body:
            return
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{self._base_url}/deployments_thread", json=body
            )
            r.raise_for_status()

    async def submit_agy_auth(self, code: str, auth_id: str = "") -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{self._base_url}/auth/submit",
                json={"code": code, "auth_id": auth_id},
            )
            if r.status_code >= 400:
                return {"ok": False, **(r.json() or {})}
            return {"ok": True, **(r.json() or {})}

    async def list_runs(self, limit: int = 10) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{self._base_url}/runs", params={"limit": limit})
            r.raise_for_status()
            return r.json()

    async def cancel_run(self, run_id: str) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/runs/{run_id}/cancel")
            r.raise_for_status()
            return r.json()

    async def scrap_run(self, run_id: str) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/runs/{run_id}/scrap")
            r.raise_for_status()
            return r.json()

    async def keep_run_in_bank(self, run_id: str) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/runs/{run_id}/keep_in_bank")
            r.raise_for_status()
            return r.json()

    async def prepare_run_kit(self, run_id: str) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/runs/{run_id}/kit")
            r.raise_for_status()
            return r.json()

    async def toggle_debug(self, enabled: bool | None = None) -> bool:
        body = {} if enabled is None else {"enabled": enabled}
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/debug", json=body)
            r.raise_for_status()
            return bool(r.json()["debug_mode"])

    async def get_provider(self, *, quota: bool = False, refresh: bool = False) -> dict:
        params: dict[str, str] = {}
        if quota:
            params["quota"] = "1"
        if refresh:
            params["refresh"] = "1"
        timeout = 25.0 if (quota or refresh) else 10.0
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(f"{self._base_url}/provider", params=params or None)
            r.raise_for_status()
            return r.json()

    async def set_provider(self, provider: str = "", reset: bool = False) -> dict:
        # A cold provider (e.g. logged-out agy) can burn a probe timeout, so allow 150s.
        async with httpx.AsyncClient(timeout=150.0) as client:
            r = await client.post(
                f"{self._base_url}/provider",
                json={"provider": provider, "reset": reset},
            )
            if r.status_code >= 400:
                return {"ok": False, **(r.json() or {})}
            return {"ok": True, **r.json()}

    async def get_browser(self) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{self._base_url}/browser")
            r.raise_for_status()
            return r.json()

    async def set_browser(self, browser_driver: str = "", reset: bool = False) -> dict:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{self._base_url}/browser",
                json={"browser_driver": browser_driver, "reset": reset},
            )
            if r.status_code >= 400:
                return {"ok": False, **(r.json() or {})}
            return {"ok": True, **r.json()}

    async def get_models(self, provider: str) -> dict:
        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.get(f"{self._base_url}/models", params={"provider": provider})
            r.raise_for_status()
            return r.json()

    async def set_model(self, provider: str, model: str) -> dict:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{self._base_url}/models",
                json={"provider": provider, "model": model},
            )
            if r.status_code >= 400:
                return {"ok": False, **(r.json() or {})}
            return {"ok": True, **r.json()}

    async def search_applications(self, query: str, limit: int = 5) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(
                f"{self._base_url}/applications/search",
                params={"q": query, "limit": str(limit)},
            )
            r.raise_for_status()
            return r.json()

    async def get_application(self, origin: str, item_id: str) -> dict | None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(
                f"{self._base_url}/applications/item",
                params={"origin": origin, "id": item_id},
            )
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return (r.json() or {}).get("item")

    async def get_email_settings(self) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{self._base_url}/email")
            r.raise_for_status()
            return r.json()

    async def set_target_email(self, target_email: str) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{self._base_url}/email", json={"target_email": target_email}
            )
            r.raise_for_status()
            return r.json()

    async def set_prospect_email(self, prospect_id: str, target_email: str) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{self._base_url}/prospects/{prospect_id}/email",
                json={"target_email": target_email},
            )
            r.raise_for_status()
            return r.json()

    async def create_prospect(
        self,
        chat_id: int,
        message_id: int,
        raw_text: str,
        url: str | None,
        target_email: str = "",
    ) -> str:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{self._base_url}/prospects",
                json={
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "raw_text": raw_text,
                    "url": url,
                    "target_email": target_email,
                },
            )
            r.raise_for_status()
            return str(r.json()["prospect_id"])

    async def start_run(
        self,
        prospect_id: str,
        track: str,
        target_email: str = "",
        mode: str = "kit",
    ) -> str:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{self._base_url}/runs",
                json={
                    "prospect_id": prospect_id,
                    "track": track,
                    "target_email": target_email,
                    "mode": mode,
                },
            )
            r.raise_for_status()
            return str(r.json()["run_id"])

    async def resume_run(self, run_id: str) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/runs/{run_id}/resume", json={})
            r.raise_for_status()
            return r.json()

    async def switch_run_email(self, run_id: str, target_email: str = "") -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{self._base_url}/runs/{run_id}/switch_email",
                json={"target_email": target_email},
            )
            r.raise_for_status()
            return r.json()

    async def mark_applied(self, run_id: str) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/runs/{run_id}/mark_applied", json={})
            r.raise_for_status()
            return r.json()

    async def get_run(self, run_id: str, since: int = 0) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{self._base_url}/runs/{run_id}", params={"since": since})
            r.raise_for_status()
            return r.json()

    async def send_answer(self, run_id: str, answer: str) -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/runs/{run_id}/answer", json={"answer": answer})
            r.raise_for_status()

    async def send_confirm(self, run_id: str, confirm: bool, feedback: str = "") -> None:
        body: dict[str, object] = {"confirm": confirm}
        if feedback.strip():
            body["feedback"] = feedback.strip()
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{self._base_url}/runs/{run_id}/confirm", json=body
            )
            r.raise_for_status()

    async def trigger_discovery(self, wait: bool = False) -> dict:
        timeout = 120.0 if wait else 10.0
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.post(f"{self._base_url}/discovery/run", json={"wait": wait})
            r.raise_for_status()
            return r.json()

    async def list_discovered_jobs(
        self,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
        min_score: int = 0,
    ) -> dict:
        params: dict[str, str | int] = {
            "limit": limit,
            "offset": offset,
            "min_score": min_score,
        }
        if status:
            params["status"] = status
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{self._base_url}/discovery/jobs", params=params)
            r.raise_for_status()
            return r.json()

    async def prepare_discovered_job(self, job_key: str, *, force: bool = False) -> dict:
        async with httpx.AsyncClient(timeout=240.0) as client:
            r = await client.post(
                f"{self._base_url}/discovery/jobs/{job_key}/prepare",
                json={"force": force},
            )
            r.raise_for_status()
            return r.json()

    async def prepare_prospect_kit(
        self,
        prospect_id: str,
        track: str,
        target_email: str = "",
    ) -> dict:
        async with httpx.AsyncClient(timeout=240.0) as client:
            r = await client.post(
                f"{self._base_url}/prospects/{prospect_id}/prepare_kit",
                json={"track": track, "target_email": target_email},
            )
            if r.status_code >= 400:
                try:
                    detail = r.json().get("error")
                except Exception:
                    detail = None
                if detail:
                    raise RuntimeError(str(detail))
                r.raise_for_status()
            return r.json()

    async def mark_discovered_applied(self, job_key: str) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/discovery/jobs/{job_key}/mark_applied")
            r.raise_for_status()
            return r.json()

    async def get_pending_alerts(self) -> list[dict]:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{self._base_url}/discovery/alerts")
            r.raise_for_status()
            return list(r.json().get("jobs", []))

    async def mark_discovered_alerted(self, job_key: str) -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/discovery/jobs/{job_key}/alerted")
            r.raise_for_status()

    async def dismiss_discovered_job(self, job_key: str) -> None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(f"{self._base_url}/discovery/jobs/{job_key}/dismiss")
            r.raise_for_status()

    async def apply_discovered_job(
        self,
        job_key: str,
        track: str,
        chat_id: int = 0,
        message_id: int = 0,
        target_email: str = "",
    ) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.post(
                f"{self._base_url}/discovery/jobs/{job_key}/apply",
                json={
                    "track": track,
                    "chat_id": chat_id,
                    "message_id": message_id,
                    "target_email": target_email,
                },
            )
            r.raise_for_status()
            return r.json()

    async def get_token_summary(self) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{self._base_url}/tokens/summary")
            r.raise_for_status()
            return r.json()

    async def get_token_history(
        self, mode: str = "calls", limit: int = 8, offset: int = 0
    ) -> dict:
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(
                f"{self._base_url}/tokens/history",
                params={"mode": mode, "limit": limit, "offset": offset},
            )
            r.raise_for_status()
            return r.json()
