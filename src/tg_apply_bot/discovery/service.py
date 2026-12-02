"""Periodic job discovery orchestrator building the SQLite job bank."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field

from tg_apply_bot.config import AppConfig
from tg_apply_bot.discovery.matcher import heuristic_score, passes_prefilter, score_candidate
from tg_apply_bot.discovery.sources import (
    fetch_all_sources,
    is_aggregator_url,
    resolve_candidates_original_urls,
)
from tg_apply_bot.facades.base import TailoringProvider
from tg_apply_bot.models import DiscoveredJobCandidate
from tg_apply_bot.store import JobStore
from tg_apply_bot.usage import reset_usage_context, set_usage_context

logger = logging.getLogger(__name__)


@dataclass
class DiscoveryCycleSummary:
    fetched: int = 0
    new_unseen: int = 0
    prefiltered: int = 0
    stored: int = 0
    matched_alertable: int = 0
    errors: list[str] = field(default_factory=list)
    duration_sec: float = 0.0

    def to_dict(self) -> dict:
        return {
            "fetched": self.fetched,
            "new_unseen": self.new_unseen,
            "prefiltered": self.prefiltered,
            "stored": self.stored,
            "matched_alertable": self.matched_alertable,
            "errors": self.errors,
            "duration_sec": round(self.duration_sec, 2),
        }


class DiscoveryService:
    """Polls job boards on a schedule, scores matches, and saves them to JobStore."""

    def __init__(self, cfg: AppConfig, store: JobStore, llm: TailoringProvider) -> None:
        self._cfg = cfg
        self._store = store
        self._llm = llm
        self._lock = asyncio.Lock()
        self._is_scanning = False

    @property
    def is_scanning(self) -> bool:
        return self._is_scanning

    def set_llm(self, llm: TailoringProvider) -> None:
        """Swap the provider used for scoring in subsequent cycles."""
        self._llm = llm

    def _load_achievements(self) -> str:
        path = self._cfg.candidate.achievements_path
        if path.exists():
            return path.read_text(encoding="utf-8")
        return ""

    async def run_once(self) -> DiscoveryCycleSummary:
        """Execute a single discovery + scoring cycle (serialized via lock)."""
        async with self._lock:
            self._is_scanning = True
            started = time.monotonic()
            summary = DiscoveryCycleSummary()
            try:
                candidates, errors = await fetch_all_sources(self._cfg.discovery)
                summary.fetched = len(candidates)
                summary.errors = errors

                unseen = [c for c in candidates if not self._store.has_discovered_job(c.job_key)]
                summary.new_unseen = len(unseen)

                filtered = [c for c in unseen if passes_prefilter(c, self._cfg.discovery)]
                resolved = await resolve_candidates_original_urls(filtered)
                ready = [c for c in resolved if not self._store.has_discovered_job(c.job_key)]
                summary.prefiltered = len(ready)

                achievements = self._load_achievements()
                sem = asyncio.Semaphore(2)
                llm_budget = self._cfg.discovery.max_llm_evals_per_cycle

                async def _eval_and_store(idx: int, cand) -> bool:
                    async with sem:
                        if idx < llm_budget:
                            tok = set_usage_context(
                                source_type="discovery",
                                label=f"{cand.company} — {cand.title}",
                            )
                            try:
                                result = await score_candidate(cand, self._cfg, self._llm, achievements)
                            finally:
                                reset_usage_context(tok)
                        else:
                            result = heuristic_score(cand, self._cfg.discovery)
                    inserted = self._store.upsert_discovered_job(
                        job_key=cand.job_key,
                        source=cand.source,
                        external_id=cand.external_id,
                        url=cand.url,
                        company=cand.company,
                        title=cand.title,
                        location=cand.location,
                        description=cand.description,
                        track=result.track,
                        match_score=result.score,
                        match_reason=result.reason,
                    )
                    if inserted:
                        summary.stored += 1
                    return inserted and result.score >= self._cfg.discovery.min_match_score

                flags = await asyncio.gather(*(_eval_and_store(i, c) for i, c in enumerate(ready)))
                summary.matched_alertable = sum(1 for ok in flags if ok)

                summary.duration_sec = time.monotonic() - started
                self._store.set_setting("last_discovery_at", str(time.time()))
                self._store.set_setting(
                    "last_discovery_summary",
                    (
                        f"fetched={summary.fetched}, new={summary.new_unseen}, "
                        f"saved={summary.stored}, matches={summary.matched_alertable}, "
                        f"errors={len(summary.errors)}"
                    ),
                )
                logger.info("Discovery cycle complete: %s", summary.to_dict())
                return summary
            finally:
                self._is_scanning = False

    async def sanitize_existing_aggregator_jobs(self, client=None) -> dict[str, int]:
        """Re-resolve or dismiss existing active bank jobs pointing to aggregators."""
        rows = [
            row
            for row in self._store.list_active_discovered_jobs()
            if is_aggregator_url(row.get("url") or "")
        ]
        if not rows:
            return {"checked": 0, "kept": 0, "resolved": 0, "dismissed": 0}

        cands = [
            DiscoveredJobCandidate(
                job_key=row["job_key"],
                source=row.get("source") or "",
                external_id=row.get("external_id") or "",
                url=row["url"],
                company=row.get("company") or "",
                title=row.get("title") or "",
                location=row.get("location") or "",
                description=row.get("description") or "",
            )
            for row in rows
        ]
        resolved_list = await resolve_candidates_original_urls(cands, client=client)
        by_identity: dict[tuple[str, str], DiscoveredJobCandidate] = {}
        by_key: dict[str, DiscoveredJobCandidate] = {}
        for item in resolved_list:
            by_key[item.job_key] = item
            if item.external_id:
                by_identity[(item.source, item.external_id)] = item

        kept = 0
        resolved = 0
        dismissed = 0
        for row in rows:
            match = by_key.get(row["job_key"])
            if match is None and row.get("external_id"):
                match = by_identity.get((row.get("source") or "", row["external_id"]))
            if match is None:
                if self._store.mark_discovered_status(row["job_key"], "dismissed"):
                    dismissed += 1
            elif match.url != row["url"]:
                if self._store.update_discovered_url(row["job_key"], match.url, match.job_key):
                    resolved += 1
            else:
                kept += 1

        stats = {"checked": len(rows), "kept": kept, "resolved": resolved, "dismissed": dismissed}
        logger.info("Sanitized existing aggregator jobs: %s", stats)
        return stats

    async def scheduler_loop(self) -> None:
        """Run discovery every `interval_hours` until cancelled."""
        if not self._cfg.discovery.enabled:
            logger.info("Job discovery is disabled in config.")
            return
        interval_sec = max(60.0, self._cfg.discovery.interval_hours * 3600.0)
        logger.info(
            "Discovery scheduler started (interval=%.2fh, min_score=%d)",
            self._cfg.discovery.interval_hours,
            self._cfg.discovery.min_match_score,
        )
        # Short initial delay so HTTP server is listening before first scan begins
        await asyncio.sleep(3.0)
        while True:
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Unhandled error in discovery cycle")
            await asyncio.sleep(interval_sec)
