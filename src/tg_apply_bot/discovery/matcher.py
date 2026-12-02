"""Deterministic pre-filtering and LLM-backed job relevance scoring."""

from __future__ import annotations

import logging
import re
from urllib.parse import urlparse

from tg_apply_bot.config import AppConfig, DiscoveryConfig
from tg_apply_bot.facades.base import TailoringProvider
from tg_apply_bot.models import DiscoveredJobCandidate, JobMatchScore

logger = logging.getLogger(__name__)

_ANDROID_HINTS = ("android", "kotlin", "jetpack compose", "kmp", "kotlin multiplatform", "mobile")
_PLATFORM_HINTS = (
    "platform",
    "devops",
    "sre",
    "site reliability",
    "kubernetes",
    "k8s",
    "terraform",
    "infrastructure",
    "cloud engineer",
    "ci/cd",
)
_US_ONLY_HINTS = ("us only", "usa only", "united states only", "north america only", "americas only", "est/pst")
_EU_FRIENDLY_HINTS = ("europe", "eu", "emea", "germany", "deutschland", "berlin", "worldwide", "anywhere", "global")
_NON_EU_LOCATION_HINTS = (
    "us",
    "usa",
    "u.s.",
    "united states",
    "north america",
    "americas",
    "canada",
    "latam",
    "apac",
    "california",
    "new york",
    "texas",
    "washington",
    "massachusetts",
    "illinois",
    "colorado",
    "florida",
    "georgia",
    "san francisco",
    "foster city",
    "palo alto",
    "mountain view",
    "menlo park",
    "los angeles",
    "san jose",
    "san mateo",
    "seattle",
    "austin",
    "boston",
    "chicago",
    "toronto",
    "vancouver",
    "sydney",
    "melbourne",
    "singapore",
    "tokyo",
    "bangalore",
    "india",
    "brazil",
    "mexico",
)
_US_STATE_CODE_RE = re.compile(r",\s*(?:ca|ny|tx|wa|ma|il|co|fl|ga|nc|va|nj|pa|az|or|ut)\b")
_AGGREGATOR_HOSTS = (
    "arbeitnow.com",
    "arbeitnow.ch",
    "jobicy.com",
    "remotive.com",
    "himalayas.app",
    "berlinstartupjobs.com",
    "welcometothejungle.com",
    "jooble.org",
    "indeed.com",
    "stepstone.de",
    "glassdoor.com",
    "ziprecruiter.com",
    "talent.com",
)


def is_aggregator_url(url: str) -> bool:
    """Return True if the job URL points to a job aggregator rather than an original ATS/company page."""
    try:
        host = (urlparse(url).hostname or "").lower()
    except Exception:
        return False
    if host.startswith("arbeitnow.") or ".arbeitnow." in host:
        return True
    return any(host == agg or host.endswith(f".{agg}") for agg in _AGGREGATOR_HOSTS)


def _contains_term(text: str, term: str) -> bool:
    t = term.strip().lower()
    if not t:
        return False
    if " " in t or "/" in t or "+" in t:
        return t in text
    return re.search(rf"\b{re.escape(t)}\b", text) is not None


def is_location_compatible(job: DiscoveredJobCandidate, allowed_locations: list[str]) -> bool:
    if not allowed_locations:
        return True
    loc_lower = (job.location or "").lower().strip()
    has_eu_hint = any(_contains_term(loc_lower, good) for good in _EU_FRIENDLY_HINTS)
    if any(_contains_term(loc_lower, bad) for bad in _US_ONLY_HINTS) and not has_eu_hint:
        return False

    allowed_lower = [loc.lower() for loc in allowed_locations]
    if not loc_lower:
        return True
    if job.remote and "remote" in allowed_lower:
        # Reject remote jobs anchored to non-EU countries, states, or cities (e.g. "Remote - US", "San Francisco, CA")
        is_non_eu = bool(_US_STATE_CODE_RE.search(loc_lower)) or any(
            _contains_term(loc_lower, x) for x in _NON_EU_LOCATION_HINTS
        )
        if is_non_eu and not has_eu_hint:
            return False
        return True
    return any(_contains_term(loc_lower, loc) for loc in allowed_lower)


def passes_prefilter(job: DiscoveredJobCandidate, cfg: DiscoveryConfig) -> bool:
    if is_aggregator_url(job.url):
        return False
    title_lower = job.title.lower()
    if any(_contains_term(title_lower, kw) for kw in cfg.exclude_keywords):
        return False

    if not is_location_compatible(job, cfg.locations):
        return False

    if cfg.include_keywords:
        haystack = f"{job.title}\n{job.description[:1500]}".lower()
        if not any(_contains_term(haystack, kw) for kw in cfg.include_keywords):
            return False

    return True


def infer_track(job: DiscoveredJobCandidate) -> str:
    title_lower = job.title.lower()
    if any(h in title_lower for h in _ANDROID_HINTS):
        return "android"
    if any(h in title_lower for h in _PLATFORM_HINTS):
        return "platform"
    return "backend"


def heuristic_score(job: DiscoveredJobCandidate, cfg: DiscoveryConfig) -> JobMatchScore:
    title_lower = job.title.lower()
    track = infer_track(job)
    title_hits = sum(1 for kw in cfg.include_keywords if _contains_term(title_lower, kw))
    if title_hits >= 2:
        score = 80
        reason = f"Strong title keyword match ({track}); location: {job.location or 'unspecified'}."
    elif title_hits == 1:
        score = 70
        reason = f"Title matches target {track} stack; location: {job.location or 'unspecified'}."
    else:
        score = 52
        reason = f"Description matches target keywords ({track}); review title fit."
    return JobMatchScore(score=score, track=track, reason=reason)  # type: ignore[arg-type]


async def score_candidate(
    job: DiscoveredJobCandidate,
    cfg: AppConfig,
    llm: TailoringProvider,
    achievements: str,
) -> JobMatchScore:
    if not cfg.discovery.use_llm_scoring:
        return heuristic_score(job, cfg.discovery)
    try:
        return await llm.score_job(job, cfg.candidate, achievements)
    except NotImplementedError:
        return heuristic_score(job, cfg.discovery)
    except Exception as exc:
        logger.warning("LLM scoring failed for %s (%s); using heuristic fallback", job.url, exc)
        return heuristic_score(job, cfg.discovery)
