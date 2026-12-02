"""Async job board and ATS API fetchers."""

from __future__ import annotations

import asyncio
import hashlib
import html
import html.parser
import logging
import re
import xml.etree.ElementTree as ET
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import httpx

from tg_apply_bot.config import DiscoveryConfig
from tg_apply_bot.models import DiscoveredJobCandidate

logger = logging.getLogger(__name__)

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "ref", "gh_src"}
_AGGREGATOR_HOSTS = {
    "arbeitnow.com",
    "remotive.com",
    "jobicy.com",
    "himalayas.app",
    "berlinstartupjobs.com",
    "indeed.com",
    "indeed.de",
    "glassdoor.com",
    "glassdoor.de",
    "stepstone.de",
    "stepstone.com",
    "xing.com",
    "ziprecruiter.com",
    "monster.com",
    "jooble.org",
    "talent.com",
    "adzuna.com",
    "adzuna.de",
    "welcometothejungle.com",
    "weworkremotely.com",
    "remoteok.com",
    "europeremotely.com",
    "germantechjobs.de",
    "linkedin.com",
}
_IGNORED_EXTERNAL_HOSTS = {
    "twitter.com",
    "x.com",
    "facebook.com",
    "instagram.com",
    "youtube.com",
    "tiktok.com",
    "t.me",
    "discord.gg",
    "discord.com",
    "github.com",
    "apple.com",
    "play.google.com",
    "apps.apple.com",
    "chrome.google.com",
}
_ATS_HOST_HINTS = (
    "greenhouse.io",
    "lever.co",
    "ashbyhq.com",
    "workable.com",
    "smartrecruiters.com",
    "myworkdayjobs.com",
    "personio.de",
    "personio.com",
    "recruitee.com",
    "bamboohr.com",
    "teamtailor.com",
    "pinpointhq.com",
    "rippling.com",
    "icims.com",
    "taleo.net",
    "join.com",
    "softgarden.io",
    "dvinci-hr.com",
    "jobvite.com",
    "jazzhr.com",
    "workday.com",
)


def strip_html(raw: str) -> str:
    """Convert HTML snippet to compact plain text."""
    if not raw:
        return ""
    unescaped = html.unescape(raw)
    no_tags = _TAG_RE.sub(" ", unescaped)
    return _WS_RE.sub(" ", no_tags).strip()


def normalize_url(url: str) -> str:
    """Strip tracking query params and fragments for stable deduplication."""
    parsed = urlparse(url.strip())
    kept_qs = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    cleaned = parsed._replace(
        scheme=(parsed.scheme or "https").lower(),
        netloc=parsed.netloc.lower(),
        path=parsed.path.rstrip("/") or "/",
        query=urlencode(kept_qs),
        fragment="",
    )
    return urlunparse(cleaned)


def make_job_key(url: str, fallback_source_id: str = "") -> str:
    target = normalize_url(url) if url else fallback_source_id
    return hashlib.sha256(target.encode("utf-8")).hexdigest()[:16]


async def fetch_greenhouse(client: httpx.AsyncClient, board: str) -> list[DiscoveredJobCandidate]:
    url = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs?content=true"
    resp = await client.get(url)
    if resp.status_code == 404:
        logger.debug("Greenhouse board not found: %s", board)
        return []
    resp.raise_for_status()
    jobs = resp.json().get("jobs", [])
    out: list[DiscoveredJobCandidate] = []
    for item in jobs:
        job_url = str(item.get("absolute_url") or "")
        ext_id = str(item.get("id") or job_url)
        if not job_url:
            continue
        loc = str((item.get("location") or {}).get("name") or "")
        out.append(
            DiscoveredJobCandidate(
                job_key=make_job_key(job_url, f"gh:{board}:{ext_id}"),
                source=f"greenhouse:{board}",
                external_id=ext_id,
                url=job_url,
                company=board.replace("-", " ").title(),
                title=str(item.get("title") or "").strip(),
                location=loc,
                description=strip_html(str(item.get("content") or ""))[:4000],
                remote="remote" in loc.lower(),
            )
        )
    return out


async def fetch_lever(client: httpx.AsyncClient, board: str) -> list[DiscoveredJobCandidate]:
    url = f"https://api.lever.co/v0/postings/{board}?mode=json"
    resp = await client.get(url)
    if resp.status_code == 404:
        logger.debug("Lever board not found: %s", board)
        return []
    resp.raise_for_status()
    items = resp.json()
    if not isinstance(items, list):
        return []
    out: list[DiscoveredJobCandidate] = []
    for item in items:
        job_url = str(item.get("hostedUrl") or item.get("applyUrl") or "")
        ext_id = str(item.get("id") or job_url)
        if not job_url:
            continue
        cats = item.get("categories") or {}
        loc = str(cats.get("location") or "")
        workplace = str(item.get("workplaceType") or "").lower()
        desc = strip_html(str(item.get("descriptionPlain") or item.get("description") or ""))
        out.append(
            DiscoveredJobCandidate(
                job_key=make_job_key(job_url, f"lever:{board}:{ext_id}"),
                source=f"lever:{board}",
                external_id=ext_id,
                url=job_url,
                company=board.replace("-", " ").title(),
                title=str(item.get("text") or "").strip(),
                location=loc,
                description=desc[:4000],
                remote=(workplace == "remote" or "remote" in loc.lower()),
            )
        )
    return out


async def fetch_ashby(client: httpx.AsyncClient, board: str) -> list[DiscoveredJobCandidate]:
    url = f"https://api.ashbyhq.com/posting-api/job-board/{board}"
    resp = await client.get(url)
    if resp.status_code == 404:
        logger.debug("Ashby board not found: %s", board)
        return []
    resp.raise_for_status()
    items = resp.json().get("jobs", [])
    out: list[DiscoveredJobCandidate] = []
    for item in items:
        job_url = str(item.get("jobUrl") or item.get("applyUrl") or "")
        ext_id = str(item.get("id") or job_url)
        if not job_url:
            continue
        loc = str(item.get("location") or "")
        workplace = str(item.get("workplaceType") or "").strip().lower()
        is_remote = (
            workplace == "remote"
            or (bool(item.get("isRemote")) and workplace not in {"hybrid", "onsite", "on-site"})
            or "remote" in loc.lower()
        )
        desc = strip_html(str(item.get("descriptionPlain") or item.get("descriptionHtml") or ""))
        out.append(
            DiscoveredJobCandidate(
                job_key=make_job_key(job_url, f"ashby:{board}:{ext_id}"),
                source=f"ashby:{board}",
                external_id=ext_id,
                url=job_url,
                company=board.replace("-", " ").title(),
                title=str(item.get("title") or "").strip(),
                location=loc,
                description=desc[:4000],
                remote=is_remote,
            )
        )
    return out


async def fetch_arbeitnow(client: httpx.AsyncClient) -> list[DiscoveredJobCandidate]:
    resp = await client.get("https://www.arbeitnow.com/api/job-board-api")
    resp.raise_for_status()
    items = resp.json().get("data", [])
    out: list[DiscoveredJobCandidate] = []
    for item in items:
        job_url = str(item.get("url") or "")
        ext_id = str(item.get("slug") or job_url)
        if not job_url:
            continue
        loc = str(item.get("location") or "")
        out.append(
            DiscoveredJobCandidate(
                job_key=make_job_key(job_url, f"arbeitnow:{ext_id}"),
                source="arbeitnow",
                external_id=ext_id,
                url=job_url,
                company=str(item.get("company_name") or "Unknown").strip(),
                title=str(item.get("title") or "").strip(),
                location=loc,
                description=strip_html(str(item.get("description") or ""))[:4000],
                remote=bool(item.get("remote")),
            )
        )
    return out


async def fetch_remotive(client: httpx.AsyncClient) -> list[DiscoveredJobCandidate]:
    resp = await client.get("https://remotive.com/api/remote-jobs?category=software-dev")
    resp.raise_for_status()
    items = resp.json().get("jobs", [])
    out: list[DiscoveredJobCandidate] = []
    for item in items:
        job_url = str(item.get("url") or "")
        ext_id = str(item.get("id") or job_url)
        if not job_url:
            continue
        loc = str(item.get("candidate_required_location") or "Remote")
        out.append(
            DiscoveredJobCandidate(
                job_key=make_job_key(job_url, f"remotive:{ext_id}"),
                source="remotive",
                external_id=ext_id,
                url=job_url,
                company=str(item.get("company_name") or "Unknown").strip(),
                title=str(item.get("title") or "").strip(),
                location=loc,
                description=strip_html(str(item.get("description") or ""))[:4000],
                remote=True,
            )
        )
    return out


async def fetch_jobicy(client: httpx.AsyncClient) -> list[DiscoveredJobCandidate]:
    resp = await client.get("https://jobicy.com/api/v2/remote-jobs?count=50&tag=engineering")
    resp.raise_for_status()
    items = resp.json().get("jobs", [])
    out: list[DiscoveredJobCandidate] = []
    for item in items:
        job_url = str(item.get("url") or "")
        ext_id = str(item.get("id") or job_url)
        if not job_url:
            continue
        loc = str(item.get("jobGeo") or "Remote")
        out.append(
            DiscoveredJobCandidate(
                job_key=make_job_key(job_url, f"jobicy:{ext_id}"),
                source="jobicy",
                external_id=ext_id,
                url=job_url,
                company=str(item.get("companyName") or "Unknown").strip(),
                title=str(item.get("jobTitle") or "").strip(),
                location=loc,
                description=strip_html(str(item.get("jobDescription") or item.get("jobExcerpt") or ""))[:4000],
                remote=True,
            )
        )
    return out


async def fetch_himalayas(client: httpx.AsyncClient) -> list[DiscoveredJobCandidate]:
    resp = await client.get("https://himalayas.app/jobs/api?limit=50")
    resp.raise_for_status()
    items = resp.json().get("jobs", [])
    out: list[DiscoveredJobCandidate] = []
    for item in items:
        job_url = str(item.get("applicationLink") or item.get("guid") or "")
        ext_id = str(item.get("guid") or job_url)
        if not job_url:
            continue
        locs = item.get("locationRestrictions") or []
        loc = ", ".join(str(x) for x in locs) if isinstance(locs, list) and locs else "Remote"
        out.append(
            DiscoveredJobCandidate(
                job_key=make_job_key(job_url, f"himalayas:{ext_id}"),
                source="himalayas",
                external_id=ext_id,
                url=job_url,
                company=str(item.get("companyName") or "Unknown").strip(),
                title=str(item.get("title") or "").strip(),
                location=loc,
                description=strip_html(str(item.get("description") or item.get("excerpt") or ""))[:4000],
                remote=True,
            )
        )
    return out


async def fetch_berlinstartupjobs(client: httpx.AsyncClient) -> list[DiscoveredJobCandidate]:
    resp = await client.get("https://berlinstartupjobs.com/engineering/feed/")
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    out: list[DiscoveredJobCandidate] = []
    for item in root.findall("./channel/item"):
        title_raw = (item.findtext("title") or "").strip()
        job_url = (item.findtext("link") or "").strip()
        if not job_url or not title_raw:
            continue
        # Titles on BSJ are often "Role // Company" or "Company – Role"
        company = "Berlin Startup"
        title = title_raw
        for sep in (" // ", " – ", " - "):
            if sep in title_raw:
                left, right = title_raw.split(sep, 1)
                if sep == " // ":
                    title, company = left.strip(), right.strip()
                else:
                    company, title = left.strip(), right.strip()
                break
        desc = strip_html(item.findtext("description") or "")
        out.append(
            DiscoveredJobCandidate(
                job_key=make_job_key(job_url, f"bsj:{job_url}"),
                source="berlinstartupjobs",
                external_id=job_url,
                url=job_url,
                company=company,
                title=title,
                location="Berlin, Germany",
                description=desc[:4000],
                remote="remote" in desc.lower(),
            )
        )
    return out


_LINKEDIN_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
_LINKEDIN_JOB_ID_RE = re.compile(r"urn:li:jobPosting:(\d+)")
_LINKEDIN_VIEW_ID_RE = re.compile(r"/jobs/view/(?:[^/?#]*-)?(\d+)")
_LINKEDIN_DESC_RE = re.compile(
    r'<div[^>]*class="[^"]*show-more-less-html__markup[^"]*"[^>]*>(.*?)</div>',
    re.S | re.I,
)
_LINKEDIN_APPLY_URL_CODE_RE = re.compile(
    r'<code[^>]*\bid=["\']applyUrl["\'][^>]*>\s*<!--\s*"?(https?://[^"\s<>]+)"?\s*-->\s*</code>',
    re.S | re.I,
)
_LINKEDIN_EXTERNAL_APPLY_HREF_RE = re.compile(
    r'href=["\'](https?://[^"\']*linkedin\.com/jobs/view/externalApply/[^"\']+)["\']',
    re.I,
)
_LINKEDIN_APPLY_BTN_HREF_RE = re.compile(
    r'<a[^>]*class="[^"]*apply-button[^"]*"[^>]*href=["\'](https?://[^"\']+)["\']',
    re.I,
)


class _LinkedInSearchParser(html.parser.HTMLParser):
    """Parse LinkedIn guest job search HTML cards into raw job dicts."""

    def __init__(self) -> None:
        super().__init__()
        self.cards: list[dict[str, str]] = []
        self._in_card = False
        self._card_depth = 0
        self._current: dict[str, str] = {}
        self._capture_field: str | None = None
        self._capture_depth = 0
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        d = {k.lower(): (v or "") for k, v in attrs}
        cls = d.get("class", "")
        if not self._in_card and tag == "div" and "base-search-card" in cls:
            self._in_card = True
            self._card_depth = 1
            self._current = {"urn": d.get("data-entity-urn", "")}
            return
        if not self._in_card:
            return
        if tag == "div":
            self._card_depth += 1
        if tag == "a" and "base-card__full-link" in cls and d.get("href"):
            self._current["href"] = d["href"].strip()
        if self._capture_field is None:
            if tag == "h3" and "base-search-card__title" in cls:
                self._capture_field = "title"
                self._capture_depth = 1
                self._buf = []
            elif tag == "h4" and "base-search-card__subtitle" in cls:
                self._capture_field = "company"
                self._capture_depth = 1
                self._buf = []
            elif tag == "span" and "job-search-card__location" in cls:
                self._capture_field = "location"
                self._capture_depth = 1
                self._buf = []
        elif tag in {"h3", "h4", "span"}:
            self._capture_depth += 1

    def handle_data(self, data: str) -> None:
        if self._capture_field is not None:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if not self._in_card:
            return
        if self._capture_field is not None and tag in {"h3", "h4", "span"}:
            self._capture_depth -= 1
            if self._capture_depth <= 0:
                self._current[self._capture_field] = _WS_RE.sub(" ", "".join(self._buf)).strip()
                self._capture_field = None
                self._buf = []
        if tag == "div":
            self._card_depth -= 1
            if self._card_depth <= 0:
                self.cards.append(self._current)
                self._in_card = False
                self._current = {}


def parse_linkedin_search_html(html_text: str) -> list[DiscoveredJobCandidate]:
    """Parse LinkedIn guest search HTML into DiscoveredJobCandidate entries."""
    parser = _LinkedInSearchParser()
    try:
        parser.feed(html_text)
    except Exception:
        return []

    out: list[DiscoveredJobCandidate] = []
    seen_ids: set[str] = set()
    for card in parser.cards:
        title = card.get("title", "").strip()
        if not title:
            continue
        urn = card.get("urn", "")
        href = html.unescape(card.get("href", "")).strip()
        job_id = ""
        if m := _LINKEDIN_JOB_ID_RE.search(urn):
            job_id = m.group(1)
        elif m := _LINKEDIN_VIEW_ID_RE.search(href):
            job_id = m.group(1)
        if not job_id or job_id in seen_ids:
            continue
        seen_ids.add(job_id)

        job_url = f"https://www.linkedin.com/jobs/view/{job_id}"
        company = card.get("company", "").strip() or "Unknown"
        loc = card.get("location", "").strip()
        out.append(
            DiscoveredJobCandidate(
                job_key=make_job_key(job_url, f"linkedin:{job_id}"),
                source="linkedin",
                external_id=job_id,
                url=job_url,
                company=company,
                title=title,
                location=loc,
                description="",
                remote="remote" in f"{title} {loc}".lower(),
            )
        )
    return out


def _extract_linkedin_description(page_html: str) -> str:
    """Extract job description text from a LinkedIn guest job detail page."""
    m = _LINKEDIN_DESC_RE.search(page_html)
    if not m:
        return ""
    return strip_html(m.group(1))[:4000]


def _unwrap_linkedin_external_url(raw_url: str) -> str:
    """Extract the target URL from a LinkedIn externalApply wrapper when present."""
    cleaned = html.unescape(raw_url).strip()
    parsed = urlparse(cleaned)
    if _host_matches((parsed.hostname or "").lower(), "linkedin.com"):
        for k, v in parse_qsl(parsed.query, keep_blank_values=False):
            if k.lower() == "url" and v.startswith(("http://", "https://")):
                return v
    return cleaned


def _extract_linkedin_apply_info(page_html: str) -> tuple[bool, str | None]:
    """Return (is_easy_apply, external_apply_url) from a LinkedIn guest jobPosting page."""
    if m := _LINKEDIN_APPLY_URL_CODE_RE.search(page_html):
        return False, _unwrap_linkedin_external_url(m.group(1))
    if m := _LINKEDIN_EXTERNAL_APPLY_HREF_RE.search(page_html):
        return False, _unwrap_linkedin_external_url(m.group(1))
    if m := _LINKEDIN_APPLY_BTN_HREF_RE.search(page_html):
        href = _unwrap_linkedin_external_url(m.group(1))
        if not _host_matches(_extract_host(href), "linkedin.com"):
            return False, href

    # Strip the job description body so prose like "easy apply process" cannot spoof Easy Apply.
    chrome_html = _LINKEDIN_DESC_RE.sub("", page_html).lower()
    if any(
        bad in chrome_html
        for bad in (
            'data-is-offsite-apply="true"',
            "externalapply",
            "offsite-apply",
            "apply-link-offsite",
        )
    ):
        return False, None
    if any(
        marker in chrome_html
        for marker in (
            "easy apply",
            "easy_apply",
            "easy-apply",
            "onsiteapply",
            "onsite-apply",
            'data-is-offsite-apply="false"',
        )
    ):
        return True, None
    return False, None


async def fetch_linkedin(
    client: httpx.AsyncClient,
    cfg: DiscoveryConfig,
) -> list[DiscoveredJobCandidate]:
    """Fetch job postings from LinkedIn's public guest search endpoint."""
    queries = [q.strip() for q in cfg.linkedin_queries if q.strip()]
    locations = [loc.strip() for loc in cfg.linkedin_locations if loc.strip()] or ["Germany"]
    if not queries:
        return []

    out: list[DiscoveredJobCandidate] = []
    seen_keys: set[str] = set()
    first = True
    for query in queries:
        for loc in locations:
            if not first and cfg.linkedin_request_delay_sec > 0:
                await asyncio.sleep(cfg.linkedin_request_delay_sec)
            first = False

            params = {
                "keywords": query,
                "location": loc,
                "start": "0",
            }
            if cfg.linkedin_time_filter:
                params["f_TPR"] = cfg.linkedin_time_filter
            resp = await client.get(
                "https://www.linkedin.com/jobs-guest/jobs/api/seeMoreJobPostings/search",
                params=params,
                headers=_LINKEDIN_HEADERS,
            )
            if resp.status_code in {429, 999}:
                logger.warning(
                    "LinkedIn guest search rate-limited (HTTP %s); returning %d collected jobs",
                    resp.status_code,
                    len(out),
                )
                return out
            resp.raise_for_status()
            for cand in parse_linkedin_search_html(resp.text):
                if cand.job_key not in seen_keys:
                    seen_keys.add(cand.job_key)
                    out.append(cand)
    return out


async def fetch_all_sources(
    cfg: DiscoveryConfig,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[DiscoveredJobCandidate], list[str]]:
    """Fetch jobs from all configured sources concurrently, isolating per-source errors."""
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            timeout=20.0,
            follow_redirects=True,
            headers={"User-Agent": "tg-apply-bot/0.1 (job-discovery)"},
        )

    tasks: list[tuple[str, object]] = []
    for board in cfg.greenhouse_boards:
        tasks.append((f"greenhouse:{board}", fetch_greenhouse(client, board)))
    for board in cfg.lever_boards:
        tasks.append((f"lever:{board}", fetch_lever(client, board)))
    for board in cfg.ashby_boards:
        tasks.append((f"ashby:{board}", fetch_ashby(client, board)))
    if cfg.enable_arbeitnow:
        tasks.append(("arbeitnow", fetch_arbeitnow(client)))
    if cfg.enable_remotive:
        tasks.append(("remotive", fetch_remotive(client)))
    if cfg.enable_jobicy:
        tasks.append(("jobicy", fetch_jobicy(client)))
    if cfg.enable_himalayas:
        tasks.append(("himalayas", fetch_himalayas(client)))
    if cfg.enable_berlinstartupjobs:
        tasks.append(("berlinstartupjobs", fetch_berlinstartupjobs(client)))
    if cfg.enable_linkedin:
        tasks.append(("linkedin", fetch_linkedin(client, cfg)))

    try:
        results = await asyncio_gather_labeled(tasks)
    finally:
        if owns_client:
            await client.aclose()

    candidates: list[DiscoveredJobCandidate] = []
    errors: list[str] = []
    seen_keys: set[str] = set()
    for name, res in results:
        if isinstance(res, Exception):
            errors.append(f"{name}: {res}")
            logger.warning("Discovery source %s failed: %s", name, res)
            continue
        for c in res:
            if c.job_key not in seen_keys:
                seen_keys.add(c.job_key)
                candidates.append(c)
    return candidates, errors


async def asyncio_gather_labeled(tasks: list[tuple[str, object]]) -> list[tuple[str, object]]:
    coros = [coro for _, coro in tasks]
    raw_results = await asyncio.gather(*coros, return_exceptions=True)
    return [(name, res) for (name, _), res in zip(tasks, raw_results, strict=True)]


def _host_matches(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def _extract_host(url: str) -> str:
    return (urlparse(url.strip()).hostname or "").lower()


def is_aggregator_url(url: str) -> bool:
    """Return True when the URL belongs to a known job aggregator domain."""
    host = _extract_host(url)
    return any(_host_matches(host, d) for d in _AGGREGATOR_HOSTS)


def is_allowed_job_url(url: str, *, context_text: str = "") -> bool:
    """Allow direct company/ATS URLs, join.com, and LinkedIn Easy Apply only."""
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return False
    host = (parsed.hostname or "").lower()
    if any(_host_matches(host, d) for d in _IGNORED_EXTERNAL_HOSTS):
        return False
    if _host_matches(host, "join.com"):
        return True
    if _host_matches(host, "linkedin.com"):
        hay = f"{url} {context_text}".lower()
        return "easy apply" in hay or "easy_apply" in hay
    if any(_host_matches(host, d) for d in _AGGREGATOR_HOSTS):
        return False
    return True


class _ApplyLinkParser(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str, str]] = []
        self._href: str | None = None
        self._meta = ""
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        d = {k.lower(): (v or "") for k, v in attrs}
        href = d.get("href", "").strip()
        if not href:
            return
        self._href = href
        self._meta = " ".join(
            [d.get("class", ""), d.get("id", ""), d.get("rel", ""), d.get("target", "")]
        )
        self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            label = _WS_RE.sub(" ", "".join(self._text)).strip()
            self.links.append((self._href, label, self._meta))
            self._href = None


def extract_apply_candidates_from_html(base_url: str, page_html: str) -> list[str]:
    """Extract likely outbound application URLs from an aggregator job page."""
    parser = _ApplyLinkParser()
    try:
        parser.feed(page_html)
    except Exception:
        return []

    base_host = _extract_host(base_url)
    base_norm = normalize_url(base_url)
    scored: list[tuple[int, str]] = []
    seen: set[str] = set()

    for raw_href, label, meta in parser.links:
        if raw_href.startswith(("#", "mailto:", "javascript:", "tel:")):
            continue
        abs_url = urljoin(base_url, raw_href)
        parsed = urlparse(abs_url)
        if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
            continue
        norm = normalize_url(abs_url)
        if norm == base_norm or norm in seen:
            continue
        seen.add(norm)

        host = (parsed.hostname or "").lower()
        path_lower = parsed.path.lower()
        if any(_host_matches(host, d) for d in _IGNORED_EXTERNAL_HOSTS):
            continue
        if any(bad in path_lower for bad in ("/terms", "/privacy", "/cookie", "/blog/")):
            continue

        hay = f"{label} {meta}".lower()
        score = 0
        if any(_host_matches(host, hint) for hint in _ATS_HOST_HINTS):
            score += 5
        if any(k in hay for k in ("apply", "bewerb", "company portal", "external")) or "/apply" in path_lower:
            score += 3
        if "_blank" in meta.lower() or "noopener" in meta.lower():
            score += 2
        if host and base_host and host != base_host:
            score += 1
        if score >= 3:
            scored.append((score, abs_url))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [url for _, url in scored]


async def resolve_original_job_url(
    client: httpx.AsyncClient, cand: DiscoveredJobCandidate
) -> str | None:
    """Resolve an aggregator job URL to the original company/ATS URL, or return None."""
    if is_allowed_job_url(cand.url, context_text=cand.description):
        return normalize_url(cand.url)
    if not is_aggregator_url(cand.url):
        return None

    host = _extract_host(cand.url)
    probe_urls: list[str] = []
    if _host_matches(host, "arbeitnow.com"):
        probe_urls.append(cand.url.rstrip("/") + "/apply")
    probe_urls.append(cand.url)

    for probe in probe_urls:
        try:
            resp = await client.get(probe, follow_redirects=True)
        except Exception as exc:
            logger.debug("Aggregator link probe failed for %s: %s", probe, exc)
            continue
        if resp.status_code >= 400:
            continue
        final_url = str(resp.url)
        if is_allowed_job_url(final_url, context_text=f"{cand.description} {resp.text[:4000]}"):
            return normalize_url(final_url)

        for candidate_href in extract_apply_candidates_from_html(final_url, resp.text)[:3]:
            if is_allowed_job_url(candidate_href, context_text=cand.description):
                return normalize_url(candidate_href)
            if is_aggregator_url(candidate_href):
                try:
                    r2 = await client.get(candidate_href, follow_redirects=True)
                except Exception:
                    continue
                if r2.status_code < 400:
                    r2_final = str(r2.url)
                    if is_allowed_job_url(r2_final, context_text=f"{cand.description} {r2.text[:4000]}"):
                        return normalize_url(r2_final)
    return None


async def resolve_candidates_original_urls(
    candidates: list[DiscoveredJobCandidate],
    client: httpx.AsyncClient | None = None,
) -> list[DiscoveredJobCandidate]:
    """Filter candidates to those with verified non-aggregator (or join.com/LinkedIn Easy Apply) URLs."""
    if not candidates:
        return []
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            timeout=12.0,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"},
        )

    sem = asyncio.Semaphore(4)

    async def _resolve_linkedin(cand: DiscoveredJobCandidate) -> DiscoveredJobCandidate | None:
        job_id = cand.external_id if cand.external_id.isdigit() else ""
        if not job_id:
            if m := _LINKEDIN_VIEW_ID_RE.search(cand.url):
                job_id = m.group(1)
        if not job_id:
            return None

        detail_url = f"https://www.linkedin.com/jobs-guest/jobs/api/jobPosting/{job_id}"
        try:
            resp = await client.get(detail_url, headers=_LINKEDIN_HEADERS)
        except Exception as exc:
            logger.debug("LinkedIn detail fetch failed for %s: %s", job_id, exc)
            return None
        if resp.status_code >= 400:
            return None

        updates: dict[str, object] = {}
        if not cand.description:
            desc = _extract_linkedin_description(resp.text)
            if desc:
                updates["description"] = desc
                if not cand.remote and "remote" in desc.lower():
                    updates["remote"] = True

        is_easy_apply, external_url = _extract_linkedin_apply_info(resp.text)
        if is_easy_apply:
            return cand.model_copy(update=updates) if updates else cand
        if not external_url:
            return None

        target_url = _unwrap_linkedin_external_url(external_url)
        if _host_matches(_extract_host(target_url), "linkedin.com"):
            try:
                ext_resp = await client.get(target_url, headers=_LINKEDIN_HEADERS, follow_redirects=True)
                if ext_resp.status_code < 400:
                    target_url = _unwrap_linkedin_external_url(str(ext_resp.url))
            except Exception as exc:
                logger.debug("LinkedIn externalApply probe failed for %s: %s", target_url, exc)
                return None

        resolved_url: str | None = None
        if is_allowed_job_url(target_url):
            resolved_url = normalize_url(target_url)
        elif is_aggregator_url(target_url) and not _host_matches(_extract_host(target_url), "linkedin.com"):
            resolved_url = await resolve_original_job_url(
                client, cand.model_copy(update={"url": target_url})
            )

        if not resolved_url:
            return None

        updates["url"] = resolved_url
        updates["job_key"] = make_job_key(resolved_url, f"{cand.source}:{cand.external_id}")
        return cand.model_copy(update=updates)

    async def _resolve_one(cand: DiscoveredJobCandidate) -> DiscoveredJobCandidate | None:
        if cand.source == "linkedin" or _host_matches(_extract_host(cand.url), "linkedin.com"):
            async with sem:
                return await _resolve_linkedin(cand)
        if is_allowed_job_url(cand.url, context_text=cand.description):
            return cand
        async with sem:
            resolved = await resolve_original_job_url(client, cand)
        if not resolved:
            return None
        if resolved == normalize_url(cand.url):
            return cand
        return cand.model_copy(
            update={
                "url": resolved,
                "job_key": make_job_key(resolved, f"{cand.source}:{cand.external_id}"),
            }
        )

    try:
        resolved_list = await asyncio.gather(*(_resolve_one(c) for c in candidates))
    finally:
        if owns_client:
            await client.aclose()

    out: list[DiscoveredJobCandidate] = []
    seen_keys: set[str] = set()
    for item in resolved_list:
        if item is None or item.job_key in seen_keys:
            continue
        seen_keys.add(item.job_key)
        out.append(item)
    return out
