"""Lightweight application form inspector for extracting required prose questions."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import httpx

logger = logging.getLogger(__name__)

_STANDARD_FIELD_RE = re.compile(
    r"\b("
    r"first\s*name|last\s*name|full\s*name|surname|given\s*name|preferred\s*name|"
    r"e-?mail|phone|mobile|telephone|cell|"
    r"resume|cv|curriculum\s*vitae|cover\s*letter|"
    r"linkedin|github|gitlab|portfolio|website|personal\s*site|blog|url|"
    r"address|street|city|state|province|postal|zip|country|location|"
    r"salary|compensation|pay\s*expectation|desired\s*pay|"
    r"notice\s*period|start\s*date|earliest\s*start|available|"
    r"visa|sponsorship|work\s*authorization|authorized\s*to\s*work|right\s*to\s*work|"
    r"gender|pronouns|race|ethnicity|veteran|disability|demographic|eeo|"
    r"heard\s*about|how\s*did\s*you\s*hear|referral|referred\s*by"
    r")\b",
    re.IGNORECASE,
)

_PROSE_CUE_RE = re.compile(
    r"\b("
    r"tell\s+us|describe|explain|why|what|how|share|elaborate|"
    r"example|incident|feature|project|challenge|motivation|interest|"
    r"experience\s+with|proud\s+of|accomplishment|built|designed|architected"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class FormQuestion:
    """A single open-ended question extracted from an application form."""

    label: str
    required: bool = True
    field_type: str = "textarea"
    max_length: int | None = None


def clean_question_label(raw: str) -> str:
    """Normalize whitespace and trailing required markers from a field label."""
    text = re.sub(r"\s+", " ", (raw or "")).strip()
    text = re.sub(r"\s*\*+\s*$", "", text).strip()
    return text


def is_prose_question(label: str, field_type: str = "textarea", required: bool = True) -> bool:
    """Return True if a form field looks like an open-ended prose question."""
    cleaned = clean_question_label(label)
    if len(cleaned) < 6:
        return False
    if _STANDARD_FIELD_RE.search(cleaned):
        return False
    ftype = field_type.lower()
    if ftype in {"textarea", "long_text"}:
        return True
    if not required:
        return False
    return "?" in cleaned or len(cleaned) >= 35 or bool(_PROSE_CUE_RE.search(cleaned))


def parse_greenhouse_url(url: str, source: str = "") -> tuple[str, str] | None:
    """Extract (board_token, job_id) from a Greenhouse URL or ?gh_jid= embed."""
    try:
        parsed = urlparse(url)
    except Exception:
        return None
    host = (parsed.hostname or "").lower()
    parts = [p for p in parsed.path.split("/") if p]
    if "greenhouse.io" in host:
        # Formats: /<board>/jobs/<id> or /<board>/jobs/<id>/...
        for idx in range(len(parts) - 2):
            if parts[idx + 1] == "jobs" and parts[idx + 2].isdigit():
                return parts[idx], parts[idx + 2]

    qs = parse_qs(parsed.query)
    gh_jid = (qs.get("gh_jid") or [""])[0].strip()
    if gh_jid.isdigit():
        if source.startswith("greenhouse:"):
            board = source.split(":", 1)[1].strip()
            if board:
                return board, gh_jid
        clean_host = re.sub(r"^(www|careers|jobs)\.", "", host)
        board = clean_host.split(".")[0] if clean_host else ""
        if board:
            return board, gh_jid
    return None


def extract_greenhouse_questions(payload: dict) -> list[FormQuestion]:
    """Parse required open-ended prose questions from Greenhouse job JSON."""
    out: list[FormQuestion] = []
    seen: set[str] = set()
    for q in payload.get("questions") or []:
        if not isinstance(q, dict):
            continue
        required = bool(q.get("required"))
        label = clean_question_label(str(q.get("label") or ""))
        fields = q.get("fields") or []
        field_types = {str(f.get("type") or "").lower() for f in fields if isinstance(f, dict)}
        if "textarea" in field_types:
            ftype = "textarea"
        elif "input_text" in field_types:
            ftype = "text"
        else:
            continue
        if not required or not is_prose_question(label, ftype, required=required):
            continue
        key = label.lower()
        if key not in seen:
            seen.add(key)
            # Greenhouse single-line input_text fields are capped at 255 chars.
            max_len = 250 if ftype == "text" else None
            out.append(
                FormQuestion(
                    label=label,
                    required=True,
                    field_type=ftype,
                    max_length=max_len,
                )
            )
    return out[:12]


async def _fetch_greenhouse_questions(board: str, job_id: str) -> list[FormQuestion] | None:
    api_url = f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs/{job_id}?questions=true"
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(api_url)
            if resp.status_code != 200:
                return None
            return extract_greenhouse_questions(resp.json())
    except Exception as exc:
        logger.debug("Greenhouse API question fetch failed for %s/%s: %s", board, job_id, exc)
        return None


_ASHBY_JOB_QUERY = """
query ApiJobPosting($organizationHostedJobsPageName: String!, $jobPostingId: String!) {
  jobPosting(
    organizationHostedJobsPageName: $organizationHostedJobsPageName
    jobPostingId: $jobPostingId
  ) {
    id
    title
    applicationForm {
      fieldEntries {
        isRequired
        field
      }
    }
  }
}
"""


def parse_ashby_url(url: str) -> tuple[str, str] | None:
    """Extract (org_slug, job_id) from a jobs.ashbyhq.com URL."""
    try:
        parsed = urlparse(url)
    except Exception:
        return None
    host = (parsed.hostname or "").lower()
    if "ashbyhq.com" not in host:
        return None
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) >= 2:
        org = parts[0].strip()
        job_id = parts[1].strip()
        if org and job_id and job_id not in {"application", "apply"}:
            return org, job_id
    return None


def extract_ashby_questions(payload: dict) -> list[FormQuestion]:
    """Parse required open-ended prose questions from Ashby ApiJobPosting JSON."""
    posting = (payload.get("data") or {}).get("jobPosting") or {}
    form = posting.get("applicationForm") or {}
    out: list[FormQuestion] = []
    seen: set[str] = set()
    for entry in form.get("fieldEntries") or []:
        if not isinstance(entry, dict):
            continue
        required = bool(entry.get("isRequired"))
        field = entry.get("field") or {}
        if not isinstance(field, dict):
            continue
        raw_type = str(field.get("type") or "").lower()
        if raw_type == "longtext":
            ftype = "textarea"
        elif raw_type == "string":
            ftype = "text"
        else:
            continue
        label = clean_question_label(str(field.get("title") or ""))
        if not required or not is_prose_question(label, ftype, required=required):
            continue
        key = label.lower()
        if key not in seen:
            seen.add(key)
            max_len = 250 if ftype == "text" else None
            out.append(
                FormQuestion(
                    label=label,
                    required=True,
                    field_type=ftype,
                    max_length=max_len,
                )
            )
    return out[:12]


async def _fetch_ashby_questions(org: str, job_id: str) -> list[FormQuestion] | None:
    api_url = "https://jobs.ashbyhq.com/api/non-user-graphql?op=ApiJobPosting"
    body = {
        "operationName": "ApiJobPosting",
        "variables": {
            "organizationHostedJobsPageName": org,
            "jobPostingId": job_id,
        },
        "query": _ASHBY_JOB_QUERY,
    }
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                api_url,
                json=body,
                headers={"User-Agent": "Mozilla/5.0"},
            )
            if resp.status_code != 200:
                return None
            return extract_ashby_questions(resp.json())
    except Exception as exc:
        logger.debug("Ashby GraphQL question fetch failed for %s/%s: %s", org, job_id, exc)
        return None


_DOM_EXTRACT_JS = """
() => {
  const results = [];
  const labelFor = (el) => {
    if (el.id) {
      const lbl = document.querySelector(`label[for="${CSS.escape(el.id)}"]`);
      if (lbl && lbl.innerText) return lbl.innerText;
    }
    const parentLabel = el.closest('label');
    if (parentLabel && parentLabel.innerText) return parentLabel.innerText;
    const aria = el.getAttribute('aria-label');
    if (aria) return aria;
    const labelledBy = el.getAttribute('aria-labelledby');
    if (labelledBy) {
      const parts = labelledBy.split(/\\s+/).map(id => document.getElementById(id)?.innerText || '').filter(Boolean);
      if (parts.length) return parts.join(' ');
    }
    const container = el.closest('div, li, fieldset, section');
    if (container) {
      const lbl = container.querySelector('label, legend, p, span');
      if (lbl && lbl.innerText && lbl.innerText.length < 300) return lbl.innerText;
    }
    return el.getAttribute('placeholder') || el.getAttribute('name') || '';
  };

  const els = document.querySelectorAll('textarea, input[type="text"], input:not([type])');
  for (const el of els) {
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    const rawLabel = labelFor(el) || '';
    const isReq = Boolean(
      el.required ||
      el.getAttribute('aria-required') === 'true' ||
      rawLabel.includes('*')
    );
    results.push({
      tag: el.tagName.toLowerCase(),
      label: rawLabel,
      required: isReq,
      maxLength: el.maxLength > 0 ? el.maxLength : null,
    });
  }
  return results;
}
"""


async def _inspect_dom_with_playwright(url: str) -> list[FormQuestion]:
    from playwright.async_api import async_playwright

    target_url = url
    if "jobs.lever.co/" in url and not url.rstrip("/").endswith("/apply"):
        target_url = url.rstrip("/") + "/apply"
    elif "jobs.ashbyhq.com/" in url and not url.rstrip("/").endswith("/application"):
        target_url = url.rstrip("/") + "/application"

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        try:
            page = await browser.new_page()
            await page.goto(target_url, wait_until="domcontentloaded", timeout=15000)
            try:
                await page.wait_for_selector("textarea, input[type='text']", timeout=6000)
            except Exception:
                pass
            await page.wait_for_timeout(800)

            raw_fields: list[dict] = []
            for frame in page.frames:
                try:
                    raw_fields.extend(await frame.evaluate(_DOM_EXTRACT_JS) or [])
                except Exception:
                    pass
            if not raw_fields:
                # Some job boards hide the application form behind an Apply button/tab.
                apply_btn = page.locator("a, button").filter(
                    has_text=re.compile(r"^\s*apply(\s+for\s+this\s+job|\s+now)?\s*$", re.I)
                )
                if await apply_btn.count() > 0:
                    try:
                        await apply_btn.first.click(timeout=3000)
                        await page.wait_for_timeout(1500)
                        for frame in page.frames:
                            try:
                                raw_fields.extend(await frame.evaluate(_DOM_EXTRACT_JS) or [])
                            except Exception:
                                pass
                    except Exception:
                        pass
        finally:
            await browser.close()

    out: list[FormQuestion] = []
    seen: set[str] = set()
    for item in raw_fields or []:
        label = clean_question_label(str(item.get("label") or ""))
        tag = str(item.get("tag") or "text").lower()
        required = bool(item.get("required"))
        if not is_prose_question(label, tag, required=required):
            continue
        key = label.lower()
        if key not in seen:
            seen.add(key)
            raw_max = item.get("maxLength")
            max_len = int(raw_max) if isinstance(raw_max, int) and raw_max > 0 else (250 if tag == "input" else None)
            out.append(
                FormQuestion(
                    label=label,
                    required=required,
                    field_type=tag,
                    max_length=max_len,
                )
            )
    return out[:12]


async def inspect_application_questions(url: str | None) -> list[FormQuestion]:
    """Inspect a job application URL and return required open-ended prose questions."""
    if not url or not url.startswith(("http://", "https://")):
        return []

    gh = parse_greenhouse_url(url)
    if gh is not None:
        qs = await _fetch_greenhouse_questions(gh[0], gh[1])
        if qs is not None:
            return qs

    ashby = parse_ashby_url(url)
    if ashby is not None:
        qs = await _fetch_ashby_questions(ashby[0], ashby[1])
        if qs is not None:
            return qs

    try:
        return await _inspect_dom_with_playwright(url)
    except Exception as exc:
        logger.debug("Playwright form inspection failed for %s: %s", url, exc)
        return []
