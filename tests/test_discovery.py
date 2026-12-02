"""Unit tests for job discovery sources, matcher, store, service, and runner endpoints."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from tg_apply_bot.config import AppConfig, DiscoveryConfig
from tg_apply_bot.discovery.matcher import heuristic_score, passes_prefilter, score_candidate
from tg_apply_bot.discovery.service import DiscoveryService
from tg_apply_bot.discovery.sources import (
    fetch_all_sources,
    fetch_arbeitnow,
    fetch_berlinstartupjobs,
    fetch_greenhouse,
    is_allowed_job_url,
    make_job_key,
    normalize_url,
    resolve_candidates_original_urls,
)
from tg_apply_bot.models import DiscoveredJobCandidate, JobMatchScore
from tg_apply_bot.runner_service import RunnerService
from tg_apply_bot.store import JobStore


def test_normalize_url_and_job_key_deduplicates_tracking_params():
    u1 = "https://boards.greenhouse.io/sumup/jobs/12345/?utm_source=linkedin&gh_src=abc"
    u2 = "https://boards.greenhouse.io/sumup/jobs/12345"
    assert normalize_url(u1) == normalize_url(u2)
    assert make_job_key(u1) == make_job_key(u2)


def test_store_discovered_jobs_bank_lifecycle(tmp_path: Path):
    store = JobStore(tmp_path / "jobs.db")
    inserted1 = store.upsert_discovered_job(
        job_key="abc123",
        source="greenhouse:sumup",
        external_id="123",
        url="https://example.com/123",
        company="SumUp",
        title="Senior Android Engineer",
        location="Berlin, Germany",
        description="Kotlin Jetpack Compose",
        track="android",
        match_score=88,
        match_reason="Strong Kotlin & Berlin fit.",
    )
    inserted2 = store.upsert_discovered_job(
        job_key="abc123",
        source="greenhouse:sumup",
        external_id="123",
        url="https://example.com/123",
        company="SumUp",
        title="Senior Android Engineer",
        location="Berlin, Germany",
        description="Kotlin Jetpack Compose",
        track="android",
        match_score=88,
        match_reason="Strong Kotlin & Berlin fit.",
    )
    assert inserted1 is True
    assert inserted2 is False

    alerts = store.list_pending_alerts(min_score=60)
    assert len(alerts) == 1
    assert alerts[0]["company"] == "SumUp"

    store.mark_discovered_status("abc123", "alerted")
    assert store.list_pending_alerts(min_score=60) == []

    store.mark_discovered_status("abc123", "applied", prospect_id="p999")
    stats = store.get_discovery_stats()
    assert stats["total"] == 1
    assert stats["applied"] == 1


def test_prefilter_rejects_intern_and_us_only_remote():
    cfg = DiscoveryConfig()
    intern = DiscoveredJobCandidate(
        job_key="1",
        source="arbeitnow",
        external_id="1",
        url="https://example.com/1",
        company="Acme",
        title="Android Intern",
        location="Berlin, Germany",
        description="Kotlin",
    )
    us_remote = DiscoveredJobCandidate(
        job_key="2",
        source="remotive",
        external_id="2",
        url="https://example.com/2",
        company="Acme",
        title="Senior Android Engineer",
        location="USA Only",
        description="Kotlin",
        remote=True,
    )
    berlin_ok = DiscoveredJobCandidate(
        job_key="3",
        source="greenhouse:sumup",
        external_id="3",
        url="https://example.com/3",
        company="SumUp",
        title="Senior Android Engineer",
        location="Berlin, Germany",
        description="Kotlin Compose",
    )
    ca_remote = DiscoveredJobCandidate(
        job_key="4",
        source="ashby:notion",
        external_id="4",
        url="https://example.com/4",
        company="Notion",
        title="Software Engineer, Mobile Core (Android)",
        location="San Francisco, California",
        description="Kotlin Android",
        remote=True,
    )
    foster_ca = DiscoveredJobCandidate(
        job_key="5",
        source="ashby:replit",
        external_id="5",
        url="https://example.com/5",
        company="Replit",
        title="Senior Software Engineer, Replit Cloud",
        location="Foster City, CA",
        description="Kubernetes Cloud",
        remote=True,
    )
    em_berlin = DiscoveredJobCandidate(
        job_key="6",
        source="greenhouse:sumup",
        external_id="6",
        url="https://example.com/6",
        company="SumUp",
        title="Engineering Manager, Cloud Infrastructure",
        location="Berlin, Germany",
        description="Kubernetes Cloud",
    )
    bellevue_nonremote = DiscoveredJobCandidate(
        job_key="7",
        source="greenhouse:acme",
        external_id="7",
        url="https://example.com/7",
        company="Acme",
        title="Senior Platform Engineer",
        location="Bellevue, WA",
        description="Kubernetes Platform",
        remote=False,
    )
    assert passes_prefilter(intern, cfg) is False
    assert passes_prefilter(us_remote, cfg) is False
    assert passes_prefilter(berlin_ok, cfg) is True
    assert passes_prefilter(ca_remote, cfg) is False
    assert passes_prefilter(foster_ca, cfg) is False
    assert passes_prefilter(em_berlin, cfg) is False
    assert passes_prefilter(bellevue_nonremote, cfg) is False


@pytest.mark.anyio
async def test_fetch_ashby_ignores_is_remote_for_hybrid_workplace():
    from tg_apply_bot.discovery.sources import fetch_ashby

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": "1",
                        "title": "Software Engineer, Platform",
                        "jobUrl": "https://jobs.ashbyhq.com/replit/1",
                        "location": "Foster City, CA",
                        "isRemote": True,
                        "workplaceType": "Hybrid",
                        "descriptionPlain": "Kubernetes",
                    },
                    {
                        "id": "2",
                        "title": "Senior Backend Engineer",
                        "jobUrl": "https://jobs.ashbyhq.com/linear/2",
                        "location": "Europe",
                        "isRemote": True,
                        "workplaceType": "Remote",
                        "descriptionPlain": "Backend",
                    },
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        jobs = await fetch_ashby(client, "replit")
    assert len(jobs) == 2
    assert jobs[0].remote is False
    assert jobs[1].remote is True


@pytest.mark.anyio
async def test_sources_fetchers_and_error_isolation():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "greenhouse.io" in url:
            return httpx.Response(
                200,
                json={
                    "jobs": [
                        {
                            "id": 42,
                            "title": "Senior Kotlin Backend Engineer",
                            "absolute_url": "https://boards.greenhouse.io/sumup/jobs/42",
                            "location": {"name": "Berlin"},
                            "content": "<p>Spring Boot &amp; AWS</p>",
                        }
                    ]
                },
            )
        if "arbeitnow.com" in url:
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "slug": "k8s-1",
                            "company_name": "CloudCo",
                            "title": "Platform Engineer",
                            "url": "https://www.arbeitnow.com/jobs/k8s-1",
                            "location": "Berlin",
                            "remote": True,
                            "description": "<p>Kubernetes &amp; Terraform</p>",
                        }
                    ]
                },
            )
        if "berlinstartupjobs.com" in url:
            return httpx.Response(500, text="upstream error")
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        gh = await fetch_greenhouse(client, "sumup")
        an = await fetch_arbeitnow(client)
        assert len(gh) == 1
        assert gh[0].description == "Spring Boot & AWS"
        assert len(an) == 1
        assert an[0].company == "CloudCo"

        cfg = DiscoveryConfig(
            greenhouse_boards=["sumup"],
            enable_arbeitnow=True,
            enable_remotive=False,
            enable_jobicy=False,
            enable_himalayas=False,
            enable_berlinstartupjobs=True,
        )
        cands, errors = await fetch_all_sources(cfg, client=client)
        assert len(cands) == 2
        assert len(errors) == 1
        assert "berlinstartupjobs" in errors[0]


@pytest.mark.anyio
async def test_discovery_service_run_once_and_runner_endpoints(tmp_path: Path):
    cfg = AppConfig()
    cfg.runner.db_path = tmp_path / "jobs.db"
    cfg.candidate.achievements_path = tmp_path / "missing_achievements.md"
    cfg.discovery = DiscoveryConfig(
        greenhouse_boards=["sumup"],
        enable_arbeitnow=False,
        enable_remotive=False,
        enable_jobicy=False,
        enable_himalayas=False,
        enable_berlinstartupjobs=False,
        min_match_score=70,
        use_llm_scoring=True,
    )

    mock_llm = AsyncMock()
    mock_llm.score_job.return_value = JobMatchScore(
        score=91, track="android", reason="Great Kotlin + Compose match in Berlin."
    )

    sample = [
        DiscoveredJobCandidate(
            job_key="job1",
            source="greenhouse:sumup",
            external_id="1",
            url="https://boards.greenhouse.io/sumup/jobs/1",
            company="SumUp",
            title="Senior Android Engineer",
            location="Berlin, Germany",
            description="Kotlin Jetpack Compose",
        )
    ]

    store = JobStore(cfg.runner.db_path)
    svc = DiscoveryService(cfg, store, mock_llm)

    with patch("tg_apply_bot.discovery.service.fetch_all_sources", return_value=(sample, [])):
        s1 = await svc.run_once()
        s2 = await svc.run_once()

    assert s1.fetched == 1
    assert s1.stored == 1
    assert s1.matched_alertable == 1
    assert s2.new_unseen == 0
    assert s2.stored == 0

    runner = RunnerService(cfg)
    code, alerts_resp = await runner.handle_request("GET", "/discovery/alerts", b"")
    assert code == 200
    assert len(alerts_resp["jobs"]) == 1

    code, _ = await runner.handle_request("POST", "/discovery/jobs/job1/dismiss", b"")
    assert code == 200
    code, alerts_after = await runner.handle_request("GET", "/discovery/alerts", b"")
    assert code == 200
    assert alerts_after["jobs"] == []


@pytest.mark.anyio
async def test_score_candidate_falls_back_to_heuristic_on_llm_error():
    cfg = AppConfig()
    job = DiscoveredJobCandidate(
        job_key="j1",
        source="arbeitnow",
        external_id="1",
        url="https://example.com/1",
        company="Test",
        title="Senior Android Kotlin Engineer",
        location="Berlin",
        description="Compose",
    )
    failing_llm = AsyncMock()
    failing_llm.score_job.side_effect = RuntimeError("timeout")
    res = await score_candidate(job, cfg, failing_llm, "")
    assert res == heuristic_score(job, cfg.discovery)
    assert res.score >= 70
    assert res.track == "android"


def test_resolve_agy_cmd_prefix_uses_rtk(monkeypatch):
    from tg_apply_bot.facades.llm_agy import resolve_agy_cmd_prefix

    monkeypatch.setattr(
        "tg_apply_bot.facades.llm_agy.shutil.which",
        lambda name: f"/usr/bin/{name}" if name in {"rtk", "agy"} else None,
    )
    assert resolve_agy_cmd_prefix("agy", use_rtk=True) == ["/usr/bin/rtk", "/usr/bin/agy"]
    assert resolve_agy_cmd_prefix("agy", use_rtk=False) == ["/usr/bin/agy"]


def test_is_allowed_job_url_rules():
    from tg_apply_bot.discovery.sources import is_aggregator_url

    assert is_allowed_job_url("https://boards.greenhouse.io/sumup/jobs/1") is True
    assert is_allowed_job_url("https://join.com/companies/bedrop/123") is True
    assert is_allowed_job_url("https://www.arbeitnow.com/jobs/123") is False
    assert is_aggregator_url("https://www.linkedin.com/jobs/view/123") is True
    assert is_allowed_job_url("https://www.linkedin.com/jobs/view/123") is False
    assert (
        is_allowed_job_url(
            "https://www.linkedin.com/jobs/view/123",
            context_text="Apply via LinkedIn Easy Apply",
        )
        is True
    )


@pytest.mark.anyio
async def test_resolve_candidates_original_urls_keeps_resolved_and_drops_unresolved():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://www.arbeitnow.com/jobs/k8s-1/apply":
            return httpx.Response(
                302,
                headers={"Location": "https://join.com/companies/cloudco/k8s-1"},
            )
        if url == "https://join.com/companies/cloudco/k8s-1":
            return httpx.Response(200, text="<html>Apply on JOIN</html>")
        if url == "https://berlinstartupjobs.com/engineering/kotlin-dev/":
            return httpx.Response(
                200,
                text='<a class="btn" href="https://boards.greenhouse.io/acme/jobs/77">Apply now</a>',
            )
        if url == "https://remotive.com/remote-jobs/dead-end":
            return httpx.Response(200, text="<html><p>No outbound apply link</p></html>")
        return httpx.Response(404)

    cands = [
        DiscoveredJobCandidate(
            job_key=make_job_key("https://www.arbeitnow.com/jobs/k8s-1"),
            source="arbeitnow",
            external_id="k8s-1",
            url="https://www.arbeitnow.com/jobs/k8s-1",
            company="CloudCo",
            title="Platform Engineer",
            location="Berlin",
            description="Kubernetes",
        ),
        DiscoveredJobCandidate(
            job_key=make_job_key("https://berlinstartupjobs.com/engineering/kotlin-dev/"),
            source="berlinstartupjobs",
            external_id="bsj-1",
            url="https://berlinstartupjobs.com/engineering/kotlin-dev/",
            company="Acme",
            title="Kotlin Engineer",
            location="Berlin",
            description="Kotlin",
        ),
        DiscoveredJobCandidate(
            job_key=make_job_key("https://remotive.com/remote-jobs/dead-end"),
            source="remotive",
            external_id="rem-1",
            url="https://remotive.com/remote-jobs/dead-end",
            company="DeadEnd",
            title="Backend Engineer",
            location="Remote",
            description="Python",
        ),
    ]

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, follow_redirects=True) as client:
        resolved = await resolve_candidates_original_urls(cands, client=client)

    assert len(resolved) == 2
    assert resolved[0].url == "https://join.com/companies/cloudco/k8s-1"
    assert resolved[0].job_key == make_job_key("https://join.com/companies/cloudco/k8s-1")
    assert resolved[1].url == "https://boards.greenhouse.io/acme/jobs/77"


@pytest.mark.anyio
async def test_health_includes_hostname(tmp_path: Path):
    cfg = AppConfig()
    cfg.runner.db_path = tmp_path / "jobs.db"
    runner = RunnerService(cfg)
    code, data = await runner.handle_request("GET", "/health", b"")
    assert code == 200
    assert isinstance(data.get("hostname"), str) and len(data["hostname"]) > 0
    assert data.get("deployments_thread_id") is None
    assert data.get("last_deployed_version") == ""


@pytest.mark.anyio
async def test_deployments_thread_endpoint_persists_state(tmp_path: Path):
    cfg = AppConfig()
    cfg.runner.db_path = tmp_path / "jobs.db"
    runner = RunnerService(cfg)

    code, data = await runner.handle_request(
        "POST",
        "/deployments_thread",
        b'{"thread_id": 777, "last_deployed_version": "v0.1.0 (abc1234)"}',
    )
    assert code == 200
    assert data["deployments_thread_id"] == 777
    assert data["last_deployed_version"] == "v0.1.0 (abc1234)"

    code, health = await runner.handle_request("GET", "/health", b"")
    assert code == 200
    assert health["deployments_thread_id"] == 777
    assert health["last_deployed_version"] == "v0.1.0 (abc1234)"


@pytest.mark.anyio
async def test_post_deployment_notice_creates_topic_and_reports_version():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from tg_apply_bot.bot import TelegramApplyBot

    cfg = AppConfig()
    bot_inst = TelegramApplyBot(cfg)
    bot_inst._has_topics_enabled = True
    bot_inst._client = AsyncMock()
    bot_inst._client.get_deployments_thread_id.return_value = None
    bot_inst._client.health.return_value = {
        "version": "v0.1.0 (new1234)",
        "commit_message": "Deploy feature",
        "hostname": "remote-host",
        "last_deployed_version": "v0.1.0 (old0000)",
    }

    tg_bot = AsyncMock()
    tg_bot.create_forum_topic.return_value = SimpleNamespace(message_thread_id=888)

    await bot_inst._post_deployment_notice(tg_bot, 12345)

    tg_bot.create_forum_topic.assert_awaited_once_with(chat_id=12345, name="🚀 Deployments")
    tg_bot.send_message.assert_awaited_once()
    kwargs = tg_bot.send_message.call_args.kwargs
    assert kwargs["message_thread_id"] == 888
    assert "Deployed" in kwargs["text"]
    assert "v0.1.0 (new1234)" in kwargs["text"]
    assert "v0.1.0 (old0000)" in kwargs["text"]
    assert kwargs["disable_notification"] is False
    bot_inst._client.set_deployments_state.assert_any_await(last_deployed_version="v0.1.0 (new1234)")

    # Same version on subsequent restart sends silent Restarted notice
    tg_bot.send_message.reset_mock()
    bot_inst._client.health.return_value = {
        "version": "v0.1.0 (new1234)",
        "commit_message": "Deploy feature",
        "hostname": "remote-host",
        "last_deployed_version": "v0.1.0 (new1234)",
    }
    await bot_inst._post_deployment_notice(tg_bot, 12345)
    kwargs2 = tg_bot.send_message.call_args.kwargs
    assert "Restarted" in kwargs2["text"]
    assert kwargs2["disable_notification"] is True


def test_parse_linkedin_search_html():
    from tg_apply_bot.discovery.sources import parse_linkedin_search_html

    sample_html = """
    <ul>
      <li>
        <div class="base-card base-search-card job-search-card" data-entity-urn="urn:li:jobPosting:4483537783">
          <a class="base-card__full-link" href="https://de.linkedin.com/jobs/view/senior-android-engineer-4483537783?position=1">
            <span class="sr-only">Senior Android Engineer</span>
          </a>
          <div class="base-search-card__info">
            <h3 class="base-search-card__title">  Senior Android Engineer (m/f/x) </h3>
            <h4 class="base-search-card__subtitle"><a class="hidden-nested-link">Scalable Capital</a></h4>
            <div class="base-search-card__metadata">
              <span class="job-search-card__location">Berlin, Germany</span>
            </div>
          </div>
        </div>
      </li>
      <li>
        <div class="base-card base-search-card job-search-card" data-entity-urn="urn:li:jobPosting:4483537783">
          <a class="base-card__full-link" href="https://de.linkedin.com/jobs/view/senior-android-engineer-4483537783"></a>
          <div class="base-search-card__info">
            <h3 class="base-search-card__title">Duplicate</h3>
            <h4 class="base-search-card__subtitle">Scalable Capital</h4>
            <span class="job-search-card__location">Berlin</span>
          </div>
        </div>
      </li>
    </ul>
    """
    cands = parse_linkedin_search_html(sample_html)
    assert len(cands) == 1
    assert cands[0].source == "linkedin"
    assert cands[0].external_id == "4483537783"
    assert cands[0].url == "https://www.linkedin.com/jobs/view/4483537783"
    assert cands[0].title == "Senior Android Engineer (m/f/x)"
    assert cands[0].company == "Scalable Capital"
    assert cands[0].location == "Berlin, Germany"


@pytest.mark.anyio
async def test_fetch_linkedin_handles_rate_limit():
    from tg_apply_bot.discovery.sources import fetch_linkedin

    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                200,
                text="""
                <div class="base-search-card" data-entity-urn="urn:li:jobPosting:999001">
                  <a class="base-card__full-link" href="https://www.linkedin.com/jobs/view/999001"></a>
                  <h3 class="base-search-card__title">Kotlin Backend Engineer</h3>
                  <h4 class="base-search-card__subtitle">Acme GmbH</h4>
                  <span class="job-search-card__location">Berlin, Germany</span>
                </div>
                """,
            )
        return httpx.Response(429, text="Too Many Requests")

    cfg = DiscoveryConfig(
        linkedin_queries=["Android", "Backend"],
        linkedin_locations=["Berlin, Germany"],
        linkedin_request_delay_sec=0.0,
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        cands = await fetch_linkedin(client, cfg)

    assert calls == 2
    assert len(cands) == 1
    assert cands[0].url == "https://www.linkedin.com/jobs/view/999001"


@pytest.mark.anyio
async def test_resolve_candidates_linkedin_easy_apply_and_external_resolution():
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/jobPosting/111"):
            return httpx.Response(
                200,
                text=(
                    '<button class="apply-button apply-button--default">Easy Apply</button>'
                    '<div class="show-more-less-html__markup">Build <b>Kotlin</b> Android apps, remote possible.</div>'
                ),
            )
        if url.endswith("/jobPosting/222"):
            return httpx.Response(429, text="Rate limited")
        if url.endswith("/jobPosting/333"):
            return httpx.Response(
                200,
                text=(
                    '<code id="applyUrl" style="display: none"><!--"https://boards.greenhouse.io/qonto/jobs/99"--></code>'
                    '<div class="show-more-less-html__markup">Backend role, easy apply mentioned in text.</div>'
                ),
            )
        if url.endswith("/jobPosting/444"):
            return httpx.Response(
                200,
                text=(
                    '<a class="apply-button" href="https://www.linkedin.com/jobs/view/externalApply/444?url=https%3A%2F%2Fwww.welcometothejungle.com%2Fen%2Fcompanies%2Fqonto%2Fjobs%2Fbackend">Apply</a>'
                    '<div class="show-more-less-html__markup">Backend Engineer</div>'
                ),
            )
        if url.startswith("https://www.welcometothejungle.com/"):
            return httpx.Response(200, text="<html><p>Apply on Welcome to the Jungle</p></html>")
        if url.endswith("/jobPosting/555"):
            return httpx.Response(
                200,
                text='<div class="show-more-less-html__markup">No apply button</div>',
            )
        return httpx.Response(404)

    def _li(job_id: str, company: str, title: str) -> DiscoveredJobCandidate:
        u = f"https://www.linkedin.com/jobs/view/{job_id}"
        return DiscoveredJobCandidate(
            job_key=make_job_key(u, f"linkedin:{job_id}"),
            source="linkedin",
            external_id=job_id,
            url=u,
            company=company,
            title=title,
            location="Berlin",
            description="",
        )

    cands = [
        _li("111", "EasyCo", "Android Engineer"),
        _li("222", "RateLimitedCo", "Platform Engineer"),
        _li("333", "Qonto", "Senior Backend Engineer"),
        _li("444", "Qonto", "Staff Backend Engineer"),
        _li("555", "OpaqueCo", "Backend Engineer"),
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        resolved = await resolve_candidates_original_urls(cands, client=client)

    assert len(resolved) == 2
    assert resolved[0].url == "https://www.linkedin.com/jobs/view/111"
    assert resolved[0].description == "Build Kotlin Android apps, remote possible."
    assert resolved[0].remote is True
    assert resolved[1].url == "https://boards.greenhouse.io/qonto/jobs/99"
    assert resolved[1].job_key == make_job_key("https://boards.greenhouse.io/qonto/jobs/99", "linkedin:333")


@pytest.mark.anyio
async def test_sanitize_existing_aggregator_jobs_cleans_old_linkedin_entries(tmp_path: Path):
    from tg_apply_bot.discovery.service import DiscoveryService
    from tg_apply_bot.store import JobStore

    cfg = AppConfig()
    cfg.runner.db_path = tmp_path / "jobs.db"
    store = JobStore(cfg.runner.db_path)
    svc = DiscoveryService(cfg, store, llm=AsyncMock())

    # 1. Existing non-Easy-Apply Qonto LinkedIn job (real offsite-apply HTML pattern) -> dismissed
    store.upsert_discovered_job(
        job_key=make_job_key("https://www.linkedin.com/jobs/view/4488399162", "linkedin:4488399162"),
        source="linkedin",
        external_id="4488399162",
        url="https://www.linkedin.com/jobs/view/4488399162",
        company="Qonto",
        title="Senior Android Engineer",
        location="Berlin",
        description="Android",
        track="android",
        match_score=90,
        match_reason="good",
    )
    # 2. Existing LinkedIn Easy Apply -> kept
    store.upsert_discovered_job(
        job_key=make_job_key("https://www.linkedin.com/jobs/view/111", "linkedin:111"),
        source="linkedin",
        external_id="111",
        url="https://www.linkedin.com/jobs/view/111",
        company="EasyCo",
        title="Android Engineer",
        location="Berlin",
        description="Kotlin",
        track="android",
        match_score=85,
        match_reason="good",
    )
    # 3. Existing LinkedIn job with external ATS applyUrl -> updated to Greenhouse URL
    store.upsert_discovered_job(
        job_key=make_job_key("https://www.linkedin.com/jobs/view/333", "linkedin:333"),
        source="linkedin",
        external_id="333",
        url="https://www.linkedin.com/jobs/view/333",
        company="DirectCo",
        title="Backend Engineer",
        location="Berlin",
        description="Go",
        track="backend",
        match_score=80,
        match_reason="good",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("/jobPosting/4488399162"):
            return httpx.Response(
                200,
                text='<div class="contextual-sign-in-modal" data-impression-id="public_jobs_apply-link-offsite_contextual-sign-in-modal"></div>',
            )
        if url.endswith("/jobPosting/111"):
            return httpx.Response(200, text='<button class="apply-button">Easy Apply</button>')
        if url.endswith("/jobPosting/333"):
            return httpx.Response(
                200,
                text='<code id="applyUrl"><!--"https://boards.greenhouse.io/directco/jobs/77"--></code>',
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        stats = await svc.sanitize_existing_aggregator_jobs(client=client)

    assert stats == {"checked": 3, "kept": 1, "resolved": 1, "dismissed": 1}
    active = store.list_active_discovered_jobs()
    active_urls = {j["company"]: j["url"] for j in active}
    assert "Qonto" not in active_urls
    assert active_urls["EasyCo"] == "https://www.linkedin.com/jobs/view/111"
    assert active_urls["DirectCo"] == "https://boards.greenhouse.io/directco/jobs/77"
