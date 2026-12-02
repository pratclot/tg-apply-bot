"""Configuration loader for tg_apply_bot."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal, get_args

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class TelegramConfig(BaseModel):
    bot_token: str = ""
    owner_user_id: int = 0
    allowed_group_ids: list[int] = Field(default_factory=list)
    require_submit_confirmation: bool = True


class CandidateConfig(BaseModel):
    name: str = "Candidate Name"
    email_template: str = "candidate+{slug}{rand}@example.com"
    email_aliases: list[str] = Field(default_factory=list)
    phone: str = ""
    location: str = "Berlin, Germany"
    work_authorization: str = ""
    salary_expectation: str = ""
    github: str = ""
    linkedin: str = ""
    achievements_path: Path = Path("../candidate_achievements.md")
    tracker_path: Path = Path("../applications_tracker.md")
    output_dir: Path = Path("../generated_applications")
    base_cvs: dict[str, Path] = Field(
        default_factory=lambda: {
            "android": Path("../CV8_Android.md"),
            "backend": Path("../CV8_Backend.md"),
            "platform": Path("../CV8_Platform.md"),
        }
    )


class FacadesConfig(BaseModel):
    llm_provider: Literal["agy", "hermes", "gemini", "openai_compatible", "command"] = "agy"
    llm_model: str = ""
    agy_bin: str = "agy"
    hermes_bin: str = "hermes"
    hermes_ssh_host: str = ""
    hermes_ssh_user: str = ""
    hermes_display: str = ""
    hermes_provider: str = ""
    hermes_base_url: str = ""
    hermes_reasoning: str = ""
    hermes_toolsets: str = "bot_room"
    hermes_timeout_seconds: int = 300
    agy_use_rtk: bool = True
    agy_effort: str = "medium"
    llm_fallback_models: list[str] = Field(
        default_factory=lambda: [
            "gemini-3.7-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash",
            "gemini-4-hydrogen",
        ]
    )
    llm_command: str = ""
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_api_key: str = ""

    pdf_renderer: Literal["playwright", "command"] = "playwright"
    pdf_command: str = ""

    browser_driver: Literal["agy", "hermes", "playwright", "cdp"] = "agy"
    headless: bool = True
    cdp_url: str = ""
    record_video: bool = True
    gif_fps: int = 6
    gif_width: int = 960


class RunnerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8765
    db_path: Path = Path("jobs.db")


class DiscoveryConfig(BaseModel):
    enabled: bool = True
    interval_hours: float = 4.0
    min_match_score: int = 60
    use_llm_scoring: bool = True
    max_alerts_per_cycle: int = 10
    max_llm_evals_per_cycle: int = 25
    locations: list[str] = Field(
        default_factory=lambda: ["berlin", "germany", "deutschland", "remote", "europe", "eu", "emea"]
    )
    include_keywords: list[str] = Field(
        default_factory=lambda: [
            "android",
            "kotlin",
            "kmp",
            "mobile",
            "backend",
            "spring",
            "nestjs",
            "platform",
            "devops",
            "sre",
            "infrastructure",
            "kubernetes",
            "cloud",
        ]
    )
    exclude_keywords: list[str] = Field(
        default_factory=lambda: [
            "intern",
            "internship",
            "working student",
            "werkstudent",
            "apprentice",
            "ausbildung",
            "sales",
            "recruiter",
            "marketing",
            "account executive",
            "engineering manager",
            "manager",
            "director",
            "vp",
            "head of",
        ]
    )
    greenhouse_boards: list[str] = Field(
        default_factory=lambda: [
            "soundcloud",
            "deliveryhero",
            "traderepublic",
            "sumup",
            "n26",
            "scalable",
            "personio",
            "contentful",
            "taxfix",
            "raisin",
            "blinkist",
            "babbel",
            "flix",
            "automattic",
            "duckduckgo",
            "elevenlabs",
        ]
    )
    lever_boards: list[str] = Field(default_factory=list)
    ashby_boards: list[str] = Field(default_factory=list)
    enable_arbeitnow: bool = True
    enable_remotive: bool = True
    enable_jobicy: bool = True
    enable_himalayas: bool = True
    enable_berlinstartupjobs: bool = True
    enable_linkedin: bool = True
    linkedin_queries: list[str] = Field(
        default_factory=lambda: [
            "Android Kotlin",
            "Backend Engineer",
            "Platform DevOps SRE",
        ]
    )
    linkedin_locations: list[str] = Field(
        default_factory=lambda: [
            "Berlin, Germany",
            "Germany",
        ]
    )
    linkedin_time_filter: str = "r604800"
    linkedin_request_delay_sec: float = 1.5


class AppConfig(BaseModel):
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    candidate: CandidateConfig = Field(default_factory=CandidateConfig)
    facades: FacadesConfig = Field(default_factory=FacadesConfig)
    runner: RunnerConfig = Field(default_factory=RunnerConfig)
    discovery: DiscoveryConfig = Field(default_factory=DiscoveryConfig)
    local_config_path: Path | None = Field(default=None, exclude=True)


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def _apply_override_patch(existing: dict, patch: dict) -> dict:
    result = dict(existing)
    for k, v in patch.items():
        if v is None:
            result.pop(k, None)
        elif isinstance(v, dict):
            cur = result.get(k)
            nested = _apply_override_patch(cur if isinstance(cur, dict) else {}, v)
            if nested:
                result[k] = nested
            else:
                result.pop(k, None)
        else:
            result[k] = v
    return result


def save_local_override(cfg: AppConfig, patch: dict) -> Path | None:
    """Deep-merge patch into config.local.yaml (None values delete keys)."""
    path = cfg.local_config_path
    if path is None:
        return None
    existing: dict = {}
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(loaded, dict):
            existing = loaded
    merged = _apply_override_patch(existing, patch)
    if not merged:
        if path.exists():
            path.unlink()
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(merged, sort_keys=False), encoding="utf-8")
    return path


def _resolve_path(base_dir: Path, raw_path: Path) -> Path:
    if raw_path.is_absolute():
        return raw_path
    return (base_dir / raw_path).resolve()


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load YAML config and overlay environment variables."""
    if config_path is not None:
        env_near_cfg = config_path.resolve().parent / ".env"
        if env_near_cfg.exists():
            load_dotenv(env_near_cfg)
    load_dotenv()

    raw_data: dict = {}
    base_dir = Path.cwd()
    local_path: Path | None = None
    if config_path is not None and config_path.exists():
        resolved_cfg = config_path.resolve()
        base_dir = resolved_cfg.parent
        raw_data = yaml.safe_load(resolved_cfg.read_text(encoding="utf-8")) or {}
        local_path = resolved_cfg.with_name(f"{resolved_cfg.stem}.local.yaml")
        if local_path.exists():
            local_data = yaml.safe_load(local_path.read_text(encoding="utf-8")) or {}
            if isinstance(local_data, dict):
                raw_data = _deep_merge(raw_data, local_data)

    cfg = AppConfig.model_validate(raw_data)
    cfg.local_config_path = local_path

    # Resolve relative candidate paths against config file directory
    cfg.candidate.achievements_path = _resolve_path(base_dir, cfg.candidate.achievements_path)
    cfg.candidate.tracker_path = _resolve_path(base_dir, cfg.candidate.tracker_path)
    cfg.candidate.output_dir = _resolve_path(base_dir, cfg.candidate.output_dir)
    cfg.runner.db_path = _resolve_path(base_dir, cfg.runner.db_path)
    cfg.candidate.base_cvs = {
        k: _resolve_path(base_dir, v) for k, v in cfg.candidate.base_cvs.items()
    }

    # Environment overrides
    if token := os.getenv("TG_BOT_TOKEN"):
        cfg.telegram.bot_token = token
    if owner_id := os.getenv("TG_OWNER_USER_ID"):
        cfg.telegram.owner_user_id = int(owner_id)
    if gemini_key := os.getenv("GEMINI_API_KEY"):
        cfg.facades.gemini_api_key = gemini_key
    if openai_key := os.getenv("OPENAI_API_KEY"):
        cfg.facades.openai_api_key = openai_key
    if openai_url := os.getenv("OPENAI_BASE_URL"):
        cfg.facades.openai_base_url = openai_url

    return cfg


# Every provider name the `llm_provider` field accepts, in declaration order.
LLM_PROVIDERS: tuple[str, ...] = tuple(
    get_args(FacadesConfig.model_fields["llm_provider"].annotation)
)

# Every driver name the `browser_driver` field accepts, in declaration order.
BROWSER_DRIVERS: tuple[str, ...] = tuple(
    get_args(FacadesConfig.model_fields["browser_driver"].annotation)
)
