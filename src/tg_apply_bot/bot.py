"""Dumb Telegram controller communicating with the standalone RunnerService over HTTP."""

from __future__ import annotations

import asyncio
import html
import logging
import re
import socket
from datetime import UTC, datetime
from pathlib import Path

from telegram import (
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    KeyboardButton,
    ReactionTypeEmoji,
    ReplyKeyboardMarkup,
    ReplyParameters,
    Update,
)
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    MessageReactionHandler,
    filters,
)

from tg_apply_bot import get_commit_message, get_version_banner
from tg_apply_bot.config import AppConfig
from tg_apply_bot.models import ApplicationStatus
from tg_apply_bot.runner_service import RunnerClient

logger = logging.getLogger(__name__)
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_YES_NO_PREFIX_RE = re.compile(
    r"^(?:are|is|do|does|did|have|has|had|will|would|can|could|should|may|shall|were|was)\b",
    re.IGNORECASE,
)
_YES_NO_EXPLICIT_RE = re.compile(r"\b(?:yes\s*/\s*no|yes\s+or\s+no|y\s*/\s*n)\b", re.IGNORECASE)
_BULLET_LINE_RE = re.compile(r"(?m)^\s*(?:[-*]|\d+\.)\s+")


def _is_yes_no_question(question: str) -> bool:
    """Return True when a pending question expects a single Yes/No answer."""
    text = (question or "").strip()
    if not text:
        return False
    if len(_BULLET_LINE_RE.findall(text)) >= 2 or text.count("?") > 1:
        return False
    if _YES_NO_EXPLICIT_RE.search(text):
        return True
    return bool(_YES_NO_PREFIX_RE.match(text))

_EMOJI_TRACK_MAP = {
    "💻": "backend",
    "🐍": "backend",
    "⚡": "backend",
    "⚙": "platform",
    "⚙️": "platform",
    "🛠": "platform",
    "🛠️": "platform",
    "🐳": "platform",
}

_TERMINAL_STATUSES = {
    ApplicationStatus.KIT_READY.value,
    ApplicationStatus.SUBMITTED.value,
    ApplicationStatus.FAILED.value,
    ApplicationStatus.CANCELLED.value,
    ApplicationStatus.BLOCKED.value,
    ApplicationStatus.AWAITING_SUBMIT.value,
}


_BTN_JOBS = "📋 Jobs"
_BTN_BANK = "🏦 Bank"
_BTN_SCAN = "🔍 Scan"
_BTN_EMAIL = "📧 Email"
_BTN_DEBUG = "🛠 Debug"
_BTN_STATUS = "ℹ️ Status"
_BTN_TOKENS = "🪙 Tokens"
_BTN_LLM = "🧠 LLM"
_BTN_BROWSER = "🌐 Browser"

_EMAIL_LINE_RE = re.compile(r"(?im)^email:\s*(\S+@\S+|auto)\s*$")


_JOB_GONE_MARKERS = (
    "404",
    "410",
    "not found",
    "no longer available",
    "no longer accepting",
    "no longer open",
    "job_not_found",
    "does not exist",
    "expired",
    "removed",
    "position closed",
    "position is closed",
    "job closed",
    "job is closed",
    "posting closed",
    "posting is closed",
    "role is closed",
)
_BLOCKED_MARKERS = (
    "captcha",
    "cloudflare",
    "verify you are human",
    "verification code",
    "2fa",
    "login required",
    "sign in",
    "blocked",
)
_TRANSIENT_MARKERS = (
    "timeout",
    "timed out",
    "429",
    "502",
    "503",
    "504",
    "rate limit",
    "resource_exhausted",
    "unavailable",
    "connection",
    "network",
)


def _classify_apply_error(error_text: str) -> tuple[str, str, str]:
    """Classify an apply/prep error into (kind, title, hint) for user mediation."""
    low = (error_text or "").lower()
    if any(m in low for m in _JOB_GONE_MARKERS):
        return (
            "job_gone",
            "⚠️ **Job posting unavailable / closed**",
            "The posting looks removed or closed. Check the link or scrap this entry.",
        )
    if any(m in low for m in _BLOCKED_MARKERS):
        return (
            "blocked",
            "🚧 **Blocked or needs manual step**",
            "Automation hit a gate. Open the link to finish manually, or prepare the kit.",
        )
    if any(m in low for m in _TRANSIENT_MARKERS):
        return (
            "transient",
            "⏱ **Temporary error (timeout / network / rate limit)**",
            "This looks transient. You can retry or continue from the last step.",
        )
    return (
        "generic",
        "❌ **Application failed**",
        "Choose how to handle this entry:",
    )


def _format_error_mediation_text(error_text: str, *, label: str = "") -> tuple[str, str]:
    """Return (kind, formatted_markdown_message) for an apply or prep error."""
    kind, title, hint = _classify_apply_error(error_text)
    cleaned = " ".join((error_text or "Unknown error").split())[:350].replace("`", "'")
    header = f"{title}\n**{label}**" if label else title
    return kind, f"{header}\nReason: `{cleaned}`\n{hint}"


def _build_error_mediation_keyboard(
    run_id: str,
    prospect_id: str,
    track: str,
    *,
    kind: str,
    url: str = "",
    discovered_job_key: str = "",
) -> InlineKeyboardMarkup:
    """Build actionable mediation buttons for a failed or blocked application run."""
    has_http_url = url.startswith(("http://", "https://"))
    rows: list[list[InlineKeyboardButton]] = []
    if kind == "job_gone":
        row1 = [InlineKeyboardButton("🗑 Scrap Entry", callback_data=f"rscrap:{run_id}")]
        if has_http_url:
            row1.append(InlineKeyboardButton("🔗 Open Job Page", url=url))
        rows.append(row1)
        rows.append(
            [
                InlineKeyboardButton("📦 Prepare Kit Only", callback_data=f"rkit:{run_id}"),
                InlineKeyboardButton(f"🔄 Retry ({track})", callback_data=f"apply:{prospect_id}:{track}"),
            ]
        )
    else:
        rows.append(
            [
                InlineKeyboardButton("▶️ Continue", callback_data=f"resume:{run_id}"),
                InlineKeyboardButton(f"🔄 Retry ({track})", callback_data=f"apply:{prospect_id}:{track}"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton("📦 Prepare Kit Only", callback_data=f"rkit:{run_id}"),
                InlineKeyboardButton("🗑 Scrap Entry", callback_data=f"rscrap:{run_id}"),
            ]
        )
        rows.append(
            [InlineKeyboardButton("📧 Switch Email", callback_data=f"swemail_menu:{run_id}")]
        )
    row3: list[InlineKeyboardButton] = []
    if discovered_job_key:
        row3.append(InlineKeyboardButton("📥 Keep in Bank", callback_data=f"rkeep:{run_id}"))
    elif has_http_url and kind != "job_gone":
        row3.append(InlineKeyboardButton("🔗 Open Job Page", url=url))
    row3.append(InlineKeyboardButton("✅ I Applied", callback_data=f"applied:{run_id}"))
    rows.append(row3)
    return InlineKeyboardMarkup(rows)


def main_menu_keyboard() -> ReplyKeyboardMarkup:
    return ReplyKeyboardMarkup(
        [
            [
                KeyboardButton(_BTN_JOBS),
                KeyboardButton(_BTN_BANK),
                KeyboardButton(_BTN_SCAN),
                KeyboardButton(_BTN_EMAIL),
            ],
            [
                KeyboardButton(_BTN_DEBUG),
                KeyboardButton(_BTN_STATUS),
                KeyboardButton(_BTN_TOKENS),
                KeyboardButton(_BTN_LLM),
                KeyboardButton(_BTN_BROWSER),
            ],
        ],
        resize_keyboard=True,
    )


def extract_email_override(text: str) -> str:
    """Extract an explicit `email: <addr>` directive line from a message, if present."""
    match = _EMAIL_LINE_RE.search(text or "")
    if not match:
        return ""
    val = match.group(1).strip()
    return "" if val.lower() == "auto" else val


def extract_first_url(text: str, entities=None) -> str | None:
    match = _URL_RE.search(text or "")
    if match:
        return match.group(0).rstrip(".,);]>")
    for ent in entities or ():
        if getattr(ent, "url", None):
            return ent.url
    return None


def emoji_to_track(emoji: str) -> str:
    return _EMOJI_TRACK_MAP.get(emoji, "android")


def inline_menu_keyboard() -> InlineKeyboardMarkup:
    """Return an inline 2x4 menu keyboard so menu taps never open new threads."""
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(_BTN_JOBS, callback_data="menu:jobs"),
                InlineKeyboardButton(_BTN_BANK, callback_data="menu:bank"),
                InlineKeyboardButton(_BTN_SCAN, callback_data="menu:scan"),
                InlineKeyboardButton(_BTN_EMAIL, callback_data="menu:email"),
            ],
            [
                InlineKeyboardButton(_BTN_DEBUG, callback_data="menu:debug"),
                InlineKeyboardButton(_BTN_STATUS, callback_data="menu:status"),
                InlineKeyboardButton(_BTN_TOKENS, callback_data="menu:tokens"),
                InlineKeyboardButton(_BTN_LLM, callback_data="menu:llm"),
            ],
            [
                InlineKeyboardButton(_BTN_BROWSER, callback_data="menu:browser"),
            ],
        ]
    )


class _TopicReplyTarget:
    """Lightweight reply target routing menu responses into the single `🏠 Menu` topic."""

    def __init__(self, bot, chat_id: int, thread_id: int, refresh_thread=None) -> None:
        self._bot = bot
        self.chat_id = chat_id
        self.message_thread_id = thread_id
        self._refresh_thread = refresh_thread

    async def reply_text(self, text: str, **kwargs):
        send_kwargs = dict(kwargs)
        send_kwargs.setdefault("message_thread_id", self.message_thread_id)
        try:
            return await self._bot.send_message(chat_id=self.chat_id, text=text, **send_kwargs)
        except Exception as exc:
            err = str(exc).lower()
            if self._refresh_thread and ("thread" in err or "topic" in err):
                new_tid = await self._refresh_thread()
                if new_tid is not None:
                    self.message_thread_id = new_tid
                    retry_kwargs = dict(kwargs)
                    retry_kwargs["message_thread_id"] = new_tid
                    return await self._bot.send_message(
                        chat_id=self.chat_id, text=text, **retry_kwargs
                    )
            raise


class TelegramApplyBot:
    """Stateless Telegram controller delegating execution to RunnerService."""

    def __init__(self, cfg: AppConfig, runner_url: str | None = None) -> None:
        self._cfg = cfg
        base = runner_url or f"http://{cfg.runner.host}:{cfg.runner.port}"
        self._client = RunnerClient(base)
        self._group_messages: dict[tuple[int, int], str] = {}
        self._active_question_run_id: str | None = None
        self._msg_to_run: dict[int, str] = {}
        self._run_root_msg: dict[str, int] = {}
        self._thread_to_run: dict[int, str] = {}
        self._run_to_thread: dict[str, int] = {}
        self._kit_to_thread: dict[str, int] = {}
        self._confirm_msgs: dict[str, int] = {}
        self._superseded_runs: set[str] = set()
        self._menu_thread_id: int | None = None
        self._deployments_thread_id: int | None = None
        self._has_topics_enabled: bool | None = None
        self._tasks: set[asyncio.Task] = set()
        self._alert_task: asyncio.Task | None = None
        self._auth_task: asyncio.Task | None = None
        self._pending_auth_id: str = ""
        self._seen_auth_id: str = ""

    def _register_run_message(self, run_id: str, message_id: int | None) -> None:
        if message_id is None:
            return
        self._msg_to_run[message_id] = run_id
        if len(self._msg_to_run) > 2000:
            self._msg_to_run.pop(next(iter(self._msg_to_run)), None)

    def _resolve_run_from_message(self, msg) -> str | None:
        thread_id = getattr(msg, "message_thread_id", None)
        if thread_id is not None and thread_id in self._thread_to_run:
            return self._thread_to_run[thread_id]
        reply = getattr(msg, "reply_to_message", None)
        if reply is not None:
            return self._msg_to_run.get(reply.message_id)
        return None

    async def _bot_has_topics(self, bot) -> bool:
        if self._has_topics_enabled is not None:
            return self._has_topics_enabled
        try:
            me = await bot.get_me()
            has_topics = getattr(me, "has_topics_enabled", None)
            if has_topics is None and isinstance(getattr(me, "api_kwargs", None), dict):
                has_topics = me.api_kwargs.get("has_topics_enabled")
            self._has_topics_enabled = bool(has_topics)
        except Exception:
            self._has_topics_enabled = False
        return self._has_topics_enabled

    async def _recreate_persistent_topic(
        self, bot, chat_id: int, *, attr: str, name: str, save_cb
    ) -> int | None:
        setattr(self, attr, None)
        try:
            topic = await bot.create_forum_topic(chat_id=chat_id, name=name)
            tid = topic.message_thread_id
            setattr(self, attr, tid)
            try:
                await save_cb(tid)
            except Exception:
                pass
            return tid
        except Exception as exc:
            logger.warning("create_forum_topic for %s failed: %s", name, exc)
            return None

    async def _ensure_persistent_topic(
        self, bot, chat_id: int, *, attr: str, name: str, load_cb, save_cb
    ) -> int | None:
        if not await self._bot_has_topics(bot):
            return None
        tid = getattr(self, attr)
        if tid is None:
            try:
                saved = await load_cb()
                if saved is not None:
                    setattr(self, attr, saved)
                    return saved
            except Exception:
                pass
            return await self._recreate_persistent_topic(
                bot, chat_id, attr=attr, name=name, save_cb=save_cb
            )
        return tid

    async def _recreate_menu_topic(self, bot, chat_id: int) -> int | None:
        return await self._recreate_persistent_topic(
            bot,
            chat_id,
            attr="_menu_thread_id",
            name="🏠 Menu",
            save_cb=self._client.set_menu_thread_id,
        )

    async def _ensure_menu_topic(self, bot, chat_id: int) -> int | None:
        return await self._ensure_persistent_topic(
            bot,
            chat_id,
            attr="_menu_thread_id",
            name="🏠 Menu",
            load_cb=self._client.get_menu_thread_id,
            save_cb=self._client.set_menu_thread_id,
        )

    async def _recreate_deployments_topic(self, bot, chat_id: int) -> int | None:
        return await self._recreate_persistent_topic(
            bot,
            chat_id,
            attr="_deployments_thread_id",
            name="🚀 Deployments",
            save_cb=lambda tid: self._client.set_deployments_state(thread_id=tid),
        )

    async def _ensure_deployments_topic(self, bot, chat_id: int) -> int | None:
        return await self._ensure_persistent_topic(
            bot,
            chat_id,
            attr="_deployments_thread_id",
            name="🚀 Deployments",
            load_cb=self._client.get_deployments_thread_id,
            save_cb=lambda tid: self._client.set_deployments_state(thread_id=tid),
        )

    async def _post_deployment_notice(self, bot, owner_id: int) -> None:
        tid = await self._ensure_deployments_topic(bot, owner_id)
        if tid is None:
            return
        version = get_version_banner()
        commit_msg = get_commit_message()
        host = socket.gethostname()
        prev_version = ""
        try:
            info = await self._client.health()
            version = str(info.get("version") or version)
            commit_msg = str(info.get("commit_message") or commit_msg).strip()
            host = str(info.get("hostname") or host).strip()
            prev_version = str(info.get("last_deployed_version") or "").strip()
        except Exception:
            pass

        is_new_deploy = version != prev_version
        header = (
            f"🚀 **Deployed**  ·  `{version}`"
            if is_new_deploy
            else f"🔄 **Restarted**  ·  `{version}`"
        )
        lines = [header]
        if prev_version and prev_version != version:
            lines.append(f"**Previous:** `{prev_version}`")
        if commit_msg:
            safe_commit = commit_msg.replace("`", "'")
            lines.append(f"**Commit:** `{safe_commit}`")
        if host:
            lines.append(f"**Host:** `{host}`")
        lines.append(f"**Time:** `{datetime.now(UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}`")
        text = "\n".join(lines)

        try:
            await bot.send_message(
                chat_id=owner_id,
                message_thread_id=tid,
                text=text,
                parse_mode="Markdown",
                disable_notification=not is_new_deploy,
            )
        except Exception as exc:
            err = str(exc).lower()
            if "thread" in err or "topic" in err:
                new_tid = await self._recreate_deployments_topic(bot, owner_id)
                if new_tid is not None:
                    await bot.send_message(
                        chat_id=owner_id,
                        message_thread_id=new_tid,
                        text=text,
                        parse_mode="Markdown",
                        disable_notification=not is_new_deploy,
                    )
            else:
                raise

        if is_new_deploy:
            try:
                await self._client.set_deployments_state(last_deployed_version=version)
            except Exception:
                pass

    async def _route_menu_message(self, bot, msg):
        menu_tid = await self._ensure_menu_topic(bot, msg.chat_id)
        if menu_tid is None:
            return msg
        incoming_tid = getattr(msg, "message_thread_id", None)
        if incoming_tid == menu_tid:
            return msg
        return _TopicReplyTarget(
            bot,
            msg.chat_id,
            menu_tid,
            refresh_thread=lambda: self._recreate_menu_topic(bot, msg.chat_id),
        )

    @staticmethod
    def _format_topic_name(company: str, role: str, track: str, run_id: str) -> str:
        c = company.strip()
        r = role.strip()
        if c and r:
            return f"{c} — {r}"[:128]
        if c:
            return f"{c} ({track})"[:128]
        return f"Apply ({track}) #{run_id[:6]}"

    async def _rename_run_thread(
        self, bot, owner_id: int, run_id: str, company: str, role: str, track: str
    ) -> None:
        tid = self._run_to_thread.get(run_id)
        if tid is None or not company.strip():
            return
        name = self._format_topic_name(company, role, track, run_id)
        try:
            await bot.edit_forum_topic(chat_id=owner_id, message_thread_id=tid, name=name)
        except Exception as exc:
            logger.debug("edit_forum_topic failed for %s: %s", run_id, exc)

    async def _ensure_kit_thread(
        self, bot, chat_id: int, job_key: str, job: dict
    ) -> int | None:
        if job_key in self._kit_to_thread:
            return self._kit_to_thread[job_key]
        if await self._bot_has_topics(bot):
            name = self._format_topic_name(
                str(job.get("company") or ""),
                str(job.get("title") or ""),
                str(job.get("track") or "android"),
                job_key,
            )
            try:
                topic = await bot.create_forum_topic(chat_id=chat_id, name=name)
                tid = topic.message_thread_id
                self._kit_to_thread[job_key] = tid
                return tid
            except Exception as exc:
                logger.debug("create_forum_topic failed for kit %s: %s", job_key, exc)
        return None

    async def _ensure_run_thread(
        self, bot, owner_id: int, run_id: str, track: str, status_msg
    ) -> tuple[int | None, int | None]:
        if run_id in self._run_to_thread:
            return self._run_to_thread[run_id], None
        if await self._bot_has_topics(bot):
            try:
                topic = await bot.create_forum_topic(
                    chat_id=owner_id, name=f"Apply ({track}) #{run_id[:6]}"
                )
                tid = topic.message_thread_id
                self._run_to_thread[run_id] = tid
                self._thread_to_run[tid] = run_id
                return tid, None
            except Exception as exc:
                logger.debug("create_forum_topic unavailable, falling back to reply thread: %s", exc)
        if run_id in self._run_root_msg:
            return None, self._run_root_msg[run_id]
        if status_msg and getattr(status_msg, "chat_id", None) == owner_id:
            root_id = status_msg.message_id
        else:
            root_msg = await bot.send_message(
                chat_id=owner_id,
                text=(
                    f"🧵 **Application Thread** (`{track}` · `{run_id}`)\n"
                    "Reply to any message here to answer questions or suggest edits."
                ),
                parse_mode="Markdown",
            )
            root_id = root_msg.message_id
        self._run_root_msg[run_id] = root_id
        self._register_run_message(run_id, root_id)
        return None, root_id

    async def _send_in_thread(
        self, bot, owner_id: int, run_id: str, method_name: str, **kwargs
    ):
        thread_id = self._run_to_thread.get(run_id)
        root_id = self._run_root_msg.get(run_id)
        if thread_id is not None:
            kwargs.setdefault("message_thread_id", thread_id)
        elif root_id is not None:
            kwargs.setdefault(
                "reply_parameters",
                ReplyParameters(message_id=root_id, allow_sending_without_reply=True),
            )
        sent = await getattr(bot, method_name)(chat_id=owner_id, **kwargs)
        self._register_run_message(run_id, getattr(sent, "message_id", None))
        return sent

    def _is_owner(self, user_id: int | None) -> bool:
        return user_id is not None and user_id == self._cfg.telegram.owner_user_id

    def _is_allowed_group(self, chat_id: int) -> bool:
        allowed = self._cfg.telegram.allowed_group_ids
        return not allowed or chat_id in allowed

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not user or not update.message:
            return
        is_owner = self._is_owner(user.id)
        owner_note = (
            "You are configured as the **owner** of this bot."
            if is_owner
            else f"To set yourself as owner, set `TG_OWNER_USER_ID={user.id}`."
        )
        target = (
            await self._route_menu_message(context.bot, update.message)
            if is_owner
            else update.message
        )
        sent = await target.reply_text(
            f"Candidate: {self._cfg.candidate.name}\n"
            f"Version: `{get_version_banner()}`\n"
            f"Your Telegram User ID: `{user.id}`\n"
            f"{owner_note}\n\n"
            "Forward a job post here or use the menu buttons below.",
            reply_markup=inline_menu_keyboard() if is_owner else main_menu_keyboard(),
            parse_mode="Markdown",
        )
        if is_owner and sent is not None:
            try:
                await context.bot.pin_chat_message(
                    chat_id=update.message.chat_id,
                    message_id=sent.message_id,
                    disable_notification=True,
                )
            except Exception:
                pass

    async def cmd_menu(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not user or not update.message or not self._is_owner(user.id):
            return
        target = await self._route_menu_message(context.bot, update.message)
        sent = await target.reply_text(
            f"🏠 **Main Menu**  ·  `{get_version_banner()}`",
            reply_markup=inline_menu_keyboard(),
            parse_mode="Markdown",
        )
        if sent is not None:
            try:
                await context.bot.pin_chat_message(
                    chat_id=update.message.chat_id,
                    message_id=sent.message_id,
                    disable_notification=True,
                )
            except Exception:
                pass

    async def cmd_debug(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not user or not update.message or not self._is_owner(user.id):
            return
        await self._send_debug_toggle(update.message)

    async def cmd_scan(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not user or not update.message or not self._is_owner(user.id):
            return
        await self._trigger_scan(update.message)

    async def cmd_bank(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not user or not update.message or not self._is_owner(user.id):
            return
        await self._send_bank_list(update.message)

    async def cmd_email(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if not user or not update.message or not self._is_owner(user.id):
            return
        if context.args:
            raw = context.args[0].strip()
            if raw.lower() in {"auto", "template"}:
                res = await self._client.set_target_email("")
                await update.message.reply_text(
                    f"📧 Default email set to **Auto** (`{self._cfg.candidate.email_template}`).",
                    reply_markup=main_menu_keyboard(),
                    parse_mode="Markdown",
                )
                return
            if "@" not in raw or "." not in raw.split("@", 1)[1]:
                await update.message.reply_text(
                    "❌ Invalid email. Use `/email someone@domain.com` or `/email auto`.",
                    parse_mode="Markdown",
                )
                return
            res = await self._client.set_target_email(raw)
            await update.message.reply_text(
                f"📧 Default email set to `{res['target_email']}`.",
                reply_markup=main_menu_keyboard(),
                parse_mode="Markdown",
            )
            return
        await self._send_email_picker(update.message)

    def _email_options(self) -> list[str]:
        return [""] + list(self._cfg.candidate.email_aliases)

    def _format_email_label(self, email: str) -> str:
        return email if email else f"Auto ({self._cfg.candidate.email_template})"

    def _email_picker_markup(self, active_email: str) -> InlineKeyboardMarkup:
        rows: list[list[InlineKeyboardButton]] = []
        for idx, opt in enumerate(self._email_options()):
            is_active = opt == active_email
            prefix = "✅ " if is_active else ""
            label = f"{prefix}{'Auto (+slug)' if not opt else opt}"
            rows.append([InlineKeyboardButton(label, callback_data=f"setemail:{idx}")])
        return InlineKeyboardMarkup(rows)

    def _prospect_apply_markup(self, pid: str, active_email: str) -> InlineKeyboardMarkup:
        rows: list[list[InlineKeyboardButton]] = [
            [
                InlineKeyboardButton("Android", callback_data=f"apply:{pid}:android"),
                InlineKeyboardButton("Backend", callback_data=f"apply:{pid}:backend"),
                InlineKeyboardButton("Platform", callback_data=f"apply:{pid}:platform"),
            ]
        ]
        if self._cfg.candidate.email_aliases:
            for idx, opt in enumerate(self._email_options()):
                is_active = opt == active_email
                prefix = "✅ " if is_active else "📧 "
                label = f"{prefix}{'Auto (+slug)' if not opt else opt}"
                rows.append([InlineKeyboardButton(label, callback_data=f"pemail:{pid}:{idx}")])
        return InlineKeyboardMarkup(rows)

    async def _send_email_picker(self, msg, edit: bool = False) -> None:
        info = await self._client.get_email_settings()
        active = str(info.get("target_email") or "")
        text = (
            f"📧 **Application Email**\n"
            f"Current default: `{self._format_email_label(active)}`\n\n"
            "Tap an alias below or send `/email custom@domain.com` (or `/email auto`)."
        )
        kb = self._email_picker_markup(active)
        if edit:
            await msg.edit_text(
                text,
                reply_markup=kb,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )
        else:
            await msg.reply_text(
                text,
                reply_markup=kb,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )

    async def _send_debug_toggle(self, msg) -> None:
        enabled = await self._client.toggle_debug()
        state = "ON" if enabled else "OFF"
        await msg.reply_text(
            f"🛠 Debug milestones: **{state}**",
            reply_markup=main_menu_keyboard(),
            parse_mode="Markdown",
        )

    async def _send_status(self, msg) -> None:
        bank_line = ""
        email_line = ""
        llm = self._cfg.facades.llm_provider
        browser_drv = self._cfg.facades.browser_driver
        version = get_version_banner()
        commit_msg = get_commit_message()
        try:
            info = await self._client.health()
            version = str(info.get("version") or version)
            commit_msg = str(info.get("commit_message") or commit_msg).strip()
            dbg = "ON" if info.get("debug_mode") else "OFF"
            active_email = str(info.get("target_email") or "")
            email_line = f"\n**Email:** `{self._format_email_label(active_email)}`"
            host = str(info.get("hostname") or "").strip()
            runner_txt = f"🟢 Online (`{host}`)" if host else "🟢 Online"
            llm = str(info.get("llm_provider") or llm)
            llm_model = str(info.get("llm_model") or "").strip()
            if llm_model:
                llm = f"{llm} ({llm_model})"
            if info.get("llm_provider_config") and info.get("llm_provider_config") != info.get("llm_provider"):
                llm = f"{llm} [config: {info.get('llm_provider_config')}]"
            browser_drv = str(info.get("browser_driver") or browser_drv)
            if info.get("browser_driver_config") and info.get("browser_driver_config") != info.get("browser_driver"):
                browser_drv = f"{browser_drv} [config: {info.get('browser_driver_config')}]"
            stats = info.get("bank_stats") or {}
            scanning = " (scanning now)" if info.get("is_scanning") else ""
            bank_line = (
                f"\n**Discovery:** `{'ON' if info.get('discovery_enabled') else 'OFF'}`{scanning}\n"
                f"**Job Bank:** `{stats.get('total', 0)}` total "
                f"(`{stats.get('new', 0)}` new, `{stats.get('alerted', 0)}` alerted, "
                f"`{stats.get('applied', 0)}` applied)"
            )
        except Exception as exc:
            dbg = "?"
            runner_txt = f"🔴 Offline ({exc})"
        safe_commit_msg = commit_msg.replace("`", "'")
        commit_part = f" — `{safe_commit_msg}`" if safe_commit_msg else ""
        await msg.reply_text(
            f"**Runner:** {runner_txt}\n"
            f"**Version:** `{version}`{commit_part}\n"
            f"**LLM:** `{llm}`\n"
            f"**Browser:** `{browser_drv}`\n"
            f"**Debug:** `{dbg}`{email_line}{bank_line}",
            reply_markup=main_menu_keyboard(),
            parse_mode="Markdown",
        )

    async def cmd_tokens(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message or not self._is_owner(update.effective_user.id):
            return
        await self._send_tokens_summary(update.message)

    async def cmd_provider(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message or not self._is_owner(update.effective_user.id):
            return
        if context.args:
            arg = context.args[0].strip().lower()
            if arg in {"reset", "default", "config"}:
                await self._apply_provider(update.message, reset=True)
                return
            await self._apply_provider(update.message, name=arg)
            return
        await self._send_provider_picker(update.message)

    @staticmethod
    def _provider_markup(state: dict) -> InlineKeyboardMarkup:
        active = str(state.get("provider") or "")
        rows: list[list[InlineKeyboardButton]] = []
        for name in state.get("choices") or []:
            label = f"✅ {name}" if name == active else name
            rows.append([InlineKeyboardButton(label, callback_data=f"setprov:{name}")])
        if state.get("override"):
            rows.append(
                [
                    InlineKeyboardButton(
                        "↩️ Reset to config default",
                        callback_data="setprov:__reset__",
                    )
                ]
            )
        rows.append(
            [
                InlineKeyboardButton("🎛 agy Model", callback_data="setmodmenu:agy"),
                InlineKeyboardButton("🎛 hermes Model", callback_data="setmodmenu:hermes"),
            ]
        )
        rows.append(
            [
                InlineKeyboardButton("🔄 Refresh Quota", callback_data="setprov:__quota__"),
                InlineKeyboardButton("🌐 Browser", callback_data="menu:browser"),
            ]
        )
        return InlineKeyboardMarkup(rows)

    @staticmethod
    def _format_reset_eta(reset_time: str) -> str:
        if not reset_time or reset_time.startswith("1970-"):
            return ""
        try:
            target = datetime.fromisoformat(reset_time.replace("Z", "+00:00"))
        except ValueError:
            return ""
        secs = int((target - datetime.now(UTC)).total_seconds())
        if secs <= 0:
            return ""
        days, rem = divmod(secs, 86400)
        hours, rem = divmod(rem, 3600)
        mins = rem // 60
        if days > 0:
            return f"{days}d {hours}h"
        if hours > 0:
            return f"{hours}h {mins}m"
        return f"{max(1, mins)}m"

    @classmethod
    def _format_quotas_block(cls, quotas: dict | None) -> str:
        if not quotas:
            return ""
        lines = ["\n\n**Quotas:**"]
        agy_q = quotas.get("agy") or {}
        if agy_q.get("ok"):
            for grp in agy_q.get("groups") or []:
                parts: list[str] = []
                for b in grp.get("buckets") or []:
                    win = b.get("window") or b.get("id") or "limit"
                    pct = b.get("remaining_pct")
                    eta = cls._format_reset_eta(str(b.get("reset_time") or ""))
                    eta_str = f" ({eta})" if eta else ""
                    parts.append(f"{win} `{pct}%`{eta_str}")
                if parts:
                    lines.append(f"• **agy · {grp.get('name')}:** " + " · ".join(parts))
        elif agy_q:
            err = str(agy_q.get("error") or "unavailable").replace("`", "'")
            lines.append(f"• **agy:** _unavailable ({err})_")

        hermes_q = quotas.get("hermes") or {}
        if hermes_q:
            host = hermes_q.get("host") or "local"
            model = hermes_q.get("model") or "default"
            lines.append(f"• **hermes:** `{model}` on `{host}` (no remote quota API)")
        return "\n".join(lines)

    @classmethod
    def _provider_text(cls, state: dict) -> str:
        active = str(state.get("provider") or "?")
        default = str(state.get("config_provider") or "?")
        models = state.get("models") or {}
        agy_m = models.get("agy") or "default"
        hermes_m = models.get("hermes") or "default"
        note = (
            f"\nOverride active (config.yaml default: `{default}`)."
            if active != default
            else "\nMatches config.yaml."
        )
        quota_block = cls._format_quotas_block(state.get("quotas"))
        return (
            f"🧠 **LLM Provider**\nCurrent: `{active}`{note}\n"
            f"Models: `agy={agy_m}` · `hermes={hermes_m}`{quota_block}\n\n"
            "Tap a provider to test and switch, or tap a Model button to change its model."
        )

    async def _send_provider_picker(
        self, msg, edit: bool = False, refresh_quota: bool = False
    ) -> None:
        target_msg = msg
        if not edit:
            target_msg = await msg.reply_text("⏳ Loading providers & quotas...")
        state = await self._client.get_provider(quota=True, refresh=refresh_quota)
        text = self._provider_text(state)
        kb = self._provider_markup(state)
        await target_msg.edit_text(
            text,
            reply_markup=kb,
            parse_mode="Markdown",
            disable_web_page_preview=True,
        )

    async def _apply_provider(self, msg, name: str = "", reset: bool = False) -> None:
        label = "config default" if reset else f"`{name}`"
        busy = await msg.reply_text(f"🧪 Testing {label}...")
        res = await self._client.set_provider("" if reset else name, reset=reset)
        try:
            await busy.delete()
        except Exception:
            pass
        if not res.get("ok"):
            await msg.reply_text(
                f"❌ {res.get('error') or 'switch failed'}", reply_markup=main_menu_keyboard()
            )
            return
        await msg.reply_text(
            f"✅ {res.get('detail') or 'Provider updated'}",
            reply_markup=main_menu_keyboard(),
        )
        await self._send_provider_picker(msg)

    async def cmd_browser(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message or not self._is_owner(update.effective_user.id):
            return
        if context.args:
            arg = context.args[0].strip().lower()
            if arg in {"reset", "default", "config"}:
                await self._apply_browser(update.message, reset=True)
                return
            await self._apply_browser(update.message, name=arg)
            return
        await self._send_browser_picker(update.message)

    @staticmethod
    def _browser_markup(state: dict) -> InlineKeyboardMarkup:
        active = str(state.get("browser_driver") or "")
        rows: list[list[InlineKeyboardButton]] = []
        for name in state.get("choices") or []:
            label = f"✅ {name}" if name == active else name
            rows.append([InlineKeyboardButton(label, callback_data=f"setbrowser:{name}")])
        if state.get("override"):
            rows.append(
                [
                    InlineKeyboardButton(
                        "↩️ Reset to config default",
                        callback_data="setbrowser:__reset__",
                    )
                ]
            )
        rows.append([InlineKeyboardButton("◀ Main Menu", callback_data="menu:home")])
        return InlineKeyboardMarkup(rows)

    @staticmethod
    def _browser_text(state: dict) -> str:
        active = str(state.get("browser_driver") or "")
        cfg_default = str(state.get("config_browser_driver") or "")
        note = f" (overriding config `{cfg_default}`)" if state.get("override") else " (config default)"
        return (
            f"🌐 **Browser Driver**\nCurrent: `{active}`{note}\n\n"
            "Tap a driver to switch immediately:\n"
            "• `agy` — Antigravity browser agent\n"
            "• `hermes` — Hermes CLI browser agent\n"
            "• `playwright` — Local Playwright automation\n"
            "• `cdp` — Attach to existing Chrome via CDP"
        )

    async def _send_browser_picker(self, msg, edit: bool = False) -> None:
        state = await self._client.get_browser()
        text = self._browser_text(state)
        kb = self._browser_markup(state)
        if edit:
            await msg.edit_text(text, reply_markup=kb, parse_mode="Markdown")
        else:
            await msg.reply_text(text, reply_markup=kb, parse_mode="Markdown")

    async def _apply_browser(self, msg, name: str = "", reset: bool = False) -> None:
        res = await self._client.set_browser("" if reset else name, reset=reset)
        if not res.get("ok"):
            await msg.reply_text(
                f"❌ {res.get('error') or 'switch failed'}", reply_markup=main_menu_keyboard()
            )
            return
        await msg.reply_text(
            f"✅ {res.get('detail') or 'Browser driver updated'}",
            reply_markup=main_menu_keyboard(),
        )
        await self._send_browser_picker(msg)

    async def _send_model_picker(self, msg, provider: str, edit: bool = False) -> None:
        p = provider.strip().lower()
        data = await self._client.get_models(p)
        current = str(data.get("model") or "")
        models = data.get("models") or []
        short_p = "a" if p == "agy" else "h"
        rows: list[list[InlineKeyboardButton]] = []
        default_lbl = "✅ Default (CLI config)" if not current else "Default (CLI config)"
        rows.append([InlineKeyboardButton(default_lbl, callback_data=f"setmod:{short_p}:__default__")])
        for m in models:
            mid = str(m.get("id") or "").strip()
            mname = str(m.get("name") or mid).strip()
            if not mid or len(f"setmod:{short_p}:{mid}") > 64:
                continue
            label = f"✅ {mname}" if mid == current else mname
            rows.append([InlineKeyboardButton(label, callback_data=f"setmod:{short_p}:{mid}")])
        rows.append([InlineKeyboardButton("◀ Back to LLM", callback_data="setprov:__back__")])
        cur_label = current or "default"
        text = (
            f"🎛 **{p} Model**\nCurrent: `{cur_label}`\n\n"
            f"Select a model or use `/model {p} <model_id>`."
        )
        kb = InlineKeyboardMarkup(rows)
        if edit:
            await msg.edit_text(text, reply_markup=kb, parse_mode="Markdown")
        else:
            await msg.reply_text(text, reply_markup=kb, parse_mode="Markdown")

    async def cmd_model(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message or not self._is_owner(update.effective_user.id):
            return
        args = list(context.args or [])
        if not args:
            health = await self._client.health()
            active = str(health.get("llm_provider") or "agy")
            await self._send_model_picker(update.message, active)
            return
        if args[0].lower() in {"agy", "hermes"}:
            provider = args[0].lower()
            if len(args) == 1:
                await self._send_model_picker(update.message, provider)
                return
            model_id = "" if args[1].lower() in {"default", "reset"} else args[1].strip()
        else:
            health = await self._client.health()
            provider = str(health.get("llm_provider") or "agy")
            model_id = "" if args[0].lower() in {"default", "reset"} else args[0].strip()
        res = await self._client.set_model(provider, model_id)
        if not res.get("ok"):
            await update.message.reply_text(f"❌ {res.get('error') or 'Failed to set model'}")
            return
        shown = res.get("model") or "default"
        await update.message.reply_text(
            f"✅ `{provider}` model set to `{shown}`.",
            parse_mode="Markdown",
        )

    async def _send_application_item(self, msg, item: dict) -> None:
        company = str(item.get("company") or "Unknown")
        role = str(item.get("role") or "Role")
        email = str(item.get("target_email") or "-")
        url = str(item.get("url") or "")
        status = str(item.get("status") or "")
        lines = [
            f"📄 <b>{html.escape(company)} — {html.escape(role)}</b>",
            f"📧 <b>Email used:</b> <code>{html.escape(email)}</code>",
        ]
        if status:
            lines.append(f"📌 <b>Status:</b> <code>{html.escape(status)}</code>")
        if url:
            lines.append(f"🔗 {html.escape(url)}")

        sent_any_pdf = False
        for key, label in (("cv_pdf_path", "CV"), ("cover_letter_pdf_path", "Cover Letter")):
            pdf_path = self._resolve_readable_pdf(str(item.get(key) or ""))
            if pdf_path is not None:
                sent_any_pdf = True
                with pdf_path.open("rb") as f:
                    await msg.reply_document(
                        document=f,
                        caption=f"📄 {label} — {company} ({email})",
                    )
        if not sent_any_pdf:
            lines.append("\n<i>Note: No PDF file was saved on disk for this entry.</i>")
        await msg.reply_text(
            "\n".join(lines),
            parse_mode="HTML",
            disable_web_page_preview=True,
        )

    async def cmd_cv(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_user or not update.message or not self._is_owner(update.effective_user.id):
            return
        query = " ".join(context.args or []).strip()
        if not query:
            await update.message.reply_text(
                "Usage: <code>/cv &lt;company, email/slug, or job keywords&gt;</code>",
                parse_mode="HTML",
            )
            return
        data = await self._client.search_applications(query, limit=5)
        items = data.get("items") or []
        if not items:
            await update.message.reply_text(
                f"❌ No saved CV matched <code>{html.escape(query)}</code>.",
                parse_mode="HTML",
            )
            return
        if len(items) == 1 or (
            float(items[0].get("match_score") or 0) >= 115.0
            or float(items[0].get("match_score") or 0) - float(items[1].get("match_score") or 0) >= 45.0
        ):
            await self._send_application_item(update.message, items[0])
            return

        lines = [f"🔍 <b>Matches for</b> <code>{html.escape(query)}</code>:\n"]
        rows: list[list[InlineKeyboardButton]] = []
        for idx, it in enumerate(items, start=1):
            comp = str(it.get("company") or "Unknown")
            role = str(it.get("role") or "Role")
            email = str(it.get("target_email") or "")
            email_hint = f" · <code>{html.escape(email)}</code>" if email else ""
            lines.append(f"{idx}. <b>{html.escape(comp)}</b> — {html.escape(role)}{email_hint}")
            short_origin = "d" if it.get("origin") == "discovered" else "r"
            btn_label = f"{idx}. {comp} — {role}"
            if len(btn_label) > 48:
                btn_label = btn_label[:45] + "..."
            rows.append(
                [
                    InlineKeyboardButton(
                        btn_label,
                        callback_data=f"cvget:{short_origin}:{it.get('id')}",
                    )
                ]
            )
        lines.append("\n<i>Tap one to send its CV &amp; email, or refine with /cv &lt;more terms&gt;.</i>")
        await update.message.reply_text(
            "\n".join(lines),
            reply_markup=InlineKeyboardMarkup(rows),
            parse_mode="HTML",
            disable_web_page_preview=True,
        )

    def _resolve_readable_pdf(self, raw_path: str) -> Path | None:
        """Resolve a saved PDF path safely, remapping moved `generated_applications/` paths."""
        raw = raw_path.strip()
        if not raw:
            return None
        candidates = [Path(raw)]
        marker = "generated_applications/"
        if marker in raw:
            rel = raw.split(marker, 1)[1].lstrip("/")
            if rel:
                candidates.append(self._cfg.candidate.output_dir / rel)
        for cand in candidates:
            try:
                if cand.is_file():
                    return cand
            except OSError:
                continue
        return None

    async def _cleanup_job_topic(
        self, bot, chat_id: int, thread_id: int | None
    ) -> bool:
        """Keep topics intact on mobile clients; never delete active forum topics."""
        _ = (bot, chat_id, thread_id)
        return False

    @staticmethod
    def _fmt_tok(n: int | float) -> str:
        return f"{int(n):,}"

    @staticmethod
    def _safe_label(text: str, max_len: int = 36) -> str:
        cleaned = (text or "-").replace("`", "'").replace("_", " ").replace("*", " ").strip()
        return cleaned[: max_len - 3] + "..." if len(cleaned) > max_len else cleaned

    def _format_bucket_line(self, title: str, b: dict) -> str:
        calls = int(b.get("calls") or 0)
        total = self._fmt_tok(b.get("total_tokens") or 0)
        in_t = self._fmt_tok(b.get("input_tokens") or 0)
        out_t = self._fmt_tok(b.get("output_tokens") or 0)
        think_t = int(b.get("thinking_tokens") or 0)
        cache_t = int(b.get("cache_read_tokens") or 0)
        extras = []
        if think_t:
            extras.append(f"think `{self._fmt_tok(think_t)}`")
        if cache_t:
            extras.append(f"cache `{self._fmt_tok(cache_t)}`")
        extra_str = f" · {', '.join(extras)}" if extras else ""
        return (
            f"• **{title}:** `{total}` tok (`{calls}` calls)\n"
            f"  in `{in_t}` · out `{out_t}`{extra_str}"
        )

    async def _send_tokens_summary(self, msg, edit: bool = False) -> None:
        try:
            summary = await self._client.get_token_summary()
        except Exception as exc:
            err = f"❌ Could not fetch token usage: {exc}"
            if edit:
                await msg.edit_text(err)
            else:
                await msg.reply_text(err, reply_markup=main_menu_keyboard())
            return

        all_time = summary.get("all_time") or {}
        last_7d = summary.get("last_7d") or {}
        today = summary.get("today") or {}

        lines = [
            "🪙 **Token Usage Overview**",
            self._format_bucket_line("Today", today),
            self._format_bucket_line("Last 7d", last_7d),
            self._format_bucket_line("All-time", all_time),
        ]

        by_op = summary.get("by_operation") or []
        total_all = max(1, int(all_time.get("total_tokens") or 0))
        if by_op:
            lines.append("\n**By Operation:**")
            for row in by_op[:10]:
                tok = int(row.get("total_tokens") or 0)
                pct = (tok * 100.0) / total_all if all_time.get("total_tokens") else 0.0
                lines.append(
                    f"• `{row['operation']}`: `{self._fmt_tok(tok)}` "
                    f"({pct:.1f}%, `{row['calls']}` calls, "
                    f"in `{self._fmt_tok(row['input_tokens'])}` / out `{self._fmt_tok(row['output_tokens'])}`)"
                )

        by_model = summary.get("by_provider_model") or []
        if by_model:
            lines.append("\n**By Provider / Model:**")
            for row in by_model[:6]:
                model = row.get("model") or "default"
                lines.append(
                    f"• `{row['provider']}` / `{model}`: "
                    f"`{self._fmt_tok(row['total_tokens'])}` (`{row['calls']}` calls)"
                )

        if not all_time.get("calls"):
            lines.append("\n_No token usage recorded yet. Run a scan or application to start tracking._")

        kb = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("📜 History (Calls)", callback_data="tokens:calls:0"),
                    InlineKeyboardButton("📊 By Run", callback_data="tokens:runs:0"),
                ],
                [InlineKeyboardButton("🔄 Refresh", callback_data="tokens:summary")],
            ]
        )
        text = "\n".join(lines)
        if edit:
            await msg.edit_text(
                text,
                reply_markup=kb,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )
        else:
            await msg.reply_text(
                text,
                reply_markup=kb,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )

    async def _send_tokens_history(
        self, msg, mode: str = "calls", offset: int = 0, edit: bool = True
    ) -> None:
        limit = 8 if mode == "calls" else 6
        try:
            data = await self._client.get_token_history(mode=mode, limit=limit, offset=offset)
        except Exception as exc:
            await msg.edit_text(f"❌ Could not fetch token history: {exc}")
            return

        items = data.get("items") or []
        total = int(data.get("total") or 0)
        title = "📜 **Token History (Recent Calls)**" if mode == "calls" else "📊 **Token Usage by Run**"
        lines = [f"{title} (`{total}` total)"]

        if not items:
            lines.append("\n_No history entries yet._")
        elif mode == "calls":
            for it in items:
                ts = datetime.fromtimestamp(float(it.get("created_at") or 0)).strftime("%m-%d %H:%M")
                label = self._safe_label(it.get("label") or it.get("source_type") or "-")
                dur = float(it.get("duration_seconds") or 0.0)
                lines.append(
                    f"• `{ts}` `{it['operation']}` — {label}\n"
                    f"  `{self._fmt_tok(it['total_tokens'])}` tok "
                    f"(in `{self._fmt_tok(it['input_tokens'])}` · out `{self._fmt_tok(it['output_tokens'])}` · {dur:.1f}s)"
                )
        else:
            for it in items:
                ts = datetime.fromtimestamp(float(it.get("last_at") or 0)).strftime("%m-%d %H:%M")
                label = self._safe_label(it.get("label") or it.get("run_id") or "-")
                track = it.get("track") or "-"
                status = it.get("status") or "-"
                lines.append(
                    f"• `{ts}` **{label}** (`{track}`, `{status}`)\n"
                    f"  `{self._fmt_tok(it['total_tokens'])}` tok across `{it['calls']}` calls "
                    f"(in `{self._fmt_tok(it['input_tokens'])}` · out `{self._fmt_tok(it['output_tokens'])}`)"
                )

        nav_row: list[InlineKeyboardButton] = []
        if offset > 0:
            prev_off = max(0, offset - limit)
            nav_row.append(InlineKeyboardButton("⬅️ Prev", callback_data=f"tokens:{mode}:{prev_off}"))
        if offset + limit < total:
            nav_row.append(InlineKeyboardButton("Next ➡️", callback_data=f"tokens:{mode}:{offset + limit}"))

        buttons: list[list[InlineKeyboardButton]] = []
        if nav_row:
            buttons.append(nav_row)
        other_btn = (
            InlineKeyboardButton("📊 By Run", callback_data="tokens:runs:0")
            if mode == "calls"
            else InlineKeyboardButton("📜 Calls", callback_data="tokens:calls:0")
        )
        buttons.append(
            [
                InlineKeyboardButton("⬅️ Summary", callback_data="tokens:summary"),
                other_btn,
                InlineKeyboardButton("🔄 Refresh", callback_data=f"tokens:{mode}:{offset}"),
            ]
        )
        kb = InlineKeyboardMarkup(buttons)
        text = "\n".join(lines)
        if edit:
            await msg.edit_text(
                text,
                reply_markup=kb,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )
        else:
            await msg.reply_text(
                text,
                reply_markup=kb,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )

    async def _trigger_scan(self, msg) -> None:
        try:
            res = await self._client.trigger_discovery(wait=False)
        except Exception as exc:
            await msg.reply_text(f"❌ Could not start scan: {exc}", reply_markup=main_menu_keyboard())
            return
        if res.get("started"):
            await msg.reply_text(
                "🔍 Discovery scan started. Matching jobs will arrive here in DM.",
                reply_markup=main_menu_keyboard(),
            )
        else:
            await msg.reply_text(
                "⏳ A discovery scan is already running.",
                reply_markup=main_menu_keyboard(),
            )

    @staticmethod
    def _prep_badge(job: dict) -> str:
        ps = str(job.get("prep_status") or "none")
        return {
            "ready": "✅",
            "preparing": "⏳",
            "queued": "⏳",
            "failed": "❌",
        }.get(ps, "⚪")

    @staticmethod
    def _discovered_job_keyboard(job: dict) -> InlineKeyboardMarkup:
        key = job["job_key"]
        return InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton("📦 Send Kit", callback_data=f"dkit:{key}"),
                    InlineKeyboardButton("✅ Applied", callback_data=f"dmark:{key}:applied"),
                    InlineKeyboardButton("⏭ Skip", callback_data=f"ddismiss:{key}"),
                ]
            ]
        )

    @classmethod
    def _format_discovered_job_text(cls, job: dict) -> str:
        loc = job.get("location") or "Unspecified"
        reason = job.get("match_reason") or ""
        badge = cls._prep_badge(job)
        prep_note = "Kit ready" if job.get("prep_status") == "ready" else "Kit tailoring in background"
        return (
            f"🎯 **Match {job['match_score']}/100** (`{job.get('track', 'android')}`) · {badge} {prep_note}\n"
            f"**{job['company']}** — {job['title']}\n"
            f"📍 {loc} · 🔗 `{job['source']}`\n"
            f"{reason}\n"
            f"{job['url']}"
        )

    @staticmethod
    def _format_question_drafts_text(
        company: str,
        title: str,
        url: str | None,
        drafts: list[dict],
    ) -> str:
        header = f"📝 **Application Questions — {company} ({title})**\n"
        if url:
            header += f"🔗 {url}\n"
        if not drafts:
            return (
                header
                + "\nℹ️ No required open-ended prose questions were detected on the application form."
            )
        parts = [header]
        for idx, d in enumerate(drafts, start=1):
            q = str(d.get("question") or "").strip()
            ans = str(d.get("draft_answer") or "").strip() or "_(No draft generated)_"
            parts.append(f"**{idx}. {q}**\n```text\n{ans}\n```")
        text = "\n".join(parts)
        if len(text) > 3900:
            text = text[:3880] + "\n\n…(truncated)"
        return text

    async def _send_job_kit(
        self,
        bot,
        chat_id: int,
        job: dict,
        thread_id: int | None = None,
    ) -> None:
        company = str(job.get("company") or "Job")
        title = str(job.get("title") or "")
        url = job.get("url") or ""
        track = job.get("track") or "android"
        score = job.get("match_score")
        score_part = (
            f" · Match `{score}/100`"
            if score is not None and job.get("source") != "manual"
            else ""
        )
        target_email = str(job.get("target_email") or "").strip()
        email_line = f"📧 Email: `{target_email}`\n" if target_email else ""
        cand = self._cfg.candidate
        quick_fill_lines = []
        for label, val in (
            ("🔗 LinkedIn", getattr(cand, "linkedin", "")),
            ("💻 GitHub", getattr(cand, "github", "")),
            ("📍 Location", getattr(cand, "location", "")),
            ("🛂 Work Auth", getattr(cand, "work_authorization", "")),
            ("💶 Salary", getattr(cand, "salary_expectation", "")),
        ):
            v = str(val or "").strip()
            if v:
                quick_fill_lines.append(f"{label}: `{v}`")
        quick_fill_block = ("\n".join(quick_fill_lines) + "\n") if quick_fill_lines else ""
        url_line = f"🔗 {url}" if url else ""
        summary = (
            f"📦 **Application Kit: {company} — {title}**\n"
            f"Track: `{track}`{score_part}\n"
            f"{email_line}"
            f"{quick_fill_block}"
            f"{url_line}"
        ).rstrip()
        send_kw: dict = {"chat_id": chat_id}
        if thread_id is not None:
            send_kw["message_thread_id"] = thread_id

        await self._send_markdown_safe(
            bot,
            text=summary,
            disable_web_page_preview=True,
            **send_kw,
        )
        for key, label in (
            ("cv_pdf_path", "CV"),
            ("cover_letter_pdf_path", "Cover Letter"),
        ):
            pdf_path = self._resolve_readable_pdf(str(job.get(key) or ""))
            if pdf_path is not None:
                with pdf_path.open("rb") as f:
                    await bot.send_document(
                        document=f,
                        caption=f"📄 Tailored {label} — {company}",
                        **send_kw,
                    )
        drafts = list(job.get("question_drafts") or [])
        q_text = self._format_question_drafts_text(company, title, url, drafts)
        job_key = str(job.get("job_key") or "").strip()
        kit_kb = (
            InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            "✅ Mark Applied", callback_data=f"dmark:{job_key}:applied"
                        ),
                        InlineKeyboardButton("🗑 Scrap", callback_data=f"ddismiss:{job_key}"),
                    ],
                    [
                        InlineKeyboardButton(
                            "🔄 Rerun Kit", callback_data=f"dkit_rerun:{job_key}"
                        )
                    ],
                ]
            )
            if job_key
            else None
        )
        await self._send_markdown_safe(
            bot,
            text=q_text,
            disable_web_page_preview=True,
            reply_markup=kit_kb,
            **send_kw,
        )

    @staticmethod
    async def _send_markdown_safe(bot, **kwargs) -> None:
        """Send with Markdown, falling back to plain text if Telegram rejects entities."""
        try:
            await bot.send_message(parse_mode="Markdown", **kwargs)
        except Exception as exc:
            if "parse" in str(exc).lower() or "entity" in str(exc).lower() or "can't find end" in str(exc).lower() or "bad request" in type(exc).__name__.lower():
                await bot.send_message(**kwargs)
            else:
                raise

    async def _send_bank_list(
        self,
        msg,
        edit: bool = False,
        status_filter: str = "unreviewed",
        page: int = 0,
    ) -> None:
        page_size = 5
        page = max(0, page)
        if status_filter not in {"unreviewed", "ready", "applied", "all"}:
            status_filter = "unreviewed"

        data = await self._client.list_discovered_jobs(
            status=status_filter,
            limit=page_size,
            offset=page * page_size,
            min_score=0,
        )
        stats = data.get("stats") or {}
        jobs = data.get("jobs") or []
        total = int(data.get("total") if data.get("total") is not None else len(jobs))
        total_pages = max(1, (total + page_size - 1) // page_size)
        if page >= total_pages and total > 0:
            page = total_pages - 1
            data = await self._client.list_discovered_jobs(
                status=status_filter,
                limit=page_size,
                offset=page * page_size,
                min_score=0,
            )
            jobs = data.get("jobs") or []

        header = (
            f"🏦 **Job Bank** (`{stats.get('total', 0)}` total · "
            f"`{stats.get('ready', 0)}` ready · `{stats.get('new', 0)}` new · "
            f"`{stats.get('alerted', 0)}` alerted · `{stats.get('applied', 0)}` applied)\n"
        )
        if stats.get("last_summary"):
            header += f"Last scan: `{stats['last_summary']}`\n"

        filter_tabs = [
            ("unreviewed", "Unreviewed"),
            ("ready", "Ready"),
            ("applied", "Applied"),
            ("all", "All"),
        ]
        filter_row = [
            InlineKeyboardButton(
                f"• {label}" if key == status_filter else label,
                callback_data=f"bank:{key}:0",
            )
            for key, label in filter_tabs
        ]

        if not jobs:
            text = header + f"\nNo `{status_filter}` jobs in the bank. Tap `🔍 Scan` or switch filter."
            kb = InlineKeyboardMarkup(
                [
                    filter_row,
                    [
                        InlineKeyboardButton("◀ Menu", callback_data="menu:home"),
                        InlineKeyboardButton("🔄 Refresh", callback_data=f"bank:{status_filter}:0"),
                    ],
                ]
            )
            if edit:
                await msg.edit_text(text, reply_markup=kb, parse_mode="Markdown")
            else:
                await msg.reply_text(text, reply_markup=kb, parse_mode="Markdown")
            return

        start_num = page * page_size + 1
        lines = [header, f"**{status_filter.capitalize()}** (page {page + 1}/{total_pages}, {total} matching):"]
        buttons: list[list[InlineKeyboardButton]] = [filter_row]
        for idx, j in enumerate(jobs, start=start_num):
            badge = self._prep_badge(j)
            safe_title = str(j.get("title") or "").replace("[", "(").replace("]", ")")
            job_url = str(j.get("url") or "").strip()
            title_part = f"[{safe_title}]({job_url})" if job_url else safe_title
            lines.append(
                f"{idx}. {badge} `[{j['match_score']}]` **{j['company']}** — {title_part} "
                f"({j.get('location') or 'Remote'})"
            )
            buttons.append(
                [
                    InlineKeyboardButton(
                        f"📦 #{idx} Kit",
                        callback_data=f"dkit:{j['job_key']}",
                    ),
                    InlineKeyboardButton(
                        f"✅ #{idx}",
                        callback_data=f"dmark:{j['job_key']}:applied:{status_filter}:{page}",
                    ),
                    InlineKeyboardButton(
                        f"⏭ #{idx}",
                        callback_data=f"ddismiss:{j['job_key']}:{status_filter}:{page}",
                    ),
                ]
            )

        nav_row: list[InlineKeyboardButton] = []
        if page > 0:
            nav_row.append(
                InlineKeyboardButton("◀ Prev", callback_data=f"bank:{status_filter}:{page - 1}")
            )
        nav_row.append(
            InlineKeyboardButton("◀ Menu", callback_data="menu:home")
        )
        nav_row.append(
            InlineKeyboardButton("🔄 Refresh", callback_data=f"bank:{status_filter}:{page}")
        )
        if (page + 1) < total_pages:
            nav_row.append(
                InlineKeyboardButton("Next ▶", callback_data=f"bank:{status_filter}:{page + 1}")
            )
        buttons.append(nav_row)

        kb = InlineKeyboardMarkup(buttons)
        text = "\n".join(lines)
        if edit:
            await msg.edit_text(
                text,
                reply_markup=kb,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )
        else:
            await msg.reply_text(
                text,
                reply_markup=kb,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )

    async def _send_jobs_list(self, msg, edit: bool = False) -> None:
        data = await self._client.list_runs(limit=8)
        runs = data.get("runs") or []
        if not runs:
            text = "No active or failed job runs. Forward a job link here to start."
            if edit:
                await msg.edit_text(
                    text,
                    reply_markup=InlineKeyboardMarkup(
                        [[InlineKeyboardButton("🔄 Refresh List", callback_data="menu:jobs")]]
                    ),
                )
            else:
                await msg.reply_text(text, reply_markup=main_menu_keyboard())
            return

        lines = ["**Active / Pending Job Runs:**"]
        buttons: list[list[InlineKeyboardButton]] = []
        for idx, r in enumerate(runs, start=1):
            label = r.get("company") or r.get("url") or r["prospect_id"]
            if label.startswith(("http://", "https://")):
                label = re.sub(r"^https?://(?:www\.)?", "", label).rstrip("/")
            short_label = label[:26] + ("…" if len(label) > 26 else "")
            if len(label) > 34:
                label = label[:31] + "..."
            lines.append(f"{idx}. `{r['status']}` — {label} ({r['track']})")
            buttons.append(
                [
                    InlineKeyboardButton(
                        f"🔄 #{idx} {short_label}",
                        callback_data=f"apply:{r['prospect_id']}:{r['track']}",
                    ),
                    InlineKeyboardButton(
                        f"❌ #{idx}",
                        callback_data=f"jcancel:{r['run_id']}",
                    ),
                ]
            )
        buttons.append([InlineKeyboardButton("🔄 Refresh List", callback_data="menu:jobs")])
        kb = InlineKeyboardMarkup(buttons)
        text = "\n".join(lines)
        if edit:
            await msg.edit_text(
                text,
                reply_markup=kb,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )
        else:
            await msg.reply_text(
                text,
                reply_markup=kb,
                parse_mode="Markdown",
                disable_web_page_preview=True,
            )

    async def on_group_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        msg = update.effective_message
        chat = update.effective_chat
        if not msg or not chat or not self._is_allowed_group(chat.id):
            return

        text = msg.text or msg.caption or ""
        entities = msg.entities or msg.caption_entities
        url = extract_first_url(text, entities)
        bot_username = (context.bot.username or "").lower()
        mentioned = bool(bot_username and f"@{bot_username}" in text.lower())
        if not url and "#job" not in text.lower() and not mentioned:
            return

        pid = await self._client.create_prospect(chat.id, msg.message_id, text, url)
        self._group_messages[(chat.id, msg.message_id)] = pid
        if len(self._group_messages) > 2000:
            self._group_messages.pop(next(iter(self._group_messages)), None)

        if not mentioned and "#job" not in text.lower():
            return

        owner_name = self._cfg.candidate.name.split()[0]
        keyboard = InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(
                        f"🚀 Apply: {owner_name} (Android)",
                        callback_data=f"apply:{pid}:android",
                    ),
                    InlineKeyboardButton("Backend", callback_data=f"apply:{pid}:backend"),
                    InlineKeyboardButton("Platform", callback_data=f"apply:{pid}:platform"),
                ]
            ]
        )
        await msg.reply_text(
            f"📌 **Prospect detected** for **{self._cfg.candidate.name}**\n"
            f"Only `{owner_name}` can trigger this bot.",
            reply_markup=keyboard,
            parse_mode="Markdown",
        )

    async def on_message_reaction(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        mr = update.message_reaction
        if not mr or not mr.user or not self._is_owner(mr.user.id):
            return
        if not self._is_allowed_group(mr.chat.id):
            return

        old_emojis = {
            r.emoji for r in (mr.old_reaction or ()) if isinstance(r, ReactionTypeEmoji)
        }
        added_emojis = [
            r.emoji
            for r in (mr.new_reaction or ())
            if isinstance(r, ReactionTypeEmoji) and r.emoji not in old_emojis
        ]
        if not added_emojis:
            return

        chosen_emoji = added_emojis[-1]
        track = emoji_to_track(chosen_emoji)
        pid = self._group_messages.get((mr.chat.id, mr.message_id))
        if not pid:
            await context.bot.send_message(
                chat_id=self._cfg.telegram.owner_user_id,
                text=(
                    f"Saw your {chosen_emoji} reaction on message #{mr.message_id}, "
                    "but I don't have that message cached. Forward it here in DM instead."
                ),
            )
            return

        try:
            await context.bot.set_message_reaction(
                chat_id=mr.chat.id,
                message_id=mr.message_id,
                reaction=[ReactionTypeEmoji("👀")],
            )
        except Exception:
            pass

        task = asyncio.create_task(
            self._deliver_prospect_kit(
                context.bot,
                self._cfg.telegram.owner_user_id,
                None,
                pid,
                track,
            )
        )
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def on_dm_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        msg = update.effective_message
        user = update.effective_user
        if not msg or not user or not self._is_owner(user.id):
            return

        text = msg.text or msg.caption or ""
        menu_handlers = {
            _BTN_JOBS: self._send_jobs_list,
            _BTN_BANK: self._send_bank_list,
            _BTN_SCAN: self._trigger_scan,
            _BTN_EMAIL: self._send_email_picker,
            _BTN_DEBUG: self._send_debug_toggle,
            _BTN_STATUS: self._send_status,
            _BTN_TOKENS: self._send_tokens_summary,
            _BTN_LLM: self._send_provider_picker,
            _BTN_BROWSER: self._send_browser_picker,
        }
        handler = menu_handlers.get(text)
        if handler is not None:
            target = await self._route_menu_message(context.bot, msg)
            await handler(target)
            return

        if self._pending_auth_id and text.strip():
            auth_id = self._pending_auth_id
            res = await self._client.submit_agy_auth(text, auth_id=auth_id)
            self._pending_auth_id = ""
            if res.get("ok"):
                await msg.reply_text("🔑 Auth code sent to agy — resuming...")
            else:
                await msg.reply_text(
                    f"⚠️ {res.get('error') or 'Auth prompt expired'}. If agy retries, a new link will appear."
                )
            return

        thread_run_id = self._resolve_run_from_message(msg)
        if thread_run_id:
            await self._handle_thread_reply(msg, context, thread_run_id, text)
            return

        url = extract_first_url(text, msg.entities or msg.caption_entities)
        email_override = extract_email_override(text)
        if self._active_question_run_id and not url and not email_override:
            run_id = self._active_question_run_id
            self._active_question_run_id = None
            await self._client.send_answer(run_id, text)
            await msg.reply_text("Got it, continuing application...")
            return

        if not url and len(text.strip()) < 40:
            await msg.reply_text(
                "Send or forward a job post with a URL (or paste a full job description) to start a new application.\n\n"
                "💡 To answer or suggest changes for an active application, **reply** to a message in its thread.",
                parse_mode="Markdown",
            )
            return

        pid = await self._client.create_prospect(
            msg.chat_id, msg.message_id, text, url, target_email=email_override
        )
        active_email = email_override
        if not active_email:
            try:
                email_info = await self._client.get_email_settings()
                active_email = str(email_info.get("target_email") or "")
            except Exception:
                active_email = ""
        keyboard = self._prospect_apply_markup(pid, active_email)
        await msg.reply_text(
            f"Choose role track to apply:\nEmail: `{self._format_email_label(active_email)}`",
            reply_markup=keyboard,
            parse_mode="Markdown",
        )

    async def _handle_thread_reply(
        self,
        msg,
        context: ContextTypes.DEFAULT_TYPE,
        run_id: str,
        text: str,
    ) -> None:
        try:
            state = await self._client.get_run(run_id, since=0)
        except Exception as exc:
            await msg.reply_text(f"❌ Could not inspect run `{run_id}`: {exc}", parse_mode="Markdown")
            return

        if state.get("pending_question"):
            await self._client.send_answer(run_id, text)
            if self._active_question_run_id == run_id:
                self._active_question_run_id = None
            await msg.reply_text("✅ Got it, continuing application...")
            return

        if state.get("pending_confirm"):
            await self._client.send_confirm(run_id, False, feedback=text)
            confirm_msg_id = self._confirm_msgs.pop(run_id, None)
            if confirm_msg_id is not None:
                try:
                    await context.bot.edit_message_reply_markup(
                        chat_id=msg.chat_id,
                        message_id=confirm_msg_id,
                        reply_markup=None,
                    )
                except Exception:
                    pass
            await msg.reply_text("✏️ Applying your suggestions and refreshing the preview...")
            return

        if state.get("status") in _TERMINAL_STATUSES:
            await msg.reply_text(
                f"ℹ️ This application is already `{state['status']}`. "
                "Send a standalone message (without replying to this thread) to start a new job.",
                parse_mode="Markdown",
            )
            return

        await msg.reply_text(
            "⏳ This application is still processing. Wait for a question or the submit preview before sending suggestions."
        )

    async def on_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if not query or not query.data:
            return

        if not self._is_owner(query.from_user.id):
            await query.answer(
                f"⛔ Only {self._cfg.candidate.name} can trigger this bot.",
                show_alert=True,
            )
            return

        parts = query.data.split(":")
        action = parts[0]

        if action == "setemail" and len(parts) == 2:
            options = self._email_options()
            try:
                idx = int(parts[1])
                chosen = options[idx]
            except (ValueError, IndexError):
                await query.answer("Unknown email option", show_alert=True)
                return
            await self._client.set_target_email(chosen)
            await query.answer(f"Default: {self._format_email_label(chosen)}"[:60])
            if query.message:
                await self._send_email_picker(query.message, edit=True)
            return

        if action == "pemail" and len(parts) == 3:
            pid = parts[1]
            options = self._email_options()
            try:
                idx = int(parts[2])
                chosen = options[idx]
            except (ValueError, IndexError):
                await query.answer("Unknown email option", show_alert=True)
                return
            await self._client.set_prospect_email(pid, chosen)
            await query.answer(f"Email: {self._format_email_label(chosen)}"[:60])
            if query.message:
                await query.edit_message_text(
                    f"Choose role track to apply:\nEmail: `{self._format_email_label(chosen)}`",
                    reply_markup=self._prospect_apply_markup(pid, chosen),
                    parse_mode="Markdown",
                )
            return

        if action == "setbrowser" and len(parts) == 2:
            reset = parts[1] == "__reset__"
            res = await self._client.set_browser("" if reset else parts[1], reset=reset)
            if not res.get("ok"):
                await query.answer(res.get("error") or "Switch failed", show_alert=True)
                return
            await query.answer(str(res.get("detail") or f"Browser: {res.get('browser_driver')}"))
            if query.message:
                await self._send_browser_picker(query.message, edit=True)
            return

        if action == "setprov" and len(parts) == 2:
            if parts[1] == "__back__":
                await query.answer()
                if query.message:
                    await self._send_provider_picker(query.message, edit=True)
                return
            if parts[1] == "__quota__":
                await query.answer("Refreshing quota...")
                if query.message:
                    await self._send_provider_picker(
                        query.message, edit=True, refresh_quota=True
                    )
                return
            reset = parts[1] == "__reset__"
            await query.answer("Testing provider...")
            res = await self._client.set_provider("" if reset else parts[1], reset=reset)
            if not query.message:
                return
            if not res.get("ok"):
                await query.message.edit_text(
                    f"❌ {res.get('error') or 'switch failed'}",
                    reply_markup=self._provider_markup(res),
                )
                return
            await self._send_provider_picker(query.message, edit=True)
            return

        if action == "setmodmenu" and len(parts) == 2:
            await query.answer("Loading models...")
            if query.message:
                await self._send_model_picker(query.message, parts[1], edit=True)
            return

        if action == "setmod" and len(parts) >= 3:
            short_p = parts[1]
            provider = "agy" if short_p == "a" else "hermes"
            model_id = "" if parts[2] == "__default__" else ":".join(parts[2:])
            res = await self._client.set_model(provider, model_id)
            if not res.get("ok"):
                await query.answer(res.get("error") or "Failed", show_alert=True)
                return
            await query.answer(f"{provider}: {res.get('model') or 'default'}")
            if query.message:
                await self._send_model_picker(query.message, provider, edit=True)
            return

        if action == "cvget" and len(parts) == 3:
            item = await self._client.get_application(parts[1], parts[2])
            if not item:
                await query.answer("Application not found", show_alert=True)
                return
            await query.answer("Sending...")
            if query.message:
                await self._send_application_item(query.message, item)
            return

        if action == "menu" and len(parts) == 2 and parts[1] == "jobs":
            await query.answer("Refreshing...")
            if query.message:
                await self._send_jobs_list(query.message, edit=True)
            return

        if action == "jcancel" and len(parts) == 2:
            run_id = parts[1]
            await self._client.cancel_run(run_id)
            await query.answer("Cancelled")
            if query.message:
                await self._send_jobs_list(query.message, edit=True)
            return

        if action == "menu" and len(parts) == 2:
            sub = parts[1]
            if not query.message:
                await query.answer()
                return
            if sub == "bank":
                await query.answer("Loading bank...")
                await self._send_bank_list(query.message, edit=True)
            elif sub == "jobs":
                await query.answer("Loading jobs...")
                await self._send_jobs_list(query.message, edit=True)
            elif sub == "email":
                await query.answer("Loading emails...")
                await self._send_email_picker(query.message, edit=True)
            elif sub == "tokens":
                await query.answer("Loading tokens...")
                await self._send_tokens_summary(query.message, edit=True)
            elif sub == "llm":
                await query.answer("Loading providers...")
                await self._send_provider_picker(query.message, edit=True)
            elif sub == "browser":
                await query.answer("Loading browser drivers...")
                await self._send_browser_picker(query.message, edit=True)
            elif sub == "scan":
                await query.answer("Starting scan...")
                await self._trigger_scan(query.message)
            elif sub == "debug":
                await query.answer("Toggling debug...")
                await self._send_debug_toggle(query.message)
            elif sub == "status":
                await query.answer("Loading status...")
                await self._send_status(query.message)
            elif sub == "home":
                await query.answer()
                await query.message.edit_text(
                    f"🏠 **Main Menu**  ·  `{get_version_banner()}`",
                    reply_markup=inline_menu_keyboard(),
                    parse_mode="Markdown",
                )
            else:
                await query.answer()
            return

        if action == "bank" and len(parts) >= 3:
            status_filter = parts[1]
            try:
                page = int(parts[2])
            except ValueError:
                page = 0
            await query.answer("Loading...")
            if query.message:
                await self._send_bank_list(
                    query.message, edit=True, status_filter=status_filter, page=page
                )
            return

        if action == "tokens":
            sub = parts[1] if len(parts) > 1 else "summary"
            await query.answer("Loading...")
            if query.message:
                if sub == "summary":
                    await self._send_tokens_summary(query.message, edit=True)
                elif sub in {"calls", "runs"}:
                    offset = int(parts[2]) if len(parts) > 2 else 0
                    await self._send_tokens_history(
                        query.message, mode=sub, offset=offset, edit=True
                    )
            return

        if action == "ddismiss" and len(parts) >= 2:
            job_key = parts[1]
            await self._client.dismiss_discovered_job(job_key)
            await query.answer("Skipped")
            if query.message:
                if len(parts) == 4:
                    await self._send_bank_list(
                        query.message,
                        edit=True,
                        status_filter=parts[2],
                        page=int(parts[3]) if parts[3].isdigit() else 0,
                    )
                else:
                    tid = getattr(query.message, "message_thread_id", None)
                    deleted = await self._cleanup_job_topic(context.bot, query.message.chat_id, tid)
                    if not deleted:
                        await query.edit_message_reply_markup(reply_markup=None)
                        await query.message.reply_text("🗑 Scrapped from bank.")
            return

        if action == "dmark" and len(parts) >= 3 and parts[2] == "applied":
            job_key = parts[1]
            await self._client.mark_discovered_applied(job_key)
            await query.answer("Marked as Applied ✅")
            if query.message:
                if len(parts) == 5:
                    await self._send_bank_list(
                        query.message,
                        edit=True,
                        status_filter=parts[3],
                        page=int(parts[4]) if parts[4].isdigit() else 0,
                    )
                else:
                    tid = getattr(query.message, "message_thread_id", None)
                    deleted = await self._cleanup_job_topic(context.bot, query.message.chat_id, tid)
                    if not deleted:
                        await query.edit_message_reply_markup(reply_markup=None)
                        await query.message.reply_text("✅ Marked as Applied.")
            return

        if action in ("dkit", "dkit_rerun") and len(parts) == 2:
            job_key = parts[1]
            force = action == "dkit_rerun"
            await query.answer("Rerunning kit..." if force else "Preparing kit...")
            chat_id = query.message.chat_id if query.message else self._cfg.telegram.owner_user_id
            thread_id = getattr(query.message, "message_thread_id", None) if query.message else None

            async def _deliver_kit() -> None:
                send_kw: dict = {"chat_id": chat_id}
                if thread_id is not None:
                    send_kw["message_thread_id"] = thread_id
                wait_msg = await context.bot.send_message(
                    text="⏳ Rerunning kit (CV, Cover Letter, and form questions)..."
                    if force
                    else "⏳ Preparing CV, Cover Letter, and form questions...",
                    **send_kw,
                )
                try:
                    res = await self._client.prepare_discovered_job(job_key, force=force)
                    job = res.get("job") or {}
                    kit_thread_id = await self._ensure_kit_thread(
                        context.bot, chat_id, job_key, job
                    )
                    target_thread = kit_thread_id if kit_thread_id is not None else thread_id
                    await self._send_job_kit(context.bot, chat_id, job, thread_id=target_thread)
                    try:
                        await wait_msg.delete()
                    except Exception:
                        pass
                except Exception as exc:
                    _kind, err_msg = _format_error_mediation_text(str(exc))
                    kit_err_kb = InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("🔄 Retry Kit", callback_data=f"{action}:{job_key}"),
                                InlineKeyboardButton("🗑 Scrap", callback_data=f"ddismiss:{job_key}"),
                            ],
                            [
                                InlineKeyboardButton(
                                    "✅ Mark Applied", callback_data=f"dmark:{job_key}:applied"
                                )
                            ],
                        ]
                    )
                    try:
                        await wait_msg.edit_text(
                            err_msg,
                            reply_markup=kit_err_kb,
                            parse_mode="Markdown",
                        )
                    except Exception:
                        await self._send_markdown_safe(
                            context.bot,
                            text=err_msg,
                            reply_markup=kit_err_kb,
                            **send_kw,
                        )

            task = asyncio.create_task(_deliver_kit())
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return

        if action == "dapply" and len(parts) == 3:
            job_key, track = parts[1], parts[2]
            await query.answer(f"Starting ({track})...")
            chat_id = query.message.chat_id if query.message else self._cfg.telegram.owner_user_id
            msg_id = query.message.message_id if query.message else 0
            try:
                res = await self._client.apply_discovered_job(job_key, track, chat_id, msg_id)
            except Exception as exc:
                _kind, err_msg = _format_error_mediation_text(str(exc))
                dapply_err_kb = InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton(
                                f"🔄 Retry ({track})", callback_data=f"dapply:{job_key}:{track}"
                            ),
                            InlineKeyboardButton("📦 Prepare Kit", callback_data=f"dkit:{job_key}"),
                        ],
                        [InlineKeyboardButton("🗑 Scrap", callback_data=f"ddismiss:{job_key}")],
                    ]
                )
                await self._send_markdown_safe(
                    context.bot,
                    chat_id=self._cfg.telegram.owner_user_id,
                    text=err_msg,
                    reply_markup=dapply_err_kb,
                )
                return
            if query.message:
                await query.edit_message_reply_markup(reply_markup=None)
            status_msg = await context.bot.send_message(
                chat_id=self._cfg.telegram.owner_user_id,
                text=f"⏳ Applying ({track})...",
            )
            task = asyncio.create_task(
                self._poll_run_until_done(
                    context.bot, res["run_id"], res["prospect_id"], track, status_msg
                )
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return

        if action in {"confirm", "cancel"} and len(parts) == 2:
            self._confirm_msgs.pop(parts[1], None)
            await self._client.send_confirm(parts[1], action == "confirm")
            await query.answer("Confirmed" if action == "confirm" else "Cancelled")
            await query.edit_message_reply_markup(reply_markup=None)
            return

        if action == "qans" and len(parts) == 3:
            run_id = parts[1]
            answer = parts[2]
            if answer not in {"Yes", "No"}:
                await query.answer("Unknown answer", show_alert=True)
                return
            try:
                await self._client.send_answer(run_id, answer)
            except Exception as exc:
                await query.answer(f"Failed to send answer: {exc}", show_alert=True)
                return
            if self._active_question_run_id == run_id:
                self._active_question_run_id = None
            await query.answer(f"Answered: {answer}")
            if query.message:
                try:
                    await query.edit_message_reply_markup(reply_markup=None)
                except Exception:
                    pass
            return

        if action == "applied" and len(parts) == 2:
            run_id = parts[1]
            try:
                await self._client.mark_applied(run_id)
            except Exception as exc:
                await query.answer(f"Failed to update tracker: {exc}", show_alert=True)
                return
            await query.answer("Marked Submitted & tracker updated!")
            if query.message:
                await query.edit_message_reply_markup(reply_markup=None)
            await self._send_in_thread(
                context.bot,
                self._cfg.telegram.owner_user_id,
                run_id,
                "send_message",
                text="✅ Marked as **Submitted** and updated `applications_tracker.md`.",
                parse_mode="Markdown",
            )
            return

        if action == "rscrap" and len(parts) == 2:
            run_id = parts[1]
            try:
                res = await self._client.scrap_run(run_id)
            except Exception as exc:
                await query.answer(f"Scrap failed: {exc}", show_alert=True)
                return
            await query.answer("Entry scrapped")
            if query.message:
                tid = getattr(query.message, "message_thread_id", None) or self._run_to_thread.get(run_id)
                deleted = await self._cleanup_job_topic(context.bot, query.message.chat_id, tid)
                if not deleted:
                    try:
                        await query.edit_message_reply_markup(reply_markup=None)
                    except Exception:
                        pass
                    note = (
                        "🗑 Scrapped entry (removed from active runs & bank)."
                        if res.get("discovered_job_key")
                        else "🗑 Scrapped entry (removed from active runs)."
                    )
                    await query.message.reply_text(note)
            return

        if action == "rkeep" and len(parts) == 2:
            run_id = parts[1]
            try:
                res = await self._client.keep_run_in_bank(run_id)
            except Exception as exc:
                await query.answer(f"Could not restore: {exc}", show_alert=True)
                return
            await query.answer("Restored to Bank")
            if query.message:
                tid = getattr(query.message, "message_thread_id", None) or self._run_to_thread.get(run_id)
                deleted = await self._cleanup_job_topic(context.bot, query.message.chat_id, tid)
                if not deleted:
                    try:
                        await query.edit_message_reply_markup(reply_markup=None)
                    except Exception:
                        pass
                    msg = (
                        "📥 Kept in job bank (`alerted`)."
                        if res.get("restored")
                        else "🗑 Removed from active runs."
                    )
                    await query.message.reply_text(msg, parse_mode="Markdown")
            return

        if action == "rkit" and len(parts) == 2:
            old_run_id = parts[1]
            try:
                res = await self._client.prepare_run_kit(old_run_id)
            except Exception as exc:
                await query.answer(f"Could not start kit prep: {exc}", show_alert=True)
                return
            new_run_id = res["run_id"]
            track = res["track"]
            pid = res["prospect_id"]
            await query.answer("Preparing kit...")
            tid = getattr(query.message, "message_thread_id", None) or self._run_to_thread.get(old_run_id)
            if tid is not None:
                self._run_to_thread[new_run_id] = tid
                self._thread_to_run[tid] = new_run_id
            elif query.message:
                self._run_root_msg[new_run_id] = query.message.message_id
                self._register_run_message(new_run_id, query.message.message_id)
            if query.message:
                try:
                    await query.edit_message_reply_markup(reply_markup=None)
                except Exception:
                    pass
            status_msg = await self._send_in_thread(
                context.bot,
                self._cfg.telegram.owner_user_id,
                new_run_id,
                "send_message",
                text=f"📦 Preparing kit only (`{old_run_id}` → `{new_run_id}`)...",
                parse_mode="Markdown",
            )
            task = asyncio.create_task(
                self._poll_run_until_done(context.bot, new_run_id, pid, track, status_msg)
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return

        if action == "swemail_menu" and len(parts) == 2:
            run_id = parts[1]
            current_email = ""
            try:
                state = await self._client.get_run(run_id, since=0)
                current_email = str(state.get("target_email") or "")
            except Exception:
                pass
            rows: list[list[InlineKeyboardButton]] = []
            for idx, opt in enumerate(self._email_options()):
                if not opt:
                    label = "🔀 New Auto (+slug)"
                else:
                    prefix = "✅ " if opt == current_email else "📧 "
                    label = f"{prefix}{opt}"
                rows.append([InlineKeyboardButton(label, callback_data=f"swemail:{run_id}:{idx}")])
            rows.append(
                [InlineKeyboardButton("❌ Dismiss", callback_data=f"swemail_dismiss:{run_id}")]
            )
            await query.answer("Pick new email")
            cur_note = f"\nCurrent: `{current_email}`" if current_email else ""
            await self._send_in_thread(
                context.bot,
                self._cfg.telegram.owner_user_id,
                run_id,
                "send_message",
                text=f"📧 **Switch Email**{cur_note}\nPick an email to repeat the flow:",
                reply_markup=InlineKeyboardMarkup(rows),
                parse_mode="Markdown",
            )
            return

        if action == "swemail_dismiss" and len(parts) == 2:
            await query.answer()
            if query.message:
                try:
                    await query.message.delete()
                except Exception:
                    try:
                        await query.edit_message_reply_markup(reply_markup=None)
                    except Exception:
                        pass
            return

        if action == "swemail" and len(parts) == 3:
            old_run_id = parts[1]
            options = self._email_options()
            try:
                idx = int(parts[2])
                chosen = options[idx]
            except (ValueError, IndexError):
                await query.answer("Unknown email option", show_alert=True)
                return
            self._superseded_runs.add(old_run_id)
            self._confirm_msgs.pop(old_run_id, None)
            try:
                res = await self._client.switch_run_email(old_run_id, chosen)
            except Exception as exc:
                self._superseded_runs.discard(old_run_id)
                await query.answer(f"Switch email failed: {exc}", show_alert=True)
                return
            new_run_id = res["run_id"]
            track = res["track"]
            pid = res["prospect_id"]
            new_email = str(res.get("target_email") or chosen)
            resumed = bool(res.get("resumed_from_materials", False))
            await query.answer(f"Switched to {new_email}"[:60])
            tid = getattr(query.message, "message_thread_id", None) or self._run_to_thread.get(old_run_id)
            if tid is not None:
                self._run_to_thread[new_run_id] = tid
                self._thread_to_run[tid] = new_run_id
            elif query.message:
                self._run_root_msg[new_run_id] = query.message.message_id
                self._register_run_message(new_run_id, query.message.message_id)
            if query.message:
                try:
                    await query.message.delete()
                except Exception:
                    try:
                        await query.edit_message_reply_markup(reply_markup=None)
                    except Exception:
                        pass
            status_msg = await self._send_in_thread(
                context.bot,
                self._cfg.telegram.owner_user_id,
                new_run_id,
                "send_message",
                text=(
                    f"📧 Switched email to `{new_email}` (`{old_run_id}` → `{new_run_id}`).\n"
                    + (
                        "Repeating application flow with existing kit..."
                        if resumed
                        else "Restarting application flow from step 1..."
                    )
                ),
                parse_mode="Markdown",
            )
            task = asyncio.create_task(
                self._poll_run_until_done(context.bot, new_run_id, pid, track, status_msg)
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return

        if action == "resume" and len(parts) == 2:
            old_run_id = parts[1]
            try:
                res = await self._client.resume_run(old_run_id)
            except Exception as exc:
                await query.answer(f"Cannot continue: {exc}", show_alert=True)
                return
            new_run_id = res["run_id"]
            track = res["track"]
            pid = res["prospect_id"]
            resumed = res.get("resumed_from_materials", False)
            await query.answer("Continuing from last step..." if resumed else "Restarting...")
            tid = getattr(query.message, "message_thread_id", None) or self._run_to_thread.get(old_run_id)
            if tid is not None:
                self._run_to_thread[new_run_id] = tid
                self._thread_to_run[tid] = new_run_id
            elif query.message:
                self._run_root_msg[new_run_id] = query.message.message_id
                self._register_run_message(new_run_id, query.message.message_id)
            if query.message:
                await query.edit_message_reply_markup(reply_markup=None)
            status_msg = await self._send_in_thread(
                context.bot,
                self._cfg.telegram.owner_user_id,
                new_run_id,
                "send_message",
                text=(
                    f"▶️ Continuing `{old_run_id}` → `{new_run_id}` from prepared materials..."
                    if resumed
                    else f"🔄 Restarting `{old_run_id}` → `{new_run_id}` from step 1..."
                ),
                parse_mode="Markdown",
            )
            task = asyncio.create_task(
                self._poll_run_until_done(context.bot, new_run_id, pid, track, status_msg)
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)
            return

        if action == "apply" and len(parts) == 3:
            pid, track = parts[1], parts[2]
            is_dm = bool(query.message and query.message.chat.type == "private")
            await query.answer(
                "Preparing kit..." if is_dm else "Preparing kit in your private DM..."
            )
            wait_msg = None
            if query.message:
                if is_dm:
                    await query.edit_message_text(
                        f"⏳ Preparing CV, Cover Letter, and form questions ({track})...",
                    )
                    wait_msg = query.message
                else:
                    await query.edit_message_text(
                        f"⏳ **{self._cfg.candidate.name}** is preparing a kit ({track})...\n"
                        "CV, Cover Letter & question drafts sent privately in DM.",
                        parse_mode="Markdown",
                    )

            chat_id = (
                query.message.chat_id
                if (query.message and is_dm)
                else self._cfg.telegram.owner_user_id
            )
            thread_id = (
                getattr(query.message, "message_thread_id", None)
                if (query.message and is_dm)
                else None
            )
            task = asyncio.create_task(
                self._deliver_prospect_kit(
                    context.bot,
                    chat_id,
                    thread_id,
                    pid,
                    track,
                    wait_msg=wait_msg,
                )
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard)

    async def _deliver_prospect_kit(
        self,
        bot,
        chat_id: int,
        thread_id: int | None,
        prospect_id: str,
        track: str,
        *,
        wait_msg=None,
    ) -> None:
        send_kw: dict = {"chat_id": chat_id}
        if thread_id is not None:
            send_kw["message_thread_id"] = thread_id
        if wait_msg is None:
            wait_msg = await bot.send_message(
                text=f"⏳ Preparing CV, Cover Letter, and form questions ({track})...",
                **send_kw,
            )
        try:
            res = await self._client.prepare_prospect_kit(prospect_id, track)
            job = res.get("job") or {}
            job_key = str(job.get("job_key") or "")
            kit_thread_id = (
                await self._ensure_kit_thread(bot, chat_id, job_key, job)
                if job_key
                else None
            )
            target_thread = kit_thread_id if kit_thread_id is not None else thread_id
            await self._send_job_kit(bot, chat_id, job, thread_id=target_thread)
            try:
                await wait_msg.delete()
            except Exception:
                pass
        except Exception as exc:
            _kind, err_msg = _format_error_mediation_text(str(exc))
            kit_err_kb = InlineKeyboardMarkup(
                [
                    [
                        InlineKeyboardButton(
                            f"🔄 Retry Kit ({track})",
                            callback_data=f"apply:{prospect_id}:{track}",
                        )
                    ]
                ]
            )
            try:
                await wait_msg.edit_text(
                    err_msg,
                    reply_markup=kit_err_kb,
                    parse_mode="Markdown",
                )
            except Exception:
                await self._send_markdown_safe(
                    bot,
                    text=err_msg,
                    reply_markup=kit_err_kb,
                    **send_kw,
                )

    async def _watch_run(
        self,
        context: ContextTypes.DEFAULT_TYPE,
        prospect_id: str,
        track: str,
        status_msg,
    ) -> None:
        owner_id = self._cfg.telegram.owner_user_id
        bot = context.bot

        try:
            run_id = await self._client.start_run(prospect_id, track)
        except Exception as exc:
            _kind, err_msg = _format_error_mediation_text(str(exc))
            err_kb = InlineKeyboardMarkup(
                [[InlineKeyboardButton(f"🔄 Retry ({track})", callback_data=f"apply:{prospect_id}:{track}")]]
            )
            await self._send_markdown_safe(
                bot,
                chat_id=owner_id,
                text=err_msg,
                reply_markup=err_kb,
            )
            return

        await self._poll_run_until_done(bot, run_id, prospect_id, track, status_msg)

    async def _poll_run_until_done(
        self,
        bot,
        run_id: str,
        prospect_id: str,
        track: str,
        status_msg,
    ) -> None:
        owner_id = self._cfg.telegram.owner_user_id
        since = 0
        asked_question: str | None = None
        confirm_sent = False
        review_doc_msg_ids: list[int] = []
        sent_doc_paths: set[str] = set()
        await self._ensure_run_thread(bot, owner_id, run_id, track, status_msg)

        while True:
            await asyncio.sleep(1.5)
            try:
                state = await self._client.get_run(run_id, since=since)
            except Exception as exc:
                await self._send_in_thread(
                    bot, owner_id, run_id, "send_message", text=f"❌ Lost runner connection: {exc}"
                )
                return

            since = state["next_since"]
            debug_on = bool(state.get("debug_mode"))

            for ev in state["events"]:
                msg_text = str(ev.get("message") or "")
                m_tailor = re.match(r"Tailoring CV & Cover Letter for (.+?) — (.+?) \([^)]+\)\.\.\.", msg_text)
                if m_tailor:
                    await self._rename_run_thread(
                        bot, owner_id, run_id, m_tailor.group(1), m_tailor.group(2), track
                    )
                if ev.get("is_debug") and not debug_on:
                    continue
                prefix = "🛠 " if ev.get("is_debug") else ""
                text = f"{prefix}[{ev['status']}] {ev['message']}"
                shot = ev.get("screenshot_path")
                doc = ev.get("document_path")
                if doc and Path(doc).exists():
                    with Path(doc).open("rb") as f:
                        msg = await self._send_in_thread(
                            bot, owner_id, run_id, "send_document", document=f, caption=text[:1024]
                        )
                    review_doc_msg_ids.append(msg.message_id)
                    sent_doc_paths.add(str(Path(doc).resolve()))
                elif shot and Path(shot).exists():
                    try:
                        with Path(shot).open("rb") as f:
                            await self._send_in_thread(
                                bot, owner_id, run_id, "send_photo", photo=f, caption=text[:1024]
                            )
                    except Exception:
                        with Path(shot).open("rb") as f:
                            await self._send_in_thread(
                                bot, owner_id, run_id, "send_document", document=f, caption=text[:1024]
                            )
                else:
                    await self._send_in_thread(bot, owner_id, run_id, "send_message", text=text)

            pq = state.get("pending_question")
            if not pq:
                asked_question = None
            elif pq != asked_question:
                asked_question = pq
                self._active_question_run_id = run_id
                reply_markup = None
                if _is_yes_no_question(pq):
                    reply_markup = InlineKeyboardMarkup(
                        [
                            [
                                InlineKeyboardButton("✅ Yes", callback_data=f"qans:{run_id}:Yes"),
                                InlineKeyboardButton("❌ No", callback_data=f"qans:{run_id}:No"),
                            ]
                        ]
                    )
                await self._send_in_thread(
                    bot,
                    owner_id,
                    run_id,
                    "send_message",
                    text=f"❓ {pq}",
                    reply_markup=reply_markup,
                )

            if not state.get("pending_confirm"):
                confirm_sent = False
            elif not confirm_sent:
                confirm_sent = True
                kb = InlineKeyboardMarkup(
                    [
                        [
                            InlineKeyboardButton("✅ Submit Now", callback_data=f"confirm:{run_id}"),
                            InlineKeyboardButton("❌ Cancel", callback_data=f"cancel:{run_id}"),
                        ],
                        [
                            InlineKeyboardButton("📧 Switch Email", callback_data=f"swemail_menu:{run_id}"),
                        ],
                    ]
                )
                sent = await self._send_in_thread(
                    bot,
                    owner_id,
                    run_id,
                    "send_message",
                    text=(
                        "Ready to submit. Review the preview above, tap a button, "
                        "or **reply to this message** with changes:"
                    ),
                    reply_markup=kb,
                    parse_mode="Markdown",
                )
                self._confirm_msgs[run_id] = sent.message_id

            result = state.get("result")
            if result is not None or state["status"] in _TERMINAL_STATUSES:
                self._confirm_msgs.pop(run_id, None)
                if run_id in self._superseded_runs:
                    self._superseded_runs.discard(run_id)
                    return
                if state["status"] == ApplicationStatus.SUBMITTED.value:
                    for msg_id in review_doc_msg_ids:
                        try:
                            await bot.delete_message(chat_id=owner_id, message_id=msg_id)
                        except Exception:
                            pass
                await self._send_final_summary(
                    bot,
                    owner_id,
                    run_id,
                    prospect_id,
                    track,
                    state["status"],
                    result,
                    status_msg,
                    sent_doc_paths=sent_doc_paths,
                    run_url=str(state.get("url") or ""),
                    discovered_job_key=str(state.get("discovered_job_key") or ""),
                    company=str(state.get("company") or ""),
                    role=str(state.get("role") or ""),
                )
                return

    async def _send_final_summary(
        self,
        bot,
        owner_id: int,
        run_id: str,
        prospect_id: str,
        track: str,
        status: str,
        result: dict | None,
        status_msg,
        sent_doc_paths: set[str] | None = None,
        *,
        run_url: str = "",
        discovered_job_key: str = "",
        company: str = "",
        role: str = "",
    ) -> None:
        job_dict = (result.get("job") or {}) if isinstance(result, dict) else {}
        effective_url = str(job_dict.get("url") or run_url or "")
        effective_company = str(job_dict.get("company") or company or "").strip()
        effective_role = str(job_dict.get("role") or role or "").strip()
        label = (
            f"{effective_company} — {effective_role}".strip(" —")
            if (effective_company or effective_role)
            else ""
        )

        if result and "error" in result:
            kind, err_text = _format_error_mediation_text(str(result["error"]), label=label)
            mediation_kb = _build_error_mediation_keyboard(
                run_id,
                prospect_id,
                track,
                kind=kind,
                url=effective_url,
                discovered_job_key=discovered_job_key,
            )
            try:
                await self._send_in_thread(
                    bot,
                    owner_id,
                    run_id,
                    "send_message",
                    text=err_text,
                    parse_mode="Markdown",
                    reply_markup=mediation_kb,
                )
            except Exception:
                await self._send_in_thread(
                    bot,
                    owner_id,
                    run_id,
                    "send_message",
                    text=err_text.replace("*", "").replace("`", ""),
                    reply_markup=mediation_kb,
                )
            if status_msg:
                emoji = "⚠️" if kind == "job_gone" else "❌"
                short_label = f" ({label})" if label else ""
                try:
                    await status_msg.edit_text(
                        f"{emoji} **{self._cfg.candidate.name}**: `{status}`{short_label}",
                        parse_mode="Markdown",
                    )
                except Exception:
                    pass
            return

        if result:
            gif = result.get("gif_path")
            vid = result.get("video_path")
            job = result.get("job") or {}
            if job.get("company"):
                await self._rename_run_thread(
                    bot,
                    owner_id,
                    run_id,
                    str(job.get("company") or ""),
                    str(job.get("role") or ""),
                    track,
                )
            if gif and Path(gif).exists():
                with Path(gif).open("rb") as f:
                    await self._send_in_thread(
                        bot,
                        owner_id,
                        run_id,
                        "send_animation",
                        animation=f,
                        caption=f"🎬 Page replay: {job.get('company', '')} — {status}",
                    )
            elif vid and Path(vid).exists():
                with Path(vid).open("rb") as f:
                    await self._send_in_thread(
                        bot,
                        owner_id,
                        run_id,
                        "send_video",
                        video=f,
                        caption=f"🎬 Page video: {job.get('company', '')} — {status}",
                    )

            if status not in {
                ApplicationStatus.SUBMITTED.value,
                ApplicationStatus.KIT_READY.value,
            }:
                already_sent = sent_doc_paths or set()
                for key in ("cv_pdf_path", "cover_letter_pdf_path"):
                    pdf_path = self._resolve_readable_pdf(str(result.get(key) or ""))
                    if pdf_path is not None and str(pdf_path.resolve()) not in already_sent:
                        with pdf_path.open("rb") as f:
                            await self._send_in_thread(
                                bot, owner_id, run_id, "send_document", document=f
                            )

            if status == ApplicationStatus.KIT_READY.value:
                drafts = list(result.get("question_drafts") or [])
                q_text = self._format_question_drafts_text(
                    str(job.get("company") or "Job"),
                    str(job.get("role") or ""),
                    job.get("url"),
                    drafts,
                )
                await self._send_in_thread(
                    bot,
                    owner_id,
                    run_id,
                    "send_message",
                    text=q_text,
                    parse_mode="Markdown",
                    disable_web_page_preview=True,
                )

            is_ok = status in {
                ApplicationStatus.SUBMITTED.value,
                ApplicationStatus.KIT_READY.value,
            }
            summary_text = (
                f"🏁 **{job.get('company', 'Job')} — {job.get('role', '')}**\n"
                f"Status: `{status}`\n"
                f"Email used: `{result.get('target_email', '')}`\n"
                f"{result.get('message', '')}"
            )
            cleaned_topic = False
            if status == ApplicationStatus.SUBMITTED.value:
                thread_id = self._run_to_thread.get(run_id)
                cleaned_topic = await self._cleanup_job_topic(bot, owner_id, thread_id)
                if cleaned_topic and thread_id is not None:
                    self._run_to_thread.pop(run_id, None)
                    self._thread_to_run.pop(thread_id, None)
                    menu_kw = (
                        {"message_thread_id": self._menu_thread_id}
                        if self._menu_thread_id is not None
                        else {}
                    )
                    await bot.send_message(
                        chat_id=owner_id,
                        text=summary_text,
                        parse_mode="Markdown",
                        **menu_kw,
                    )
            if not cleaned_topic:
                fail_kind = "generic"
                summary_kb = None
                if not is_ok:
                    fail_kind, err_body = _format_error_mediation_text(
                        str(result.get("message") or status),
                        label=label,
                    )
                    summary_kb = _build_error_mediation_keyboard(
                        run_id,
                        prospect_id,
                        track,
                        kind=fail_kind,
                        url=effective_url,
                        discovered_job_key=discovered_job_key,
                    )
                    if status in {ApplicationStatus.FAILED.value, ApplicationStatus.BLOCKED.value}:
                        summary_text = err_body
                await self._send_in_thread(
                    bot,
                    owner_id,
                    run_id,
                    "send_message",
                    text=summary_text,
                    parse_mode="Markdown",
                    reply_markup=summary_kb,
                )

            if status_msg:
                if is_ok:
                    emoji = "✅"
                elif status in {ApplicationStatus.FAILED.value, ApplicationStatus.BLOCKED.value}:
                    emoji = "⚠️" if _classify_apply_error(str(result.get("message") or ""))[0] == "job_gone" else "❌"
                else:
                    emoji = "ℹ️"
                await status_msg.edit_text(
                    f"{emoji} **{self._cfg.candidate.name}**: `{status}` "
                    f"({job.get('company', '')} — {job.get('role', '')})",
                    parse_mode="Markdown",
                )

    async def _poll_discovery_alerts(self, app: Application) -> None:
        """Periodically poll RunnerService for newly matched jobs and DM them to owner."""
        owner_id = self._cfg.telegram.owner_user_id
        while True:
            try:
                jobs = await self._client.get_pending_alerts()
                for job in jobs:
                    text = self._format_discovered_job_text(job)
                    kb = self._discovered_job_keyboard(job)
                    await app.bot.send_message(
                        chat_id=owner_id,
                        text=text,
                        reply_markup=kb,
                        parse_mode="Markdown",
                        disable_web_page_preview=True,
                    )
                    await self._client.mark_discovered_alerted(job["job_key"])
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Discovery alert poll error: %s", exc)
            await asyncio.sleep(30.0)

    async def _poll_agy_auth(self, app: Application) -> None:
        """Forward pending `agy` OAuth login links to Telegram so the owner can paste the code."""
        owner_id = self._cfg.telegram.owner_user_id
        while True:
            try:
                health = await self._client.health()
                pending = health.get("pending_auth")
                if pending and pending.get("auth_id"):
                    auth_id = str(pending["auth_id"])
                    if auth_id != self._seen_auth_id:
                        self._seen_auth_id = auth_id
                        self._pending_auth_id = auth_id
                        kwargs: dict = {"disable_web_page_preview": True}
                        menu_tid = await self._ensure_menu_topic(app.bot, owner_id)
                        if menu_tid is not None:
                            kwargs["message_thread_id"] = menu_tid
                        await app.bot.send_message(
                            chat_id=owner_id,
                            text=(
                                "🔐 Antigravity (agy) needs sign-in.\n\n"
                                "1. Tap this link and sign in with your Google account:\n"
                                f"{pending['auth_url']}\n\n"
                                "2. Copy the code and reply here within ~55s."
                            ),
                            **kwargs,
                        )
                else:
                    self._pending_auth_id = ""
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("agy auth poll error: %s", exc)
            await asyncio.sleep(2.0)

    def build_application(self) -> Application:
        if not self._cfg.telegram.bot_token:
            raise ValueError("TG_BOT_TOKEN is required to run the Telegram bot.")
        if not self._cfg.telegram.owner_user_id:
            raise ValueError("TG_OWNER_USER_ID is required so only the owner can trigger runs.")

        async def _post_init(app: Application) -> None:
            try:
                await app.bot.set_my_commands(
                    [
                        BotCommand("start", "Open main menu"),
                        BotCommand("menu", "Open inline main menu"),
                        BotCommand("cv", "Fuzzy-search saved CV & email used"),
                        BotCommand("bank", "Browse discovered jobs"),
                        BotCommand("scan", "Scan job boards now"),
                        BotCommand("provider", "Switch LLM provider & view quotas"),
                        BotCommand("browser", "Switch browser driver"),
                        BotCommand("model", "Select model for agy or hermes"),
                        BotCommand("email", "Set application email"),
                        BotCommand("tokens", "View token usage"),
                        BotCommand("debug", "Toggle debug milestones"),
                    ]
                )
            except Exception as exc:
                logger.debug("set_my_commands failed: %s", exc)
            owner_id = self._cfg.telegram.owner_user_id
            if owner_id:
                try:
                    tid = await self._ensure_menu_topic(app.bot, owner_id)
                    if tid is not None:
                        sent = await app.bot.send_message(
                            chat_id=owner_id,
                            message_thread_id=tid,
                            text=f"🏠 **Main Menu**  ·  `{get_version_banner()}`",
                            reply_markup=inline_menu_keyboard(),
                            parse_mode="Markdown",
                        )
                        try:
                            await app.bot.pin_chat_message(
                                chat_id=owner_id,
                                message_id=sent.message_id,
                                disable_notification=True,
                            )
                        except Exception:
                            pass
                except Exception as exc:
                    logger.debug("startup menu init failed: %s", exc)
                try:
                    await self._post_deployment_notice(app.bot, owner_id)
                except Exception as exc:
                    logger.debug("startup deployment notice failed: %s", exc)
            if self._cfg.discovery.enabled:
                self._alert_task = asyncio.create_task(self._poll_discovery_alerts(app))
            self._auth_task = asyncio.create_task(self._poll_agy_auth(app))

        async def _post_shutdown(_app: Application) -> None:
            for task in (self._alert_task, self._auth_task):
                if task and not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

        app = (
            Application.builder()
            .token(self._cfg.telegram.bot_token)
            .post_init(_post_init)
            .post_shutdown(_post_shutdown)
            .build()
        )
        app.add_handler(CommandHandler("start", self.cmd_start))
        app.add_handler(CommandHandler("menu", self.cmd_menu))
        app.add_handler(CommandHandler("debug", self.cmd_debug))
        app.add_handler(CommandHandler("scan", self.cmd_scan))
        app.add_handler(CommandHandler("bank", self.cmd_bank))
        app.add_handler(CommandHandler("email", self.cmd_email))
        app.add_handler(CommandHandler("tokens", self.cmd_tokens))
        app.add_handler(CommandHandler("provider", self.cmd_provider))
        app.add_handler(CommandHandler("quota", self.cmd_provider))
        app.add_handler(CommandHandler("browser", self.cmd_browser))
        app.add_handler(CommandHandler("model", self.cmd_model))
        app.add_handler(CommandHandler("cv", self.cmd_cv))
        app.add_handler(CommandHandler("find", self.cmd_cv))
        app.add_handler(CallbackQueryHandler(self.on_callback))
        app.add_handler(MessageReactionHandler(self.on_message_reaction))
        app.add_handler(
            MessageHandler(
                filters.ChatType.PRIVATE & (filters.TEXT | filters.CAPTION) & ~filters.COMMAND,
                self.on_dm_message,
            )
        )
        app.add_handler(
            MessageHandler(
                filters.ChatType.GROUPS & (filters.TEXT | filters.CAPTION) & ~filters.COMMAND,
                self.on_group_message,
            )
        )
        return app
