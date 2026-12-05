"""SQLite-backed persistent store for prospects, job runs, and bot settings."""

from __future__ import annotations

import difflib
import json
import re
import sqlite3
import time
from datetime import datetime
from pathlib import Path

from tg_apply_bot.usage import TokenUsageEvent


class JobStore:
    """Thread-safe SQLite store shared by the runner service."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS prospects (
                    prospect_id TEXT PRIMARY KEY,
                    chat_id INTEGER NOT NULL,
                    message_id INTEGER NOT NULL,
                    raw_text TEXT NOT NULL,
                    url TEXT,
                    target_email TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    prospect_id TEXT NOT NULL,
                    track TEXT NOT NULL,
                    status TEXT NOT NULL,
                    events_json TEXT NOT NULL,
                    pending_question TEXT,
                    pending_confirm INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT,
                    company TEXT NOT NULL DEFAULT '',
                    role TEXT NOT NULL DEFAULT '',
                    url TEXT NOT NULL DEFAULT '',
                    target_email TEXT NOT NULL DEFAULT '',
                    cv_pdf_path TEXT NOT NULL DEFAULT '',
                    cover_letter_pdf_path TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS discovered_jobs (
                    job_key TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    external_id TEXT NOT NULL,
                    url TEXT NOT NULL,
                    company TEXT NOT NULL,
                    title TEXT NOT NULL,
                    location TEXT NOT NULL DEFAULT '',
                    description TEXT NOT NULL DEFAULT '',
                    track TEXT NOT NULL DEFAULT 'android',
                    match_score INTEGER NOT NULL DEFAULT 0,
                    match_reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'new',
                    prospect_id TEXT,
                    discovered_at REAL NOT NULL,
                    alerted_at REAL,
                    prep_status TEXT NOT NULL DEFAULT 'none',
                    prep_error TEXT NOT NULL DEFAULT '',
                    target_email TEXT NOT NULL DEFAULT '',
                    cv_pdf_path TEXT NOT NULL DEFAULT '',
                    cover_letter_pdf_path TEXT NOT NULL DEFAULT '',
                    question_drafts_json TEXT NOT NULL DEFAULT '[]',
                    prepared_at REAL
                );
                CREATE INDEX IF NOT EXISTS idx_discovered_status_score
                    ON discovered_jobs(status, match_score DESC, discovered_at DESC);
                CREATE TABLE IF NOT EXISTS token_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL DEFAULT '',
                    source_type TEXT NOT NULL DEFAULT '',
                    operation TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT '',
                    label TEXT NOT NULL DEFAULT '',
                    input_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0,
                    thinking_tokens INTEGER NOT NULL DEFAULT 0,
                    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    duration_seconds REAL NOT NULL DEFAULT 0.0,
                    num_turns INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_token_usage_created_at
                    ON token_usage(created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_token_usage_run_id
                    ON token_usage(run_id);
                """
            )
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(prospects)").fetchall()
            }
            if "target_email" not in cols:
                conn.execute(
                    "ALTER TABLE prospects ADD COLUMN target_email TEXT NOT NULL DEFAULT ''"
                )
            dcols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(discovered_jobs)").fetchall()
            }
            for col_name, col_def in (
                ("prep_status", "TEXT NOT NULL DEFAULT 'none'"),
                ("prep_error", "TEXT NOT NULL DEFAULT ''"),
                ("target_email", "TEXT NOT NULL DEFAULT ''"),
                ("cv_pdf_path", "TEXT NOT NULL DEFAULT ''"),
                ("cover_letter_pdf_path", "TEXT NOT NULL DEFAULT ''"),
                ("question_drafts_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("prepared_at", "REAL"),
            ):
                if col_name not in dcols:
                    conn.execute(f"ALTER TABLE discovered_jobs ADD COLUMN {col_name} {col_def}")
            rcols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(runs)").fetchall()
            }
            for col_name, col_def in (
                ("company", "TEXT NOT NULL DEFAULT ''"),
                ("role", "TEXT NOT NULL DEFAULT ''"),
                ("url", "TEXT NOT NULL DEFAULT ''"),
                ("target_email", "TEXT NOT NULL DEFAULT ''"),
                ("cv_pdf_path", "TEXT NOT NULL DEFAULT ''"),
                ("cover_letter_pdf_path", "TEXT NOT NULL DEFAULT ''"),
            ):
                if col_name not in rcols:
                    conn.execute(f"ALTER TABLE runs ADD COLUMN {col_name} {col_def}")

    def get_setting(self, key: str, default: str = "") -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            return str(row["value"]) if row else default

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO settings(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def get_debug_mode(self) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM settings WHERE key = 'debug_mode'"
            ).fetchone()
            return row is not None and row["value"] == "true"

    def set_debug_mode(self, enabled: bool) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO settings(key, value) VALUES('debug_mode', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                ("true" if enabled else "false",),
            )

    def get_target_email(self) -> str:
        return self.get_setting("target_email", "").strip()

    def set_target_email(self, email: str) -> None:
        cleaned = email.strip()
        if cleaned.lower() == "auto":
            cleaned = ""
        self.set_setting("target_email", cleaned)

    def save_prospect(
        self,
        prospect_id: str,
        chat_id: int,
        message_id: int,
        raw_text: str,
        url: str | None,
        target_email: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO prospects(prospect_id, chat_id, message_id, raw_text, url, target_email, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (prospect_id, chat_id, message_id, raw_text, url, target_email.strip(), time.time()),
            )

    def set_prospect_email(self, prospect_id: str, target_email: str) -> bool:
        cleaned = target_email.strip()
        if cleaned.lower() == "auto":
            cleaned = ""
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE prospects SET target_email = ? WHERE prospect_id = ?",
                (cleaned, prospect_id),
            )
            return cur.rowcount > 0

    def get_prospect(self, prospect_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM prospects WHERE prospect_id = ?", (prospect_id,)
            ).fetchone()
            return dict(row) if row else None

    def create_run(self, run_id: str, prospect_id: str, track: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runs(run_id, prospect_id, track, status, events_json, updated_at) "
                "VALUES (?, ?, ?, ?, '[]', ?)",
                (run_id, prospect_id, track, status, time.time()),
            )

    def append_event(self, run_id: str, status: str, event: dict) -> None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT events_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            events = json.loads(row["events_json"]) if row else []
            events.append(event)
            conn.execute(
                "UPDATE runs SET status = ?, events_json = ?, updated_at = ? WHERE run_id = ?",
                (status, json.dumps(events), time.time(), run_id),
            )

    def set_pending_question(self, run_id: str, question: str | None) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET pending_question = ?, updated_at = ? WHERE run_id = ?",
                (question, time.time(), run_id),
            )

    def set_pending_confirm(self, run_id: str, waiting: bool) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET pending_confirm = ?, updated_at = ? WHERE run_id = ?",
                (1 if waiting else 0, time.time(), run_id),
            )

    def save_run_materials(self, run_id: str, result: dict) -> None:
        """Persist prepared materials metadata on an in-progress run without finishing it."""
        job_info = result.get("job") if isinstance(result, dict) else {}
        if not isinstance(job_info, dict):
            job_info = {}
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET result_json = ?, company = ?, role = ?, url = ?, "
                "target_email = ?, cv_pdf_path = ?, cover_letter_pdf_path = ?, "
                "updated_at = ? WHERE run_id = ?",
                (
                    json.dumps(result),
                    str(job_info.get("company") or ""),
                    str(job_info.get("role") or ""),
                    str(job_info.get("url") or ""),
                    str(result.get("target_email") or ""),
                    str(result.get("cv_pdf_path") or ""),
                    str(result.get("cover_letter_pdf_path") or ""),
                    time.time(),
                    run_id,
                ),
            )

    def finish_run(self, run_id: str, status: str, result: dict | None) -> None:
        job_info = (result or {}).get("job") if isinstance(result, dict) else {}
        if not isinstance(job_info, dict):
            job_info = {}
        company = str(job_info.get("company") or "")
        role = str(job_info.get("role") or "")
        url = str(job_info.get("url") or "")
        target_email = str((result or {}).get("target_email") or "") if isinstance(result, dict) else ""
        cv_pdf_path = str((result or {}).get("cv_pdf_path") or "") if isinstance(result, dict) else ""
        cover_letter_pdf_path = (
            str((result or {}).get("cover_letter_pdf_path") or "") if isinstance(result, dict) else ""
        )
        with self._connect() as conn:
            conn.execute(
                "UPDATE runs SET status = ?, pending_question = NULL, pending_confirm = 0, "
                "result_json = ?, company = ?, role = ?, url = ?, target_email = ?, "
                "cv_pdf_path = ?, cover_letter_pdf_path = ?, updated_at = ? WHERE run_id = ?",
                (
                    status,
                    json.dumps(result) if result else None,
                    company,
                    role,
                    url,
                    target_email,
                    cv_pdf_path,
                    cover_letter_pdf_path,
                    time.time(),
                    run_id,
                ),
            )

    def get_run(self, run_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            if not row:
                return None
            data = dict(row)
            data["events"] = json.loads(data.pop("events_json"))
            raw_res = data.pop("result_json")
            data["result"] = json.loads(raw_res) if raw_res else None
            data["pending_confirm"] = bool(data["pending_confirm"])
            return data

    def cancel_run(self, run_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE runs SET status = 'Cancelled', pending_question = NULL, "
                "pending_confirm = 0, updated_at = ? WHERE run_id = ?",
                (time.time(), run_id),
            )
            return cur.rowcount > 0

    def mark_stale_runs_failed(self, terminal_statuses: tuple[str, ...]) -> int:
        placeholders = ",".join("?" for _ in terminal_statuses)
        err_json = json.dumps({"error": "Interrupted by service restart"})
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE runs SET status = 'Failed', pending_question = NULL, "
                f"pending_confirm = 0, result_json = COALESCE(result_json, ?), updated_at = ? "
                f"WHERE status NOT IN ({placeholders})",
                (err_json, time.time(), *terminal_statuses),
            )
            return cur.rowcount

    def list_runs(self, limit: int = 10) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.run_id, r.prospect_id, r.track, r.status, r.events_json, r.result_json, r.updated_at,
                       p.url, p.raw_text
                FROM runs r
                LEFT JOIN prospects p ON r.prospect_id = p.prospect_id
                ORDER BY r.updated_at DESC
                LIMIT ?
                """,
                (max(limit * 8, 50),),
            ).fetchall()
        submitted_keys: set[str] = set()
        for row in rows:
            if row["status"] == "Submitted":
                submitted_keys.add(row["url"] or row["prospect_id"])

        seen_keys: set[str] = set()
        out: list[dict] = []
        for row in rows:
            job_key = row["url"] or row["prospect_id"]
            if job_key in seen_keys or job_key in submitted_keys:
                continue
            seen_keys.add(job_key)
            if row["status"] == "Cancelled":
                continue
            res = json.loads(row["result_json"]) if row["result_json"] else {}
            job = res.get("job") if isinstance(res, dict) else {}
            company = (job or {}).get("company") or ""
            role = (job or {}).get("role") or ""
            if not company and row["events_json"]:
                m_ev = re.search(
                    r"Tailoring CV & Cover Letter for (.+?) — (.+?) \([^)]+\)\.\.\.",
                    row["events_json"],
                )
                if m_ev:
                    company, role = m_ev.group(1), m_ev.group(2)
            if not company and row["raw_text"]:
                first_line = row["raw_text"].strip().splitlines()[0].strip()
                if first_line and not first_line.startswith(("http://", "https://")):
                    company = first_line.split("—", 1)[0].strip()[:40]
            out.append(
                {
                    "run_id": row["run_id"],
                    "prospect_id": row["prospect_id"],
                    "track": row["track"],
                    "status": row["status"],
                    "url": row["url"] or "",
                    "company": company,
                    "role": role,
                    "updated_at": row["updated_at"],
                }
            )
            if len(out) >= limit:
                break
        return out

    def has_discovered_job(self, job_key: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM discovered_jobs WHERE job_key = ?", (job_key,)
            ).fetchone()
            return row is not None

    def upsert_discovered_job(
        self,
        *,
        job_key: str,
        source: str,
        external_id: str,
        url: str,
        company: str,
        title: str,
        location: str,
        description: str,
        track: str,
        match_score: int,
        match_reason: str,
    ) -> bool:
        """Insert a discovered job if not already seen. Returns True when newly inserted."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO discovered_jobs(
                    job_key, source, external_id, url, company, title, location,
                    description, track, match_score, match_reason, status, discovered_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new', ?)
                """,
                (
                    job_key,
                    source,
                    external_id,
                    url,
                    company,
                    title,
                    location,
                    description,
                    track,
                    match_score,
                    match_reason,
                    time.time(),
                ),
            )
            return cur.rowcount > 0

    @staticmethod
    def _hydrate_discovered_row(row: sqlite3.Row) -> dict:
        data = dict(row)
        raw_drafts = data.get("question_drafts_json") or "[]"
        try:
            data["question_drafts"] = json.loads(raw_drafts)
        except Exception:
            data["question_drafts"] = []
        return data

    @staticmethod
    def _discovered_where(status: str | None, min_score: int) -> tuple[str, list]:
        clauses = ["match_score >= ?"]
        params: list = [min_score]
        if status == "unreviewed":
            clauses.append("status IN ('new', 'alerted')")
        elif status == "ready":
            clauses.append("status IN ('new', 'alerted') AND prep_status = 'ready'")
        elif status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        return " AND ".join(clauses), params

    def get_discovered_job(self, job_key: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM discovered_jobs WHERE job_key = ?", (job_key,)
            ).fetchone()
            return self._hydrate_discovered_row(row) if row else None

    def get_discovered_job_by_prospect(self, prospect_id: str) -> dict | None:
        if not prospect_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM discovered_jobs WHERE prospect_id = ? LIMIT 1",
                (prospect_id,),
            ).fetchone()
            return self._hydrate_discovered_row(row) if row else None

    def count_discovered_jobs(self, status: str | None = None, min_score: int = 0) -> int:
        where, params = self._discovered_where(status, min_score)
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM discovered_jobs WHERE {where}",
                tuple(params),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def list_discovered_jobs(
        self,
        status: str | None = None,
        limit: int = 20,
        offset: int = 0,
        min_score: int = 0,
    ) -> list[dict]:
        where, params = self._discovered_where(status, min_score)
        params.extend([limit, offset])
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT job_key, source, external_id, url, company, title, location,
                       track, match_score, match_reason, status, prospect_id,
                       discovered_at, alerted_at, prep_status, prep_error, target_email,
                       cv_pdf_path, cover_letter_pdf_path, question_drafts_json, prepared_at
                FROM discovered_jobs
                WHERE {where}
                ORDER BY match_score DESC, discovered_at DESC
                LIMIT ? OFFSET ?
                """,
                tuple(params),
            ).fetchall()
            return [self._hydrate_discovered_row(r) for r in rows]

    def set_discovered_prep_status(
        self,
        job_key: str,
        prep_status: str,
        *,
        target_email: str | None = None,
        cv_pdf_path: str | None = None,
        cover_letter_pdf_path: str | None = None,
        question_drafts: list[dict] | None = None,
        prep_error: str | None = None,
        company: str | None = None,
        title: str | None = None,
        location: str | None = None,
        track: str | None = None,
    ) -> bool:
        sets = ["prep_status = ?"]
        params: list = [prep_status]
        if target_email is not None:
            sets.append("target_email = ?")
            params.append(target_email)
        if cv_pdf_path is not None:
            sets.append("cv_pdf_path = ?")
            params.append(cv_pdf_path)
        if cover_letter_pdf_path is not None:
            sets.append("cover_letter_pdf_path = ?")
            params.append(cover_letter_pdf_path)
        if question_drafts is not None:
            sets.append("question_drafts_json = ?")
            params.append(json.dumps(question_drafts))
        if prep_error is not None:
            sets.append("prep_error = ?")
            params.append(prep_error[:500])
        if company is not None:
            sets.append("company = ?")
            params.append(company)
        if title is not None:
            sets.append("title = ?")
            params.append(title)
        if location is not None:
            sets.append("location = ?")
            params.append(location)
        if track is not None:
            sets.append("track = ?")
            params.append(track)
        if prep_status == "ready":
            sets.append("prepared_at = ?")
            params.append(time.time())
        params.append(job_key)
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE discovered_jobs SET {', '.join(sets)} WHERE job_key = ?",
                tuple(params),
            )
            return cur.rowcount > 0

    def update_discovered_track(self, job_key: str, track: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE discovered_jobs SET track = ? WHERE job_key = ?",
                (track, job_key),
            )
            return cur.rowcount > 0

    def list_unprepared_matched_jobs(self, min_score: int, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM discovered_jobs
                WHERE status IN ('new', 'alerted')
                  AND match_score >= ?
                  AND prep_status IN ('none', 'failed')
                ORDER BY match_score DESC, discovered_at DESC
                LIMIT ?
                """,
                (min_score, limit),
            ).fetchall()
            return [self._hydrate_discovered_row(r) for r in rows]

    def list_pending_alerts(self, min_score: int, limit: int = 10) -> list[dict]:
        return self.list_discovered_jobs(status="new", limit=limit, min_score=min_score)

    def list_active_discovered_jobs(self, limit: int = 500) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT job_key, source, external_id, url, company, title, location,
                       description, track, match_score, match_reason, status, prospect_id,
                       discovered_at, alerted_at, prep_status, prep_error, target_email,
                       cv_pdf_path, cover_letter_pdf_path, question_drafts_json, prepared_at
                FROM discovered_jobs
                WHERE status IN ('new', 'alerted')
                ORDER BY discovered_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [self._hydrate_discovered_row(r) for r in rows]

    def update_discovered_url(self, old_job_key: str, new_url: str, new_job_key: str) -> bool:
        with self._connect() as conn:
            if new_job_key != old_job_key:
                dup = conn.execute(
                    "SELECT 1 FROM discovered_jobs WHERE job_key = ?", (new_job_key,)
                ).fetchone()
                if dup is not None:
                    cur = conn.execute(
                        "UPDATE discovered_jobs SET status = 'dismissed' WHERE job_key = ?",
                        (old_job_key,),
                    )
                    return cur.rowcount > 0
            cur = conn.execute(
                "UPDATE discovered_jobs SET url = ?, job_key = ? WHERE job_key = ?",
                (new_url, new_job_key, old_job_key),
            )
            return cur.rowcount > 0

    def mark_discovered_status(
        self, job_key: str, status: str, prospect_id: str | None = None
    ) -> bool:
        alerted_at = time.time() if status == "alerted" else None
        with self._connect() as conn:
            if alerted_at is not None:
                cur = conn.execute(
                    "UPDATE discovered_jobs SET status = ?, alerted_at = ? WHERE job_key = ?",
                    (status, alerted_at, job_key),
                )
            elif prospect_id is not None:
                cur = conn.execute(
                    "UPDATE discovered_jobs SET status = ?, prospect_id = ? WHERE job_key = ?",
                    (status, prospect_id, job_key),
                )
            else:
                cur = conn.execute(
                    "UPDATE discovered_jobs SET status = ? WHERE job_key = ?",
                    (status, job_key),
                )
            return cur.rowcount > 0

    def get_discovery_stats(self) -> dict:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM discovered_jobs GROUP BY status"
            ).fetchall()
            ready_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM discovered_jobs "
                "WHERE status IN ('new', 'alerted') AND prep_status = 'ready'"
            ).fetchone()
        counts = {row["status"]: int(row["cnt"]) for row in rows}
        total = sum(counts.values())
        last_scan_raw = self.get_setting("last_discovery_at", "0")
        return {
            "total": total,
            "new": counts.get("new", 0),
            "alerted": counts.get("alerted", 0),
            "ready": int(ready_row["cnt"]) if ready_row else 0,
            "applied": counts.get("applied", 0),
            "dismissed": counts.get("dismissed", 0),
            "last_scan_at": float(last_scan_raw or 0),
            "last_summary": self.get_setting("last_discovery_summary", ""),
        }

    def record_token_usage(
        self, event: TokenUsageEvent, *, created_at: float | None = None
    ) -> None:
        """Persist a single LLM or agent token usage event."""
        ts = time.time() if created_at is None else created_at
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO token_usage(
                    run_id, source_type, operation, provider, model, label,
                    input_tokens, output_tokens, thinking_tokens, cache_read_tokens,
                    total_tokens, duration_seconds, num_turns, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.run_id,
                    event.source_type,
                    event.operation,
                    event.provider,
                    event.model,
                    event.label,
                    event.input_tokens,
                    event.output_tokens,
                    event.thinking_tokens,
                    event.cache_read_tokens,
                    event.total_tokens,
                    event.duration_seconds,
                    event.num_turns,
                    ts,
                ),
            )

    @staticmethod
    def _empty_bucket() -> dict:
        return {
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "cache_read_tokens": 0,
            "total_tokens": 0,
            "duration_seconds": 0.0,
        }

    def _query_token_bucket(
        self, conn: sqlite3.Connection, since: float = 0.0
    ) -> dict:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS calls,
                COALESCE(SUM(input_tokens), 0) AS input_tokens,
                COALESCE(SUM(output_tokens), 0) AS output_tokens,
                COALESCE(SUM(thinking_tokens), 0) AS thinking_tokens,
                COALESCE(SUM(cache_read_tokens), 0) AS cache_read_tokens,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(duration_seconds), 0.0) AS duration_seconds
            FROM token_usage
            WHERE created_at >= ?
            """,
            (since,),
        ).fetchone()
        if not row:
            return self._empty_bucket()
        return {
            "calls": int(row["calls"]),
            "input_tokens": int(row["input_tokens"]),
            "output_tokens": int(row["output_tokens"]),
            "thinking_tokens": int(row["thinking_tokens"]),
            "cache_read_tokens": int(row["cache_read_tokens"]),
            "total_tokens": int(row["total_tokens"]),
            "duration_seconds": round(float(row["duration_seconds"]), 2),
        }

    def get_token_usage_summary(self) -> dict:
        """Return all-time, 7-day, and today totals plus breakdowns by operation, model, and source."""
        now_dt = datetime.now()
        today_start = now_dt.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        seven_days_ago = time.time() - 7 * 86400

        with self._connect() as conn:
            all_time = self._query_token_bucket(conn, 0.0)
            last_7d = self._query_token_bucket(conn, seven_days_ago)
            today = self._query_token_bucket(conn, today_start)

            op_rows = conn.execute(
                """
                SELECT
                    operation,
                    COUNT(*) AS calls,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM token_usage
                GROUP BY operation
                ORDER BY total_tokens DESC, calls DESC
                """
            ).fetchall()

            model_rows = conn.execute(
                """
                SELECT
                    provider,
                    model,
                    COUNT(*) AS calls,
                    COALESCE(SUM(input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM token_usage
                GROUP BY provider, model
                ORDER BY total_tokens DESC, calls DESC
                """
            ).fetchall()

            src_rows = conn.execute(
                """
                SELECT
                    source_type,
                    COUNT(*) AS calls,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens
                FROM token_usage
                GROUP BY source_type
                ORDER BY total_tokens DESC
                """
            ).fetchall()

        return {
            "all_time": all_time,
            "last_7d": last_7d,
            "today": today,
            "by_operation": [dict(r) for r in op_rows],
            "by_provider_model": [dict(r) for r in model_rows],
            "by_source_type": [dict(r) for r in src_rows],
        }

    def list_token_usage_history(self, limit: int = 10, offset: int = 0) -> dict:
        """Return paginated chronological token usage events."""
        with self._connect() as conn:
            total_row = conn.execute("SELECT COUNT(*) AS cnt FROM token_usage").fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                """
                SELECT
                    t.id, t.run_id, t.source_type, t.operation, t.provider, t.model,
                    t.label, t.input_tokens, t.output_tokens, t.thinking_tokens,
                    t.cache_read_tokens, t.total_tokens, t.duration_seconds,
                    t.num_turns, t.created_at
                FROM token_usage t
                ORDER BY t.created_at DESC, t.id DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return {
            "items": [dict(r) for r in rows],
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    def list_token_usage_by_run(self, limit: int = 8, offset: int = 0) -> dict:
        """Return paginated per-run token usage rollups."""
        with self._connect() as conn:
            total_row = conn.execute(
                "SELECT COUNT(DISTINCT run_id) AS cnt FROM token_usage WHERE run_id != ''"
            ).fetchone()
            total = int(total_row["cnt"]) if total_row else 0
            rows = conn.execute(
                """
                SELECT
                    t.run_id,
                    MAX(t.label) AS label,
                    COALESCE(r.track, '') AS track,
                    COALESCE(r.status, '') AS status,
                    COUNT(*) AS calls,
                    COALESCE(SUM(t.input_tokens), 0) AS input_tokens,
                    COALESCE(SUM(t.output_tokens), 0) AS output_tokens,
                    COALESCE(SUM(t.thinking_tokens), 0) AS thinking_tokens,
                    COALESCE(SUM(t.cache_read_tokens), 0) AS cache_read_tokens,
                    COALESCE(SUM(t.total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(t.duration_seconds), 0.0) AS duration_seconds,
                    MAX(t.created_at) AS last_at
                FROM token_usage t
                LEFT JOIN runs r ON t.run_id = r.run_id
                WHERE t.run_id != ''
                GROUP BY t.run_id
                ORDER BY last_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return {
            "items": [dict(r) for r in rows],
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    @staticmethod
    def _fuzzy_token_score(q_tok: str, field_text: str, weight: float) -> float:
        if not q_tok or not field_text:
            return 0.0
        lowered = field_text.lower()
        if q_tok in lowered:
            return weight
        best_ratio = 0.0
        for f_tok in re.findall(r"[a-z0-9@._+-]{2,}", lowered):
            ratio = difflib.SequenceMatcher(None, q_tok, f_tok).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
        if best_ratio >= 0.72:
            return weight * best_ratio
        return 0.0

    def search_applications(self, query: str, limit: int = 5) -> list[dict]:
        """Fuzzy-search saved CVs/applications by email/slug, company, role, or description."""
        q_raw = query.strip().lower()
        if not q_raw:
            return []
        q_tokens = [t for t in re.split(r"[\s,;|/]+", q_raw) if len(t) >= 2]
        if not q_tokens:
            q_tokens = [q_raw]

        records: list[dict] = []
        with self._connect() as conn:
            d_rows = conn.execute(
                """
                SELECT job_key AS id, 'discovered' AS origin, company, title AS role, url,
                       target_email, cv_pdf_path, cover_letter_pdf_path, status,
                       description AS body_text, COALESCE(prepared_at, discovered_at) AS ts
                FROM discovered_jobs
                WHERE (cv_pdf_path != '' AND status != 'dismissed') OR status = 'applied'
                """
            ).fetchall()
            for row in d_rows:
                records.append(dict(row))

            r_rows = conn.execute(
                """
                SELECT r.run_id AS id, 'run' AS origin, r.company, r.role, r.url,
                       COALESCE(NULLIF(r.target_email, ''), p.target_email, '') AS target_email,
                       r.cv_pdf_path, r.cover_letter_pdf_path, r.status,
                       r.result_json, COALESCE(p.raw_text, '') AS body_text,
                       COALESCE(p.url, '') AS p_url, r.updated_at AS ts
                FROM runs r
                LEFT JOIN prospects p ON r.prospect_id = p.prospect_id
                """
            ).fetchall()
            for row in r_rows:
                item = dict(row)
                raw_res = item.pop("result_json", None)
                if raw_res and (not item["cv_pdf_path"] or not item["company"]):
                    try:
                        parsed = json.loads(raw_res)
                    except Exception:
                        parsed = {}
                    job_info = parsed.get("job") if isinstance(parsed, dict) else {}
                    if isinstance(job_info, dict):
                        item["company"] = item["company"] or str(job_info.get("company") or "")
                        item["role"] = item["role"] or str(job_info.get("role") or "")
                        item["url"] = item["url"] or str(job_info.get("url") or "")
                    if isinstance(parsed, dict):
                        item["target_email"] = item["target_email"] or str(parsed.get("target_email") or "")
                        item["cv_pdf_path"] = item["cv_pdf_path"] or str(parsed.get("cv_pdf_path") or "")
                        item["cover_letter_pdf_path"] = item["cover_letter_pdf_path"] or str(
                            parsed.get("cover_letter_pdf_path") or ""
                        )
                item["url"] = item["url"] or item.pop("p_url", "")
                if item["cv_pdf_path"] or item["status"] in {"submitted", "kit_ready", "awaiting_submit"}:
                    records.append(item)

        scored: list[tuple[float, dict]] = []
        seen_paths: set[str] = set()
        for rec in records:
            dedup_key = rec.get("cv_pdf_path") or f"{rec.get('company')}:{rec.get('role')}:{rec.get('url')}"
            if dedup_key in seen_paths:
                continue
            seen_paths.add(dedup_key)

            email_l = str(rec.get("target_email") or "").lower()
            comp_l = str(rec.get("company") or "").lower()
            role_l = str(rec.get("role") or "").lower()
            body_l = str(rec.get("body_text") or "").lower()

            score = 0.0
            if q_raw and email_l and q_raw in email_l:
                score += 120.0 if q_raw == email_l else 90.0
            if q_raw and comp_l and q_raw in comp_l:
                score += 80.0
            if q_raw and role_l and q_raw in role_l:
                score += 65.0

            for tok in q_tokens:
                score += self._fuzzy_token_score(tok, email_l, 70.0)
                score += self._fuzzy_token_score(tok, comp_l, 55.0)
                score += self._fuzzy_token_score(tok, role_l, 45.0)
                score += self._fuzzy_token_score(tok, body_l[:2000], 20.0)

            if score >= 25.0:
                rec_out = dict(rec)
                rec_out.pop("body_text", None)
                rec_out["match_score"] = round(score, 2)
                scored.append((score, rec_out))

        scored.sort(key=lambda pair: (pair[0], float(pair[1].get("ts") or 0)), reverse=True)
        return [item for _, item in scored[:limit]]

    def get_application(self, origin: str, item_id: str) -> dict | None:
        """Fetch a single saved application record from discovered_jobs or runs."""
        with self._connect() as conn:
            if origin in {"d", "discovered"}:
                row = conn.execute(
                    """
                    SELECT job_key AS id, 'discovered' AS origin, company, title AS role, url,
                           target_email, cv_pdf_path, cover_letter_pdf_path, status
                    FROM discovered_jobs
                    WHERE job_key = ?
                    """,
                    (item_id,),
                ).fetchone()
                return dict(row) if row else None
            if origin in {"r", "run"}:
                row = conn.execute(
                    """
                    SELECT r.run_id AS id, 'run' AS origin, r.company, r.role, r.url,
                           COALESCE(NULLIF(r.target_email, ''), p.target_email, '') AS target_email,
                           r.cv_pdf_path, r.cover_letter_pdf_path, r.status,
                           r.result_json, COALESCE(p.url, '') AS p_url
                    FROM runs r
                    LEFT JOIN prospects p ON r.prospect_id = p.prospect_id
                    WHERE r.run_id = ?
                    """,
                    (item_id,),
                ).fetchone()
                if not row:
                    return None
                item = dict(row)
                raw_res = item.pop("result_json", None)
                if raw_res and (not item["cv_pdf_path"] or not item["company"]):
                    try:
                        parsed = json.loads(raw_res)
                    except Exception:
                        parsed = {}
                    job_info = parsed.get("job") if isinstance(parsed, dict) else {}
                    if isinstance(job_info, dict):
                        item["company"] = item["company"] or str(job_info.get("company") or "")
                        item["role"] = item["role"] or str(job_info.get("role") or "")
                        item["url"] = item["url"] or str(job_info.get("url") or "")
                    if isinstance(parsed, dict):
                        item["target_email"] = item["target_email"] or str(parsed.get("target_email") or "")
                        item["cv_pdf_path"] = item["cv_pdf_path"] or str(parsed.get("cv_pdf_path") or "")
                        item["cover_letter_pdf_path"] = item["cover_letter_pdf_path"] or str(
                            parsed.get("cover_letter_pdf_path") or ""
                        )
                item["url"] = item["url"] or item.pop("p_url", "")
                return item
        return None
