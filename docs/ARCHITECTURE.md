# Architecture & Developer Guide

## Decoupled Runner & Controller

`tg_apply_bot` separates Telegram transport (`bot.py`) from job execution (`runner_service.py`) over a local HTTP/JSON API backed by SQLite (`store.py`).

### SQLite Schema (`jobs.db`)

- **`prospects`**: `prospect_id`, `chat_id`, `message_id`, `raw_text`, `url`, `created_at`
- **`runs`**: `run_id`, `prospect_id`, `track`, `status`, `events_json`, `pending_question`, `pending_confirm`, `result_json`, `updated_at`
- **`settings`**: `key`, `value` (stores `debug_mode`)

### Runner HTTP API (`http://127.0.0.1:8765`)

| Method & Path | Purpose | Request / Response |
| :--- | :--- | :--- |
| `GET /health` | Runner liveness & debug state | `{"ok": true, "debug_mode": bool}` |
| `POST /debug` | Toggle or set debug milestones | `{"enabled": bool}` (optional) → `{"debug_mode": bool}` |
| `POST /prospects` | Store a job prospect | `{"chat_id", "message_id", "raw_text", "url"}` → `{"prospect_id"}` |
| `POST /runs` | Start `ApplicationPipeline` in background | `{"prospect_id", "track"}` → `{"run_id"}` |
| `GET /runs?limit=10` | List recent runs joined with prospects | `{"runs": [...], "debug_mode": bool}` |
| `GET /runs/{run_id}?since=0` | Poll incremental events, prompts, result | `{"status", "events", "next_since", "pending_question", "pending_confirm", "result", "debug_mode"}` |
| `POST /runs/{run_id}/answer` | Resolve `ask_user` prompt | `{"answer": "..."}` → `{"ok": true}` |
| `POST /runs/{run_id}/confirm` | Resolve `confirm_submit` gate | `{"confirm": true\|false}` → `{"ok": true}` |

---

## Facade Interfaces (`src/tg_apply_bot/facades/base.py`)

All external integrations sit behind abstract base classes wired in `factory.py`:

1. **`TailoringProvider`** (`parse_job`, `tailor_documents`, `plan_form_actions`)
   - `AgyTailoringProvider` (`llm_agy.py`): invokes `agy --print --output-format json --disable-slash-commands`.
   - `GeminiTailoringProvider` (`llm_gemini.py`): uses `google-genai` with fast retries, 300s cooldowns on `503`/`429`, and automatic healthy-model promotion across `llm_fallback_models`.
   - `OpenAICompatibleTailoringProvider` (`llm_openai.py`): targets any `/chat/completions` endpoint.
   - `CommandTailoringProvider` (`llm_command.py`): pipes JSON prompt on stdin and reads JSON on stdout.

2. **`PdfRenderer`** (`render_pdf`)
   - `PlaywrightHtmlPdfRenderer` (`pdf_playwright.py`): renders Markdown → A4 HTML → PDF locally via Chromium (`page.set_content` + `page.pdf`), stripping `forbidden_strings` (such as phone numbers) before rendering.
   - `CommandPdfRenderer`: shells out to `{input}`, `{output}`, `{doc_type}`.

3. **`BrowserApplicant`** (`fetch_page_text`, `apply_to_job`)
   - `AgyBrowserApplicant` (`browser_agy.py`): delegates page reading and form filling to `agy --print --mode auto`, pauses at `AWAITING_SUBMIT`, resumes the same `--conversation` on confirmation, and stitches `work_dir/*.png` into `application.gif` via `ffmpeg`.
   - `PlaywrightBrowserApplicant` (`browser_playwright.py`): launches Playwright Chromium or connects via `cdp_url`, extracts DOM fields, records `.webm` video, and converts to `.gif` via `ffmpeg`.

4. **`ApplicationTracker`** (`record_application`)
   - `MarkdownTableTracker` (`tracker_markdown.py`): appends incrementing numbered rows to `applications_tracker.md`.
