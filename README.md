# tg-apply-bot

A per-user Telegram job application service with a decoupled local runner, SQLite persistence, and pluggable facades for LLM tailoring, PDF rendering, browser automation, and markdown tracking.

Each candidate runs their own bot instance locally, owning their own achievements file, base CVs, credentials, and application tracker.

## Architecture

```mermaid
flowchart LR
    TG["Telegram (DM / Group)"] <-->|Polling + Inline/Menu UI| Bot["bot.py (--mode bot)"]
    Bot <-->|HTTP/JSON 127.0.0.1:8765| Runner["runner_service.py (--mode runner)"]
    Runner <--> DB[("SQLite jobs.db")]
    Runner --> Pipeline["ApplicationPipeline"]
    Pipeline --> LLM["TailoringProvider (agy | gemini | openai | command)"]
    Pipeline --> PDF["PdfRenderer (playwright | command)"]
    Pipeline --> Browser["BrowserApplicant (agy | playwright | cdp)"]
    Pipeline --> Tracker["ApplicationTracker (applications_tracker.md)"]
```

- **Decoupled Runner & Controller:** `runner_service.py` executes long-running tailoring and browser tasks and persists state in `jobs.db`. `bot.py` acts as a stateless controller, so restarting either process does not lose prospects or job history.
- **Strict Owner Guard:** Only `TG_OWNER_USER_ID` can trigger applications, view DM progress, answer custom form prompts, or confirm submission.
- **CV Privacy Invariant:** Candidate phone numbers are stripped from generated CV and Cover Letter PDFs and used only in web form fields.

---

## Quickstart

### 1. Prerequisites
- Python 3.11+
- `ffmpeg` (for stitching screenshots or `.webm` recordings into Telegram GIFs)
- `agy` CLI (default LLM + browser driver) or a Gemini / OpenAI-compatible API key

### 2. Install
```bash
cd tg_apply_bot
python3 -m venv .venv
.venv/bin/pip install -e .
.venv/bin/playwright install chromium
```

### 3. Configure
Create a companion private data repo (or local folder, e.g. `../job_search`) for your personal CVs, achievements, tracker, and `config.yaml` — keeping this code repo clean and safe to publish.

```bash
cp .env.example .env
cp config.example.yaml ../job_search/config.yaml
```
Edit `.env` (or place `.env` next to `config.yaml` in your private data repo):
```ini
TG_BOT_TOKEN=<token from @BotFather>
TG_OWNER_USER_ID=<your numeric Telegram user ID>
GEMINI_API_KEY=<optional if using llm_provider: gemini>
```
> **Tip:** Send `/start` to your bot in DM first. Telegram requires the user to initiate a DM before the bot can send private updates, and `/start` prints your numeric User ID.

#### Companion Data Repo Layout (for Users & AI Agents)
`tg-apply-bot` intentionally separates **public application code** from **private candidate data**. Keep your personal files in a separate private repository (for example `../job_search/`):

```text
../job_search/
├── config.yaml                  # Candidate profile, paths, discovery filters (gitignored if inside code repo)
├── .env                         # TG_BOT_TOKEN, TG_OWNER_USER_ID, API keys (loaded from config.yaml dir)
├── candidate_achievements.md    # Deep-dive engineering stories & metrics used for LLM tailoring
├── applications_tracker.md      # Markdown table updated automatically after each application
├── CV8_Android.md               # Base markdown CV per track (keys match candidate.base_cvs)
├── CV8_Backend.md
├── CV8_Platform.md
└── generated_applications/      # Output folder for tailored PDFs, screenshots, and replay GIFs
```

When running the bot, pass `--config ../job_search/config.yaml`. All relative paths in `config.yaml` (`achievements_path`, `tracker_path`, `output_dir`, `base_cvs`, `runner.db_path`), as well as `.env` and `config.local.yaml` (runtime provider/model overrides), are resolved relative to `config.yaml`'s directory.

### 4. Run
Run the backend runner and Telegram controller as separate processes (recommended):
```bash
# Terminal 1: Job runner service (http://127.0.0.1:8765)
.venv/bin/tg-apply-bot --config config.yaml --mode runner

# Terminal 2: Telegram bot controller
.venv/bin/tg-apply-bot --config config.yaml --mode bot
```
Or run both together in one process:
```bash
.venv/bin/tg-apply-bot --config config.yaml --mode all
```

Dry-run tailoring + PDF rendering for a single URL without Telegram:
```bash
.venv/bin/tg-apply-bot --config config.yaml --dry-run-url "https://example.com/job" --track android
```

---

## Using the Bot in Telegram

### Primary Workflow (DM)
1. Forward any job post (URL, media caption, `text_link` hyperlink, or full job description) to your bot in DM.
2. Tap `Android`, `Backend`, or `Platform`.
3. Follow live progress in DM. If `require_submit_confirmation: true`, review the filled-form screenshot and tap `✅ Submit Now` or `❌ Cancel`.
4. Receive the final `application.gif` replay, tailored CV & Cover Letter PDFs, and an updated row in `applications_tracker.md`.

### Bottom Menu Buttons (DM)
Tap `/start` once in DM to show the persistent keyboard:
- **`📋 Jobs`** — Lists recent runs from `jobs.db` with inline `🔄 Restart #N` buttons.
- **`🛠 Debug`** — Toggles milestone logs (`[LLM]` timings, model switches, step details) on or off.
- **`ℹ️ Status`** — Checks runner health, active `llm_provider`, `browser_driver`, and debug state.

### Optional Group Workflow
- **`@mention` / `#job`:** Tag `@your_bot <url>` or include `#job` in a group message to show an owner-only `Apply` button; progress is still sent privately in DM.
- **Reactions (Group Admin only):** Promote the bot to Group Admin to trigger runs by reacting to a posted link (`👍`/`🚀` → `android`, `💻`/`🐍` → `backend`, `⚙️`/`🐳` → `platform`). Non-admin bots cannot receive Telegram `message_reaction` updates.

---

## Configuration (`config.yaml`)

| Section | Key | Default | Description |
| :--- | :--- | :--- | :--- |
| `telegram` | `require_submit_confirmation` | `true` | Pause in DM with `preview.png` before clicking Submit |
| `telegram` | `allowed_group_ids` | `[]` | Restrict group listening to specific chat IDs (empty = all) |
| `candidate` | `email_template` | `jane.doe+{slug}{rand}@example.com` | Plus-addressed tracking email template |
| `candidate` | `phone` | `""` | Used only in web forms; stripped from CV PDFs |
| `candidate` | `base_cvs` | `android`, `backend`, `platform` | Base markdown CV paths per track |
| `facades` | `llm_provider` | `"agy"` | `agy` \| `gemini` \| `openai_compatible` \| `command` |
| `facades` | `browser_driver` | `"agy"` | `agy` \| `playwright` \| `cdp` |
| `facades` | `pdf_renderer` | `"playwright"` | `playwright` (local HTML→PDF) \| `command` |
| `runner` | `host` / `port` / `db_path` | `127.0.0.1` / `8765` / `jobs.db` | Local runner HTTP bind and SQLite path |

---

## Testing & Further Docs

- Run unit tests: `.venv/bin/pytest -v tests`
- See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the Runner HTTP API, SQLite schema, and Facade extension guide.
