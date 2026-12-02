"""CLI entrypoint for tg_apply_bot (runner, bot, combined, or local dry-run)."""

from __future__ import annotations

import argparse
import asyncio
import logging
from pathlib import Path

from tg_apply_bot.bot import TelegramApplyBot
from tg_apply_bot.config import load_config
from tg_apply_bot.discovery import DiscoveryService
from tg_apply_bot.factory import (
    build_browser_applicant,
    build_pdf_renderer,
    build_tailoring_provider,
    build_tracker,
)
from tg_apply_bot.pipeline import ApplicationPipeline
from tg_apply_bot.runner_service import RunnerService
from tg_apply_bot.store import JobStore


async def _run_bot_only(cfg) -> None:
    bot = TelegramApplyBot(cfg)
    while True:
        app = bot.build_application()
        try:
            async with app:
                await app.start()
                await app.updater.start_polling(
                    allowed_updates=["message", "callback_query", "message_reaction"],
                    bootstrap_retries=-1,
                )
                await asyncio.Event().wait()
        except Exception as exc:
            logging.getLogger(__name__).warning("Telegram bot error (%s); retrying in 5s...", exc)
            await asyncio.sleep(5)


async def _run_all(cfg) -> None:
    runner = RunnerService(cfg)
    await asyncio.gather(runner.serve(), _run_bot_only(cfg))


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-user Telegram job application bot")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.yaml"),
        help="Path to YAML config file (default: config.yaml)",
    )
    parser.add_argument(
        "--mode",
        choices=["all", "runner", "bot"],
        default="all",
        help="Run runner service, Telegram controller, or both (default: all)",
    )
    parser.add_argument(
        "--dry-run-url",
        type=str,
        default="",
        help="Run tailoring + PDF generation for a single URL without starting Telegram",
    )
    parser.add_argument(
        "--track",
        type=str,
        default="android",
        choices=["android", "backend", "platform"],
        help="Role track for --dry-run-url",
    )
    parser.add_argument(
        "--scan-once",
        action="store_true",
        help="Run one job discovery scan, update the job bank in jobs.db, and exit",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    cfg = load_config(args.config)

    if args.scan_once:
        store = JobStore(cfg.runner.db_path)
        svc = DiscoveryService(cfg, store, build_tailoring_provider(cfg))
        summary = asyncio.run(svc.run_once())
        print(f"Discovery summary: {summary.to_dict()}")
        return

    if args.dry_run_url:
        pipeline = ApplicationPipeline(
            cfg=cfg,
            llm=build_tailoring_provider(cfg),
            pdf=build_pdf_renderer(cfg),
            browser=build_browser_applicant(cfg),
            tracker=build_tracker(cfg),
        )
        result = asyncio.run(
            pipeline.run(
                raw_text=args.dry_run_url,
                url=args.dry_run_url,
                track=args.track,
                dry_run=True,
            )
        )
        print(f"Status: {result.status.value}")
        print(f"CV PDF: {result.cv_pdf_path}")
        print(f"CL PDF: {result.cover_letter_pdf_path}")
        return

    if args.mode == "runner":
        asyncio.run(RunnerService(cfg).serve())
    elif args.mode == "bot":
        asyncio.run(_run_bot_only(cfg))
    else:
        asyncio.run(_run_all(cfg))


if __name__ == "__main__":
    main()
