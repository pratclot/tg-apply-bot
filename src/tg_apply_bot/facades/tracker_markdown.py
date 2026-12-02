"""Markdown table tracker matching applications_tracker.md format."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from tg_apply_bot.facades.base import ApplicationTracker
from tg_apply_bot.models import JobProspect, TailoredMaterials


class MarkdownTableTracker(ApplicationTracker):
    """Appends application records to applications_tracker.md."""

    def __init__(self, tracker_path: Path) -> None:
        self._path = tracker_path

    def record_application(
        self,
        job: JobProspect,
        materials: TailoredMaterials,
        status: str,
    ) -> None:
        if not self._path.exists():
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(
                "# Job Applications Tracker\n\n"
                "| # | Company | Role | Location | Job Link | Tailored CV | Targeted Email | Status | Date |\n"
                "|---|---------|------|----------|----------|-------------|----------------|--------|------|\n",
                encoding="utf-8",
            )

        content = self._path.read_text(encoding="utf-8")
        cv_name = materials.cv_pdf_path.name if materials.cv_pdf_path else "N/A"
        job_link = job.url or "—"
        today = date.today().isoformat()

        if status == "Submitted" and job_link != "—":
            lines = content.splitlines()
            for idx in range(len(lines) - 1, -1, -1):
                line = lines[idx]
                if f"| {job_link} |" in line and "| Submitted |" not in line:
                    m = re.match(r"^\|\s*(\d+)\s*\|", line)
                    if m:
                        lines[idx] = (
                            f"| {m.group(1)} | {job.company} | {job.role} | {job.location or '—'} | "
                            f"{job_link} | `{cv_name}` | `{materials.target_email}` | {status} | {today} |"
                        )
                        self._path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                        return

        indices = [int(m) for m in re.findall(r"^\|\s*(\d+)\s*\|", content, flags=re.MULTILINE)]
        next_idx = (max(indices) + 1) if indices else 1
        row = (
            f"| {next_idx} | {job.company} | {job.role} | {job.location or '—'} | "
            f"{job_link} | `{cv_name}` | `{materials.target_email}` | {status} | {today} |"
        )

        separator = "" if content.endswith("\n") else "\n"
        self._path.write_text(f"{content}{separator}{row}\n", encoding="utf-8")
