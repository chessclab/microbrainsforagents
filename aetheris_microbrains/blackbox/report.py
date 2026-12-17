"""Automated pilot KPI and audit report generator (``bb report``)."""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .budget import BudgetLedger
from .events import Event, EventKind
from .failuredb import FailureDB
from .log import ChainError, EventLog
from .serve import Registry
from .store import Index

__all__ = [
    "PilotReport",
    "generate_pilot_report",
    "render_markdown",
]


class PilotReport(BaseModel):
    """Aggregate verification, gate, failure and spend summary across runs."""

    root: str
    generated_at: float
    total_runs: int
    verified_runs: int
    tampered_runs: int
    decisions: dict[str, int] = Field(default_factory=dict)
    regressions_caught: int
    unique_failures: int
    total_failure_occurrences: int
    failed_fix_attempts_recorded: int
    spend_by_unit: dict[str, float] = Field(default_factory=dict)
    runs: list[dict[str, Any]] = Field(default_factory=list)


def _table_exists(index: Index, table: str) -> bool:
    row = index.connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table,),
    ).fetchone()
    return row is not None


def _run_spend(run_dir: Path, run_id: str, events: list[Event]) -> dict[str, float]:
    db = run_dir / "index.db"
    if db.is_file():
        try:
            with Index(db) as index:
                if _table_exists(index, "budget_entries"):
                    report = BudgetLedger(index).spend_report(run_id).get(run_id, {})
                    if report:
                        return {k: float(v) for k, v in report.items()}
        except sqlite3.Error:
            pass

    totals: dict[str, float] = {}
    seen: set[tuple[str, str, str]] = set()
    for event in events:
        source = event.hash or f"seq:{event.run_id}:{event.seq}"
        for entry in BudgetLedger._entries_from_event(event, source):
            key = (source, entry.kind, entry.unit)
            if key in seen:
                continue
            seen.add(key)
            totals[entry.unit] = totals.get(entry.unit, 0.0) + entry.amount
    return totals


def generate_pilot_report(root: Path | str) -> PilotReport:
    """Scan ``root`` for runs and aggregate pilot KPIs without mutating run dirs."""
    root_path = Path(root)
    runs_info = Registry(root_path).runs()

    verified_runs = 0
    tampered_runs = 0
    decisions: dict[str, int] = {}
    unique_sigs: set[str] = set()
    total_failure_occurrences = 0
    failed_fix_keys: set[tuple[str, str, str | None, float]] = set()
    spend_by_unit: dict[str, float] = {}
    run_rows: list[dict[str, Any]] = []

    for info in runs_info:
        run_dir = Path(info.path)
        log = EventLog(run_dir / "events.jsonl")
        verified = True
        verify_error: str | None = None
        events: list[Event] = []
        try:
            log.verify()
            events = list(log.iter_events())
            verified_runs += 1
        except ChainError as exc:
            verified = False
            verify_error = str(exc)
            tampered_runs += 1

        last_decision: str | None = None
        for event in events:
            if event.kind == EventKind.GATE_DECISION:
                dec = str(event.payload.get("decision") or "unknown").lower()
                decisions[dec] = decisions.get(dec, 0) + 1
                last_decision = dec

        run_failures = 0
        db = run_dir / "index.db"
        if db.is_file():
            try:
                with Index(db) as index:
                    if _table_exists(index, "failures"):
                        for rec in FailureDB(index).all():
                            unique_sigs.add(rec.signature)
                            total_failure_occurrences += rec.count
                            run_failures += rec.count
                            for attempt in rec.fix_attempts:
                                if attempt.outcome == "failed":
                                    failed_fix_keys.add(
                                        (rec.signature, attempt.fix, attempt.run_id, attempt.ts)
                                    )
            except sqlite3.Error:
                pass

        run_spend = _run_spend(run_dir, info.run_id, events)
        for unit, amount in run_spend.items():
            spend_by_unit[unit] = spend_by_unit.get(unit, 0.0) + amount

        run_rows.append(
            {
                "run_id": info.run_id,
                "agent": info.agent,
                "events": info.events,
                "verified": verified,
                "verify_error": verify_error,
                "decision": last_decision,
                "failures": run_failures,
                "spend": run_spend,
            }
        )

    regressions_caught = decisions.get("reject", 0) + decisions.get("rollback", 0)
    return PilotReport(
        root=str(root_path),
        generated_at=time.time(),
        total_runs=len(runs_info),
        verified_runs=verified_runs,
        tampered_runs=tampered_runs,
        decisions=dict(sorted(decisions.items())),
        regressions_caught=regressions_caught,
        unique_failures=len(unique_sigs),
        total_failure_occurrences=total_failure_occurrences,
        failed_fix_attempts_recorded=len(failed_fix_keys),
        spend_by_unit={k: round(v, 6) for k, v in sorted(spend_by_unit.items())},
        runs=run_rows,
    )


def render_markdown(report: PilotReport) -> str:
    """Render a :class:`PilotReport` as an executive-ready Markdown summary."""
    ts = datetime.fromtimestamp(report.generated_at, tz=timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S UTC"
    )
    lines = [
        "# Black Box Pilot Report",
        "",
        f"- **Workspace:** `{report.root}`",
        f"- **Generated:** {ts}",
        "",
        "## Pilot KPIs",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Total recorded runs | {report.total_runs} |",
        f"| Verified intact chains | {report.verified_runs} |",
        f"| Tampered / broken chains | {report.tampered_runs} |",
        f"| Gate decisions (total) | {sum(report.decisions.values())} |",
        f"| Regressions caught (`reject` + `rollback`) | {report.regressions_caught} |",
        f"| Unique failure signatures | {report.unique_failures} |",
        f"| Total failure occurrences | {report.total_failure_occurrences} |",
        f"| Failed fix attempts remembered | {report.failed_fix_attempts_recorded} |",
        "",
    ]

    if report.decisions:
        lines.extend(["## Gate Verdicts", "", "| Decision | Count |", "|---|---|"])
        for decision, count in report.decisions.items():
            lines.append(f"| `{decision}` | {count} |")
        lines.append("")

    if report.spend_by_unit:
        lines.extend(["## Spend Attribution", "", "| Unit | Total |", "|---|---|"])
        for unit, total in report.spend_by_unit.items():
            lines.append(f"| `{unit}` | {total:.4f} |")
        lines.append("")

    if report.runs:
        lines.extend(
            [
                "## Runs",
                "",
                "| Run ID | Agent | Events | Chain | Decision | Failures |",
                "|---|---|---|---|---|---|",
            ]
        )
        for row in report.runs:
            chain = "OK" if row["verified"] else "TAMPERED"
            dec = row["decision"] or "-"
            lines.append(
                f"| `{row['run_id']}` | {row['agent']} | {row['events']} "
                f"| {chain} | {dec} | {row['failures']} |"
            )
        lines.append("")

    return "\n".join(lines)
