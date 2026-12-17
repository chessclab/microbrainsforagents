"""Cross-run workspace aggregation index (``bb sync`` & ``bb check-fix``)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .budget import BudgetEntry, BudgetLedger
from .failuredb import FailureDB, FailureRecord, FixAttempt
from .serve import Registry
from .store import Index

__all__ = [
    "FixCheckResult",
    "WorkspaceSyncReport",
    "check_fix",
    "sync_workspace",
]


class WorkspaceSyncReport(BaseModel):
    """Summary of syncing all runs under a root into one workspace index."""

    root: str
    db: str
    runs_synced: int
    failures_merged: int
    budget_entries_imported: int


class FixCheckResult(BaseModel):
    """Result of querying whether a proposed fix already failed."""

    already_failed: bool
    matches: list[dict[str, Any]] = Field(default_factory=list)


def _read_manifest(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "manifest.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _sync_run_metadata(
    workspace_index: Index,
    run_dir: Path,
    run_id: str,
    agent: str,
    created_at: float | None,
) -> None:
    manifest = _read_manifest(run_dir)
    parent_run_id = manifest.get("parent_run_id")
    if not isinstance(parent_run_id, str) or not parent_run_id.strip():
        parent_run_id = None
    started_at = created_at or 0.0
    ended_at: float | None = None
    status = "unknown"

    run_db = run_dir / "index.db"
    if run_db.is_file():
        with Index(run_db) as src:
            row = src.connection.execute(
                "SELECT agent, started_at, ended_at, status, parent_run_id "
                "FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is not None:
                agent = row[0] or agent
                started_at = float(row[1]) if row[1] is not None else started_at
                ended_at = float(row[2]) if row[2] is not None else None
                status = row[3] or status
                parent_run_id = row[4] or parent_run_id

    workspace_index.add_run(
        run_id=run_id,
        agent=agent,
        started_at=started_at,
        root=str(run_dir),
        status=status,
        parent_run_id=parent_run_id,
    )
    if ended_at is not None:
        workspace_index.finish_run(run_id, ended_at, status)


def _merge_failures(
    aggregated: dict[str, FailureRecord],
    seen_attempts: dict[str, set[tuple[str, str, str | None, float]]],
    records: list[FailureRecord],
) -> None:
    for rec in records:
        existing = aggregated.get(rec.signature)
        if existing is None:
            deduped: list[FixAttempt] = []
            seen: set[tuple[str, str, str | None, float]] = set()
            for attempt in rec.fix_attempts:
                key = (attempt.fix, attempt.outcome, attempt.run_id, attempt.ts)
                if key not in seen:
                    seen.add(key)
                    deduped.append(attempt)
            seen_attempts[rec.signature] = seen
            aggregated[rec.signature] = rec.model_copy(update={"fix_attempts": deduped})
            continue

        existing.first_seen = min(existing.first_seen, rec.first_seen)
        existing.last_seen = max(existing.last_seen, rec.last_seen)
        existing.count += rec.count
        seen = seen_attempts[rec.signature]
        for attempt in rec.fix_attempts:
            key = (attempt.fix, attempt.outcome, attempt.run_id, attempt.ts)
            if key not in seen:
                seen.add(key)
                existing.fix_attempts.append(attempt)


def _import_run_budget_rows(
    workspace_ledger: BudgetLedger,
    run_dir: Path,
) -> int:
    count = len(workspace_ledger.import_events(run_dir))
    run_db = run_dir / "index.db"
    if not run_db.is_file():
        return count
    with Index(run_db) as src:
        has_table = src.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'budget_entries'"
        ).fetchone()
        if not has_table:
            return count
        rows = src.connection.execute(
            "SELECT id, run_id, kind, amount, unit, ts, source, meta FROM budget_entries"
        ).fetchall()
    workspace_ledger._ensure_schema()
    for row_id, run_id, kind, amount, unit, ts, source, meta_raw in rows:
        try:
            meta = json.loads(meta_raw) if meta_raw else {}
        except (TypeError, ValueError):
            meta = {}
        entry = BudgetEntry(
            run_id=str(run_id),
            kind=str(kind),
            amount=float(amount),
            unit=str(unit),
            ts=float(ts),
            source=str(source) if source else f"run_db:{run_id}:{row_id}",
            meta=meta if isinstance(meta, dict) else {},
        )
        if workspace_ledger._insert(entry):
            count += 1
    return count


def sync_workspace(root: Path | str, db_path: Path | str | None = None) -> WorkspaceSyncReport:
    """Aggregate runs, failures, lineage and spend under ``root`` into ``db_path``."""
    root_path = Path(root)
    target_db = Path(db_path) if db_path is not None else root_path / "workspace.db"
    runs = Registry(root_path).runs()

    aggregated_failures: dict[str, FailureRecord] = {}
    seen_attempts: dict[str, set[tuple[str, str, str | None, float]]] = {}
    budget_imported = 0

    with Index(target_db) as workspace_index:
        workspace_ledger = BudgetLedger(workspace_index)
        for info in runs:
            run_dir = Path(info.path)
            _sync_run_metadata(
                workspace_index,
                run_dir,
                info.run_id,
                info.agent,
                info.created_at,
            )
            run_db = run_dir / "index.db"
            if run_db.is_file():
                try:
                    with Index(run_db) as src:
                        records = FailureDB(src).all()
                    _merge_failures(aggregated_failures, seen_attempts, records)
                except sqlite3.Error:
                    pass
            budget_imported += _import_run_budget_rows(workspace_ledger, run_dir)

        for sig, rec in aggregated_failures.items():
            payload = {
                "summary": rec.summary,
                "detail": rec.detail,
                "fix_attempts": [a.model_dump(mode="json") for a in rec.fix_attempts],
            }
            workspace_index.connection.execute(
                """
                INSERT INTO failures(signature, taxonomy, first_seen, last_seen, count, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(signature) DO UPDATE SET
                    taxonomy = excluded.taxonomy,
                    first_seen = MIN(failures.first_seen, excluded.first_seen),
                    last_seen = MAX(failures.last_seen, excluded.last_seen),
                    count = excluded.count,
                    payload = excluded.payload
                """,
                (
                    sig,
                    rec.taxonomy,
                    rec.first_seen,
                    rec.last_seen,
                    rec.count,
                    json.dumps(payload, default=str),
                ),
            )
        workspace_index.connection.commit()

    return WorkspaceSyncReport(
        root=str(root_path),
        db=str(target_db),
        runs_synced=len(runs),
        failures_merged=len(aggregated_failures),
        budget_entries_imported=budget_imported,
    )


def check_fix(
    db_path: Path | str, signature_or_query: str, proposed_fix: str
) -> FixCheckResult:
    """Check whether ``proposed_fix`` already failed for a matching failure record."""
    path = Path(db_path)
    if not path.is_file():
        return FixCheckResult(already_failed=False, matches=[])

    with Index(path) as index:
        fdb = FailureDB(index)
        exact = fdb.lookup(signature_or_query)
        records = [exact] if exact is not None else fdb.search(signature_or_query, limit=20)
        matches: list[dict[str, Any]] = []
        already_failed = False
        for record in records:
            failed = fdb.has_fix_already_failed(record.signature, proposed_fix)
            if failed:
                already_failed = True
            matches.append(
                {
                    "signature": record.signature,
                    "taxonomy": record.taxonomy,
                    "summary": record.summary,
                    "count": record.count,
                    "fix_already_failed": failed,
                }
            )
    return FixCheckResult(already_failed=already_failed, matches=matches)
