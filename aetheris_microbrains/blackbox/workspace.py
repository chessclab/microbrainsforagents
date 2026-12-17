"""Cross-run workspace aggregation index (``bb sync`` & ``bb check-fix``)."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .budget import BudgetEntry, BudgetLedger
from .consolidate import consolidate_run
from .events import Actor, EventKind
from .failuredb import FailureDB, FailureRecord, FixAttempt
from .log import EventLog
from .recorder import Recorder
from .serve import Registry
from .signing import EpochAnchor, load_key, sign_epoch
from .store import Index

__all__ = [
    "FixCheckResult",
    "PruneReport",
    "RolloverReport",
    "WorkspaceSyncReport",
    "check_fix",
    "load_archived_anchors",
    "parse_duration_seconds",
    "prune_runs",
    "rollover_run",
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


def _save_epoch_anchors(workspace_index: Index, anchors: list[EpochAnchor]) -> None:
    for anchor in anchors:
        workspace_index.connection.execute(
            """
            INSERT OR IGNORE INTO epoch_anchors(run_id, seq, event_hash, ts, alg, key_id, signature)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                anchor.run_id,
                anchor.seq,
                anchor.event_hash,
                anchor.ts,
                anchor.alg,
                anchor.key_id,
                anchor.signature,
            ),
        )
    workspace_index.connection.commit()


def _import_run_epochs(workspace_index: Index, run_dir: Path) -> None:
    epochs_path = run_dir / "epochs.jsonl"
    if not epochs_path.is_file():
        return
    anchors: list[EpochAnchor] = []
    for line in epochs_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = line.strip()
        if not raw:
            continue
        try:
            anchors.append(EpochAnchor.model_validate_json(raw))
        except ValueError:
            continue
    if anchors:
        _save_epoch_anchors(workspace_index, anchors)


def load_archived_anchors(db_path: Path | str, run_id: str | None = None) -> list[EpochAnchor]:
    """Load persisted EpochAnchors from ``workspace.db`` (even after run archival)."""
    path = Path(db_path)
    if not path.is_file():
        return []
    with Index(path) as idx:
        if run_id is not None:
            rows = idx.connection.execute(
                "SELECT run_id, seq, event_hash, ts, alg, key_id, signature "
                "FROM epoch_anchors WHERE run_id = ? ORDER BY seq",
                (run_id,),
            ).fetchall()
        else:
            rows = idx.connection.execute(
                "SELECT run_id, seq, event_hash, ts, alg, key_id, signature "
                "FROM epoch_anchors ORDER BY run_id, seq"
            ).fetchall()
    return [
        EpochAnchor(
            run_id=row[0],
            seq=int(row[1]),
            event_hash=row[2],
            ts=float(row[3]),
            alg=row[4],
            key_id=row[5],
            signature=row[6],
        )
        for row in rows
    ]


def _import_run_occurrences(workspace_index: Index, run_dir: Path, run_id: str) -> None:
    run_db = run_dir / "index.db"
    if not run_db.is_file():
        return
    try:
        with Index(run_db) as src:
            FailureDB(src).backfill_all_legacy_occurrences(db_tag=run_id)
            rows = src.connection.execute(
                "SELECT signature, run_id, event_hash, ts FROM failure_occurrences"
            ).fetchall()
    except sqlite3.Error:
        return
    for sig, rid, ehash, ts in rows:
        workspace_index.connection.execute(
            """
            INSERT OR IGNORE INTO failure_occurrences(signature, run_id, event_hash, ts)
            VALUES (?, ?, ?, ?)
            """,
            (sig, rid, ehash, float(ts)),
        )
    workspace_index.connection.commit()


def sync_workspace(root: Path | str, db_path: Path | str | None = None) -> WorkspaceSyncReport:
    """Aggregate runs, failures, lineage, anchors and spend under ``root`` into ``db_path``."""
    root_path = Path(root)
    target_db = Path(db_path) if db_path is not None else root_path / "workspace.db"
    runs = Registry(root_path).runs()

    aggregated_failures: dict[str, FailureRecord] = {}
    seen_attempts: dict[str, set[tuple[str, str, str | None, float]]] = {}
    budget_imported = 0

    with Index(target_db) as workspace_index:
        prior_runs = {
            row[0] for row in workspace_index.connection.execute("SELECT run_id FROM runs").fetchall()
        }
        prior_records = FailureDB(workspace_index).all()
        prior_ws_occ = {
            rec.signature: int(
                workspace_index.connection.execute(
                    "SELECT COUNT(*) FROM failure_occurrences WHERE signature = ?",
                    (rec.signature,),
                ).fetchone()[0]
            )
            for rec in prior_records
        }
        _merge_failures(aggregated_failures, seen_attempts, prior_records)
        on_disk_new_sigs: set[str] = set()
        already_synced_disk_occ: dict[str, int] = {}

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
            _import_run_epochs(workspace_index, run_dir)
            _import_run_occurrences(workspace_index, run_dir, info.run_id)
            run_db = run_dir / "index.db"
            if run_db.is_file():
                try:
                    with Index(run_db) as src:
                        records = FailureDB(src).all()
                        if info.run_id in prior_runs:
                            for r in src.connection.execute(
                                "SELECT signature, COUNT(*) FROM failure_occurrences "
                                "WHERE event_hash LIKE 'legacy:%' GROUP BY signature"
                            ).fetchall():
                                already_synced_disk_occ[r[0]] = already_synced_disk_occ.get(r[0], 0) + int(r[1])
                    for rec in records:
                        if rec.signature not in aggregated_failures:
                            on_disk_new_sigs.add(rec.signature)
                    _merge_failures(aggregated_failures, seen_attempts, records)
                except sqlite3.Error as exc:
                    _ = exc
            budget_imported += _import_run_budget_rows(workspace_ledger, run_dir)

        prior_counts = {rec.signature: rec.count for rec in prior_records}
        ws_fdb = FailureDB(workspace_index)
        for sig, rec in aggregated_failures.items():
            # Preserve pre-migration workspace counts for archived runs already removed from disk.
            if prior_ws_occ.get(sig, 0) == 0 and prior_counts.get(sig, 0) > already_synced_disk_occ.get(sig, 0):
                missing_archived = prior_counts[sig] - already_synced_disk_occ.get(sig, 0)
                for idx_leg in range(missing_archived):
                    workspace_index.connection.execute(
                        """
                        INSERT OR IGNORE INTO failure_occurrences(signature, run_id, event_hash, ts)
                        VALUES (?, ?, ?, ?)
                        """,
                        (sig, "__legacy__:workspace", f"legacy:{sig}:{idx_leg}", rec.first_seen),
                    )

            occ_row = workspace_index.connection.execute(
                "SELECT COUNT(*), MIN(ts), MAX(ts) FROM failure_occurrences WHERE signature = ?",
                (sig,),
            ).fetchone()
            occ_count = int(occ_row[0]) if occ_row else 0
            if occ_count > 0:
                exact_count = occ_count
                first_seen = min(rec.first_seen, float(occ_row[1]))
                last_seen = max(rec.last_seen, float(occ_row[2]))
            elif sig in prior_counts and sig not in on_disk_new_sigs:
                exact_count = prior_counts[sig]
                first_seen = rec.first_seen
                last_seen = rec.last_seen
            else:
                exact_count = rec.count
                first_seen = rec.first_seen
                last_seen = rec.last_seen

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
                    first_seen,
                    last_seen,
                    exact_count,
                    json.dumps(payload, default=str),
                ),
            )
        _ = ws_fdb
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


_DURATION_RE = re.compile(r"^(\d+)([smhdw])$")
_DURATION_UNITS = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}


def parse_duration_seconds(spec: str) -> float:
    """Parse a positive duration such as ``30d``, ``12h``, or ``45m``."""
    match = _DURATION_RE.fullmatch(str(spec or "").strip().lower())
    if not match or int(match[1]) <= 0:
        raise ValueError(f"Expected positive duration like 30d or 12h, got {spec!r}")
    return float(int(match[1]) * _DURATION_UNITS[match[2]])


class PruneReport(BaseModel):
    """Summary of chain-safe run retention and blob garbage collection."""

    root: str
    db: str
    dry_run: bool
    blobs_only: bool
    consolidated: bool
    runs_examined: int
    runs_pruned: int
    blobs_pruned: int
    bytes_reclaimed: int
    pruned_run_ids: list[str] = Field(default_factory=list)
    kept_run_ids: list[str] = Field(default_factory=list)
    skipped_active_run_ids: list[str] = Field(default_factory=list)


class RolloverReport(BaseModel):
    """Summary of checkpointing a long run into a linked child run."""

    parent_run_id: str
    child_run_id: str
    child_run_dir: str
    parent_head_hash: str | None
    parent_events: int
    signed_epoch: str | None = None
    epoch_anchor: dict[str, Any] | None = None
    bytes_reclaimed: int = 0


def _run_lifecycle_state(run_dir: Path, run_id: str) -> str:
    """Distinguish active ``running`` runs from finished ``sealed``/``prunable`` runs."""
    run_db = run_dir / "index.db"
    db_status: str | None = None
    ended_at: float | None = None
    if run_db.is_file():
        try:
            with Index(run_db) as src:
                row = src.connection.execute(
                    "SELECT status, ended_at FROM runs WHERE run_id = ?",
                    (run_id,),
                ).fetchone()
                if row is not None:
                    db_status = row[0]
                    ended_at = row[1]
        except sqlite3.Error as exc:
            _ = exc

    events_path = run_dir / "events.jsonl"
    last_lifecycle: str | None = None
    if events_path.is_file():
        try:
            for raw_line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    kind = json.loads(line).get("kind")
                except ValueError:
                    kind = "run.start" if '"run.start"' in line else ("run.end" if '"run.end"' in line else None)
                if kind in ("run.start", "run.end"):
                    last_lifecycle = kind
        except OSError as exc:
            _ = exc

    if last_lifecycle == "run.start" or (
        last_lifecycle is None and ended_at is None and db_status == "running"
    ):
        return "running"
    if (run_dir / "epochs.jsonl").is_file():
        return "sealed"
    return "prunable"


def _dir_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                continue
    return total


def _prune_blob_dir(blob_dir: Path, *, dry_run: bool) -> tuple[int, int]:
    if not blob_dir.is_dir():
        return 0, 0
    files = 0
    reclaimed = 0
    for item in list(blob_dir.rglob("*")):
        if item.is_file():
            try:
                size = item.stat().st_size
            except OSError:
                size = 0
            files += 1
            reclaimed += size
            if not dry_run:
                item.unlink(missing_ok=True)
    if not dry_run:
        for subdir in sorted(blob_dir.rglob("*"), reverse=True):
            if subdir.is_dir():
                try:
                    subdir.rmdir()
                except OSError:
                    continue
    return files, reclaimed


def prune_runs(
    root: Path | str,
    *,
    db_path: Path | str | None = None,
    older_than: str | None = None,
    keep_last: int | None = None,
    max_mb: float | None = None,
    blobs_only: bool = False,
    consolidate_first: bool = True,
    dry_run: bool = False,
    now: float | None = None,
) -> PruneReport:
    """Prune old Black Box runs or raw blobs safely without breaking active hash chains.

    By default, consolidates and syncs runs into ``workspace.db`` before removing
    directories so deduplicated FailureDB signatures, fix history, spend totals,
    and run lineage survive disk cleanup.
    """
    root_path = Path(root).resolve()
    target_db = Path(db_path).resolve() if db_path is not None else (root_path / "workspace.db")
    if keep_last is not None and keep_last < 0:
        raise ValueError("keep_last must be non-negative")
    if max_mb is not None and max_mb < 0:
        raise ValueError("max_mb must be non-negative")

    cutoff: float | None = None
    if older_than is not None:
        ref_now = time.time() if now is None else float(now)
        cutoff = ref_now - parse_duration_seconds(older_than)

    runs = Registry(root_path).runs()

    def _sort_key(info: Any) -> tuple[float, str]:
        if info.created_at is not None:
            ts = float(info.created_at)
        else:
            try:
                ts = Path(info.path).stat().st_mtime
            except OSError:
                ts = 0.0
        return (ts, info.run_id)

    ordered = sorted(runs, key=_sort_key, reverse=True)
    protected_ids: set[str] = set()
    if keep_last is not None and keep_last > 0:
        protected_ids = {info.run_id for info in ordered[:keep_last]}

    entries: list[tuple[Any, Path, int, float]] = []
    skipped_active_ids: list[str] = []
    for info in ordered:
        rdir = Path(info.path).resolve()
        if not rdir.is_relative_to(root_path) or rdir == root_path:
            continue
        state = _run_lifecycle_state(rdir, info.run_id)
        if state == "running":
            protected_ids.add(info.run_id)
            skipped_active_ids.append(info.run_id)
        size = _dir_bytes(rdir / "blobs" if blobs_only else rdir)
        ts = _sort_key(info)[0]
        entries.append((info, rdir, size, ts))

    selected_ids: set[str] = set()
    if cutoff is not None:
        for info, _rdir, _size, ts in entries:
            if info.run_id not in protected_ids and ts < cutoff:
                selected_ids.add(info.run_id)

    if max_mb is not None:
        max_bytes = int(max_mb * 1024 * 1024)
        remaining_bytes = sum(
            size for info, _rdir, size, _ts in entries if info.run_id not in selected_ids
        )
        # Evict oldest unprotected runs first until total size fits within max_mb.
        for info, _rdir, size, _ts in reversed(entries):
            if remaining_bytes <= max_bytes:
                break
            if info.run_id in protected_ids or info.run_id in selected_ids:
                continue
            selected_ids.add(info.run_id)
            remaining_bytes -= size

    # Preserve oldest-to-newest eviction order in the report.
    targets = [(info, rdir, size) for info, rdir, size, _ts in reversed(entries) if info.run_id in selected_ids]
    kept = [info.run_id for info, _rdir, _size, _ts in entries if info.run_id not in selected_ids]

    consolidated = False
    if targets and not dry_run and consolidate_first and not blobs_only:
        for _info, rdir, _size in targets:
            if (rdir / "events.jsonl").is_file():
                consolidate_run(rdir)
        sync_workspace(root_path, target_db)
        consolidated = True

    blobs_pruned = 0
    bytes_reclaimed = 0
    runs_pruned = 0
    pruned_ids: list[str] = []

    for info, rdir, size in targets:
        if blobs_only:
            count, freed = _prune_blob_dir(rdir / "blobs", dry_run=dry_run)
            if count > 0:
                blobs_pruned += count
                bytes_reclaimed += freed
                pruned_ids.append(info.run_id)
        else:
            b_count, _ = _prune_blob_dir(rdir / "blobs", dry_run=True)
            blobs_pruned += b_count
            bytes_reclaimed += size
            runs_pruned += 1
            pruned_ids.append(info.run_id)
            if not dry_run:
                shutil.rmtree(rdir)

    return PruneReport(
        root=str(root_path),
        db=str(target_db),
        dry_run=dry_run,
        blobs_only=blobs_only,
        consolidated=consolidated,
        runs_examined=len(entries),
        runs_pruned=runs_pruned,
        blobs_pruned=blobs_pruned,
        bytes_reclaimed=bytes_reclaimed,
        pruned_run_ids=pruned_ids,
        kept_run_ids=kept,
        skipped_active_run_ids=skipped_active_ids,
    )


def rollover_run(
    run_dir: Path | str,
    next_run_dir: Path | str,
    *,
    key_file: Path | str | None = None,
    key_id: str = "default",
    prune_parent_blobs: bool = False,
    archive_parent: bool = False,
    workspace_db: Path | str | None = None,
) -> RolloverReport:
    """Verify a run, optionally sign its epoch, and roll over into a linked child run."""
    parent = Path(run_dir).resolve()
    child_path = Path(next_run_dir).resolve()
    if parent == child_path:
        raise ValueError("next_run_dir must differ from run_dir")
    if archive_parent and workspace_db is None:
        raise ValueError("archive_parent requires workspace_db so lineage and failures are preserved")

    parent_log = EventLog(parent / "events.jsonl")
    parent_count = parent_log.verify()
    parent_head = parent_log.last.hash if parent_log.last is not None else None
    manifest = _read_manifest(parent)
    agent = str(manifest.get("agent") or "unknown")

    anchor: EpochAnchor | None = None
    signed_sig: str | None = None
    anchor_dict: dict[str, Any] | None = None
    if key_file is not None:
        anchor = sign_epoch(parent, load_key(key_file), key_id=key_id)
        signed_sig = anchor.signature
        anchor_dict = anchor.model_dump(mode="json")

    child = Recorder.open(
        child_path,
        agent=agent,
        parent_run_id=parent_log.run_id,
        metadata={"rollover_from": str(parent), "parent_head_hash": parent_head},
    )
    try:
        child.record(
            EventKind.NOTE,
            {
                "event": "rollover_checkpoint",
                "parent_run_id": parent_log.run_id,
                "parent_head_hash": parent_head,
                "parent_events": parent_count,
                "epoch_signature": signed_sig,
                "epoch_anchor": anchor_dict,
            },
            actor=Actor.SYSTEM,
        )
        child_id = child.run_id
    finally:
        child.index.close()

    if workspace_db is not None:
        sync_workspace(parent.parent, workspace_db)
        if anchor is not None:
            with Index(workspace_db) as ws_idx:
                _save_epoch_anchors(ws_idx, [anchor])

    reclaimed = 0
    if archive_parent:
        consolidate_run(parent)
        sync_workspace(parent.parent, workspace_db)
        reclaimed = _dir_bytes(parent)
        shutil.rmtree(parent)
    elif prune_parent_blobs:
        _, reclaimed = _prune_blob_dir(parent / "blobs", dry_run=False)

    return RolloverReport(
        parent_run_id=parent_log.run_id,
        child_run_id=child_id,
        child_run_dir=str(child_path),
        parent_head_hash=parent_head,
        parent_events=parent_count,
        signed_epoch=signed_sig,
        epoch_anchor=anchor_dict,
        bytes_reclaimed=reclaimed,
    )
