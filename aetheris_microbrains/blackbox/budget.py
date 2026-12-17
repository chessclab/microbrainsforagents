"""Durable compute/token budget ledger backed by the shared ``Index``.

The ledger owns its own ``budget_entries`` table and creates it lazily through
``Index.connection`` (the same public surface ``FailureDB`` uses), so it never
touches the Index schema and never opens a second connection.

Balances are plain sums: charges are positive and credits/refunds are negative,
both legal. Entries imported from a run's hash-chained log carry the event hash
as ``source``; the uniqueness key is ``(source, kind, unit)`` so one event can
fan out into several entries (prompt/completion/cached tokens plus cost) while
re-importing the same run still adds nothing.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .events import Event, EventKind
from .log import EventLog
from .store import Index

_SCHEMA = """
CREATE TABLE IF NOT EXISTS budget_entries (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    kind   TEXT NOT NULL,
    amount REAL NOT NULL,
    unit   TEXT NOT NULL,
    ts     REAL NOT NULL,
    source TEXT,
    meta   TEXT NOT NULL DEFAULT '{}',
    UNIQUE(source, kind, unit)
);
CREATE INDEX IF NOT EXISTS idx_budget_run_unit ON budget_entries(run_id, unit);
"""

_COLUMNS = "run_id, kind, amount, unit, ts, source, meta"

_TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "cached_tokens")


class BudgetEntry(BaseModel):
    """One ledger line: a charge against a run (negative amounts are credits)."""

    run_id: str
    kind: str
    amount: float
    unit: str
    ts: float
    source: str | None = None
    meta: dict[str, Any] = Field(default_factory=dict)


def _as_amount(value: Any) -> float | None:
    """A finite float for a well-formed JSON number, else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _as_name(value: Any) -> str | None:
    """A non-empty trimmed string, else None."""
    if isinstance(value, str):
        value = value.strip()
        if value:
            return value
    return None


class BudgetLedger:
    """Compute/token budget ledger stored in an :class:`Index` database."""

    def __init__(self, index: Index) -> None:
        self.index = index
        # Share the Index's connection rather than opening a second one: a
        # second connection would not see an in-memory index and could race
        # the Index's own writes.
        self._conn = index.connection
        self._ready = False

    # -- schema -------------------------------------------------------------

    def _ensure_schema(self) -> None:
        if self._ready:
            return
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._ready = True

    # -- writes -------------------------------------------------------------

    def _insert(self, entry: BudgetEntry) -> bool:
        """Persist one entry; False when its (source, kind, unit) already exists."""
        cur = self._conn.execute(
            "INSERT OR IGNORE INTO budget_entries"
            "(run_id, kind, amount, unit, ts, source, meta) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                entry.run_id,
                entry.kind,
                entry.amount,
                entry.unit,
                entry.ts,
                entry.source,
                json.dumps(entry.meta, default=str),
            ),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def charge(
        self,
        run_id: str,
        amount: float,
        unit: str,
        kind: str = "compute",
        meta: dict[str, Any] | None = None,
    ) -> BudgetEntry:
        """Record one charge; negative or zero amounts are credits/no-ops."""
        self._ensure_schema()
        value = float(amount)
        if not math.isfinite(value):
            raise ValueError("amount must be finite")
        entry = BudgetEntry(
            run_id=run_id,
            kind=kind,
            amount=value,
            unit=unit,
            ts=time.time(),
            meta=dict(meta or {}),
        )
        self._insert(entry)
        return entry

    def import_events(self, run_dir: Path) -> list[BudgetEntry]:
        """Import budget-bearing events from ``<run_dir>/events.jsonl``.

        Only newly inserted entries are returned, so importing the same run
        twice yields an empty list the second time.
        """
        self._ensure_schema()
        path = Path(run_dir) / "events.jsonl"
        if not path.exists():
            return []
        imported: list[BudgetEntry] = []
        for event in EventLog(path).iter_events():
            # Sealed events always carry a hash; the fallback keeps
            # hand-written logs idempotent too.
            source = event.hash or f"seq:{event.run_id}:{event.seq}"
            for entry in self._entries_from_event(event, source):
                if self._insert(entry):
                    imported.append(entry)
        return imported

    @staticmethod
    def _entries_from_event(event: Event, source: str) -> list[BudgetEntry]:
        """Map one event to ledger entries; anything malformed maps to nothing."""
        payload = event.payload
        if event.kind == EventKind.BUDGET:
            amount = _as_amount(payload.get("amount"))
            if amount is None:
                return []
            unit = _as_name(payload.get("unit")) or _as_name(payload.get("units")) or "unit"
            kind = _as_name(payload.get("kind")) or "compute"
            meta = payload.get("meta")
            return [
                BudgetEntry(
                    run_id=event.run_id,
                    kind=kind,
                    amount=amount,
                    unit=unit,
                    ts=event.ts,
                    source=source,
                    meta=dict(meta) if isinstance(meta, dict) else {},
                )
            ]
        if event.kind == EventKind.MODEL_RESPONSE:
            usage = payload.get("usage")
            # Providers nest usage under "usage"; accept flat payloads too and
            # let the nested block win when both are present.
            view = {**payload, **usage} if isinstance(usage, dict) else payload
            entries: list[BudgetEntry] = []
            for field in _TOKEN_FIELDS:
                value = _as_amount(view.get(field))
                if value is not None:
                    entries.append(
                        BudgetEntry(
                            run_id=event.run_id,
                            kind=field,
                            amount=value,
                            unit="tokens",
                            ts=event.ts,
                            source=source,
                        )
                    )
            cost = _as_amount(view.get("cost_usd"))
            if cost is not None:
                entries.append(
                    BudgetEntry(
                        run_id=event.run_id,
                        kind="cost",
                        amount=cost,
                        unit="usd",
                        ts=event.ts,
                        source=source,
                    )
                )
            return entries
        return []

    # -- reads --------------------------------------------------------------

    @staticmethod
    def _to_entry(row: tuple[Any, ...]) -> BudgetEntry | None:
        try:
            meta = json.loads(row[6])
        except (TypeError, ValueError):
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        try:
            return BudgetEntry(
                run_id=str(row[0]),
                kind=str(row[1]),
                amount=float(row[2]),
                unit=str(row[3]),
                ts=float(row[4]),
                source=None if row[5] is None else str(row[5]),
                meta=meta,
            )
        except (TypeError, ValueError):
            return None

    def entries(self, run_id: str | None = None) -> list[BudgetEntry]:
        """Ledger rows in chronological order (newest last, insertion as tie-break)."""
        self._ensure_schema()
        sql = f"SELECT {_COLUMNS} FROM budget_entries"
        params: tuple[Any, ...] = ()
        if run_id is not None:
            sql += " WHERE run_id = ?"
            params = (run_id,)
        sql += " ORDER BY ts ASC, id ASC"
        rows = self._conn.execute(sql, params).fetchall()
        return [entry for row in rows if (entry := self._to_entry(row)) is not None]

    def balance(self, run_id: str, unit: str) -> float:
        """Net total charged to *run_id* in *unit* (0.0 when nothing was)."""
        self._ensure_schema()
        row = self._conn.execute(
            "SELECT COALESCE(SUM(amount), 0.0) FROM budget_entries WHERE run_id = ? AND unit = ?",
            (run_id, unit),
        ).fetchone()
        return float(row[0])

    def spend_report(self, run_id: str | None = None) -> dict[str, dict[str, float]]:
        """Totals per run and unit, as ``run -> unit -> total``."""
        self._ensure_schema()
        sql = "SELECT run_id, unit, SUM(amount) FROM budget_entries"
        params: tuple[Any, ...] = ()
        if run_id is not None:
            sql += " WHERE run_id = ?"
            params = (run_id,)
        sql += " GROUP BY run_id, unit ORDER BY run_id, unit"
        report: dict[str, dict[str, float]] = {}
        for row_run, unit, total in self._conn.execute(sql, params):
            report.setdefault(row_run, {})[unit] = float(total)
        return report
