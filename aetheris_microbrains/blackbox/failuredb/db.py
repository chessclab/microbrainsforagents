"""Persistent failure memory: deduplicated records and fix-attempt history.

Storage reuses the shared ``Index`` ``failures`` table. The ``payload`` column
holds JSON of the form::

    {"summary": str, "detail": {...}, "fix_attempts": [FixAttempt, ...]}

so no schema change is needed and the Index's counters stay authoritative.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..store import Index
from .taxonomy import normalize_error, signature_of


def _now() -> float:
    """Clock indirection so tests can control first_seen/last_seen."""
    return time.time()


class FixAttempt(BaseModel):
    """One attempted repair of a failure, and what happened to it."""

    fix: str
    outcome: Literal["failed", "succeeded", "unknown"]
    run_id: str | None = None
    ts: float


class FailureRecord(BaseModel):
    """A deduplicated failure class."""

    signature: str
    taxonomy: str
    summary: str
    detail: dict[str, Any] = Field(default_factory=dict)
    first_seen: float
    last_seen: float
    count: int
    fix_attempts: list[FixAttempt] = Field(default_factory=list)


_COLUMNS = "signature, taxonomy, first_seen, last_seen, count, payload"


class FailureDB:
    """Failure memory backed by the ``failures`` table of an :class:`Index`."""

    def __init__(self, index: Index) -> None:
        self.index = index
        # Share the Index's connection (public surface) rather than opening a
        # second one: a second connection would not see an in-memory index and
        # could race the Index's own writes.
        self._conn = index.connection

    # ------------------------------------------------------------------ reads

    def _fetch(self, signature: str) -> tuple[Any, ...] | None:
        cur = self._conn.execute(
            f"SELECT {_COLUMNS} FROM failures WHERE signature = ?", (signature,)
        )
        return cur.fetchone()

    @staticmethod
    def _payload(row: tuple[Any, ...]) -> dict[str, Any]:
        try:
            payload = json.loads(row[5])
        except (TypeError, ValueError):
            return {}
        return payload if isinstance(payload, dict) else {}

    def _to_record(self, row: tuple[Any, ...]) -> FailureRecord:
        payload = self._payload(row)
        attempts: list[FixAttempt] = []
        for raw in payload.get("fix_attempts") or []:
            try:
                attempts.append(FixAttempt.model_validate(raw))
            except ValueError:
                continue  # keep a record readable even if one attempt is corrupt
        detail = payload.get("detail")
        return FailureRecord(
            signature=row[0],
            taxonomy=row[1] or "unknown",
            summary=str(payload.get("summary", "")),
            detail=detail if isinstance(detail, dict) else {},
            first_seen=float(row[2]),
            last_seen=float(row[3]),
            count=int(row[4]),
            fix_attempts=attempts,
        )

    def lookup(self, signature: str) -> FailureRecord | None:
        """The record for *signature*, or None if it was never recorded."""
        row = self._fetch(signature)
        return None if row is None else self._to_record(row)

    def all(self) -> list[FailureRecord]:
        """Every failure, newest first."""
        cur = self._conn.execute(
            f"SELECT {_COLUMNS} FROM failures ORDER BY last_seen DESC, id DESC"
        )
        return [self._to_record(row) for row in cur.fetchall()]

    def search(self, query: str, limit: int = 20) -> list[FailureRecord]:
        """Case-insensitive substring search over summary, taxonomy and detail.

        Results are newest first; an empty query returns the newest records.
        """
        if limit <= 0:
            return []
        needle = query.strip().lower()
        hits: list[FailureRecord] = []
        for record in self.all():
            if needle:
                haystack = " ".join(
                    (
                        record.summary,
                        record.taxonomy,
                        json.dumps(record.detail, sort_keys=True, default=str),
                    )
                ).lower()
                if needle not in haystack:
                    continue
            hits.append(record)
            if len(hits) >= limit:
                break
        return hits

    # ----------------------------------------------------------------- writes

    def _legacy_db_tag(self, db_tag: str | None = None) -> str:
        if db_tag:
            return db_tag
        row = self._conn.execute("SELECT run_id FROM runs ORDER BY started_at LIMIT 1").fetchone()
        if row and row[0]:
            return str(row[0])
        return hashlib.sha256(str(self.index.path).encode("utf-8", "replace")).hexdigest()[:12]

    def _backfill_legacy_occurrences(self, signature: str, db_tag: str | None = None) -> int:
        row = self._conn.execute(
            "SELECT count, first_seen FROM failures WHERE signature = ?", (signature,)
        ).fetchone()
        if row is None:
            return 0
        total_count = int(row[0] or 0)
        first_seen = float(row[1] or _now())
        existing_occ = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM failure_occurrences WHERE signature = ?", (signature,)
            ).fetchone()[0]
        )
        missing = total_count - existing_occ
        if missing <= 0:
            return 0
        legacy_run = f"__legacy__:{self._legacy_db_tag(db_tag)}"
        inserted = 0
        for idx in range(missing):
            cur = self._conn.execute(
                """
                INSERT OR IGNORE INTO failure_occurrences(signature, run_id, event_hash, ts)
                VALUES (?, ?, ?, ?)
                """,
                (signature, legacy_run, f"legacy:{signature}:{idx}", first_seen),
            )
            inserted += int(cur.rowcount == 1)
        return inserted

    def backfill_all_legacy_occurrences(self, db_tag: str | None = None) -> int:
        """Migrate pre-``failure_occurrences`` rows so historical counts stay exact."""
        sigs = [row[0] for row in self._conn.execute("SELECT signature FROM failures").fetchall()]
        added = 0
        for sig in sigs:
            added += self._backfill_legacy_occurrences(sig, db_tag=db_tag)
        if added:
            self._conn.commit()
        return added

    def record(
        self,
        taxonomy: str,
        summary: str,
        detail: dict[str, Any] | None = None,
        key_fields: Mapping[str, Any] | None = None,
        *,
        run_id: str | None = None,
        event_hash: str | None = None,
    ) -> FailureRecord:
        """Remember a failure, deduplicating it by signature.

        ``key_fields`` selects what identifies the failure; when omitted the
        ``detail`` mapping is used, falling back to the summary so two failures
        that share only a taxonomy stay distinct.

        When ``run_id`` and ``event_hash`` are both provided, each source event
        is recorded idempotently in ``failure_occurrences`` so re-consolidating
        the same run never inflates ``count``.
        """
        now = _now()
        detail = dict(detail or {})
        if key_fields is not None:
            fields: Mapping[str, Any] = key_fields
        elif detail:
            fields = detail
        else:
            fields = {"summary": summary}
        signature = signature_of(taxonomy, fields)
        payload = {"summary": summary, "detail": detail, "fix_attempts": []}
        self._backfill_legacy_occurrences(signature)
        eff_run_id = str(run_id) if run_id is not None else "__direct__"
        eff_event_hash = str(event_hash) if event_hash is not None else uuid.uuid4().hex
        occ_cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO failure_occurrences(signature, run_id, event_hash, ts)
            VALUES (?, ?, ?, ?)
            """,
            (signature, eff_run_id, eff_event_hash, now),
        )
        inserted = occ_cur.rowcount == 1
        existing = self._fetch(signature)
        if existing is None:
            self._conn.execute(
                """
                INSERT INTO failures(signature, taxonomy, first_seen, last_seen, count, payload)
                VALUES (?, ?, ?, ?, 1, ?)
                """,
                (signature, taxonomy, now, now, json.dumps(payload, default=str)),
            )
        elif inserted:
            self._conn.execute(
                """
                UPDATE failures
                SET first_seen = MIN(first_seen, ?),
                    last_seen = MAX(last_seen, ?),
                    count = count + 1
                WHERE signature = ?
                """,
                (now, now, signature),
            )
        self._conn.commit()
        record = self.lookup(signature)
        if record is None:  # pragma: no cover - the row was just written
            raise RuntimeError(f"failure {signature} vanished after write")
        return record

    def add_fix_attempt(
        self, signature: str, fix: str, outcome: str, run_id: str | None = None
    ) -> None:
        """Append a repair attempt to a known failure and persist it."""
        row = self._fetch(signature)
        if row is None:
            raise KeyError(f"unknown failure signature: {signature}")
        attempt = FixAttempt(fix=fix, outcome=outcome, run_id=run_id, ts=_now())
        payload = self._payload(row)
        attempts = payload.get("fix_attempts")
        if not isinstance(attempts, list):
            attempts = []
        attempts.append(attempt.model_dump(mode="json"))
        payload["fix_attempts"] = attempts
        self._conn.execute(
            "UPDATE failures SET payload = ? WHERE signature = ?",
            (json.dumps(payload, default=str), signature),
        )
        self._conn.commit()

    def has_fix_already_failed(self, signature: str, fix: str) -> bool:
        """True only if this exact (normalized) fix was already tried and failed."""
        record = self.lookup(signature)
        if record is None:
            return False
        wanted = normalize_error(fix)
        return any(
            attempt.outcome == "failed" and normalize_error(attempt.fix) == wanted
            for attempt in record.fix_attempts
        )
