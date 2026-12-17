"""Content-addressed blob store and SQLite index."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from .events import Event

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id     TEXT PRIMARY KEY,
    agent      TEXT,
    started_at REAL,
    ended_at   REAL,
    status     TEXT,
    root       TEXT,
    parent_run_id TEXT
);
CREATE TABLE IF NOT EXISTS events (
    run_id TEXT NOT NULL,
    seq    INTEGER NOT NULL,
    kind   TEXT NOT NULL,
    actor  TEXT NOT NULL,
    ts     REAL NOT NULL,
    hash   TEXT NOT NULL,
    PRIMARY KEY (run_id, seq)
);
CREATE TABLE IF NOT EXISTS evals (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id  TEXT NOT NULL,
    seq     INTEGER NOT NULL,
    suite   TEXT NOT NULL,
    passed  INTEGER NOT NULL,
    score   REAL,
    payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS failures (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    signature  TEXT NOT NULL UNIQUE,
    taxonomy   TEXT,
    first_seen REAL,
    last_seen  REAL,
    count      INTEGER NOT NULL DEFAULT 1,
    payload    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS failure_occurrences (
    signature  TEXT NOT NULL,
    run_id     TEXT NOT NULL,
    event_hash TEXT NOT NULL,
    ts         REAL NOT NULL,
    PRIMARY KEY (signature, run_id, event_hash)
);
CREATE TABLE IF NOT EXISTS epoch_anchors (
    run_id     TEXT NOT NULL,
    seq        INTEGER NOT NULL,
    event_hash TEXT NOT NULL,
    ts         REAL NOT NULL,
    alg        TEXT NOT NULL,
    key_id     TEXT NOT NULL,
    signature  TEXT NOT NULL,
    PRIMARY KEY (run_id, seq, signature)
);
CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind);
CREATE INDEX IF NOT EXISTS idx_failures_taxonomy ON failures(taxonomy);
"""


class BlobStore:
    """SHA-256 addressed file store. Payloads are immutable once written."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, digest: str) -> Path:
        return self.root / digest[:2] / digest[2:]

    def put(self, data: bytes) -> str:
        digest = hashlib.sha256(data).hexdigest()
        path = self._path(digest)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return digest

    def put_text(self, text: str) -> str:
        return self.put(text.encode("utf-8"))

    def has(self, digest: str) -> bool:
        return self._path(digest).exists()

    def get(self, digest: str) -> bytes:
        return self._path(digest).read_bytes()

    def get_text(self, digest: str) -> str:
        return self.get(digest).decode("utf-8")


class Index:
    """Queryable metadata over runs, events, evals and failures."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path)
        # The index is derived data: the hash-chained JSONL log is the source
        # of truth, so we trade a little durability for usable write latency
        # (on slow drives FULL synchronous can cost seconds per commit).
        self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.executescript(_SCHEMA)
        columns = {row[1] for row in self._conn.execute("PRAGMA table_info(runs)")}
        if "parent_run_id" not in columns:
            self._conn.execute("ALTER TABLE runs ADD COLUMN parent_run_id TEXT")
        self._conn.commit()

    @property
    def connection(self) -> sqlite3.Connection:
        """Shared connection for cooperating storage modules (e.g. FailureDB).

        They must use this connection rather than opening their own so writes
        stay consistent (and in-memory indexes keep working).
        """
        return self._conn

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Index:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def add_run(
        self,
        run_id: str,
        agent: str,
        started_at: float,
        root: str,
        status: str = "running",
        parent_run_id: str | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO runs(run_id, agent, started_at, root, status, parent_run_id) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, agent, started_at, root, status, parent_run_id),
        )
        self._conn.commit()

    def lineage(self, run_id: str) -> list[str]:
        """The run and its ancestors, nearest first.

        Stops at a missing parent or a cycle: lineage is advisory metadata, it
        must never hang a query.
        """
        chain: list[str] = []
        seen: set[str] = set()
        current: str | None = run_id
        while current and current not in seen:
            seen.add(current)
            chain.append(current)
            row = self._conn.execute(
                "SELECT parent_run_id FROM runs WHERE run_id = ?", (current,)
            ).fetchone()
            current = row[0] if row else None
        return chain

    def finish_run(self, run_id: str, ended_at: float, status: str) -> None:
        self._conn.execute(
            "UPDATE runs SET ended_at = ?, status = ? WHERE run_id = ?",
            (ended_at, status, run_id),
        )
        self._conn.commit()

    def add_event(self, event: Event) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO events(run_id, seq, kind, actor, ts, hash) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (event.run_id, event.seq, event.kind.value, event.actor.value, event.ts, event.hash),
        )
        self._conn.commit()

    def record_eval(
        self, run_id: str, seq: int, suite: str, passed: bool, score: float | None, payload: dict[str, Any]
    ) -> None:
        self._conn.execute(
            "INSERT INTO evals(run_id, seq, suite, passed, score, payload) VALUES (?, ?, ?, ?, ?, ?)",
            (run_id, seq, suite, int(passed), score, json.dumps(payload)),
        )
        self._conn.commit()

    def record_failure(
        self, signature: str, taxonomy: str | None, ts: float, payload: dict[str, Any]
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO failures(signature, taxonomy, first_seen, last_seen, count, payload)
            VALUES (?, ?, ?, ?, 1, ?)
            ON CONFLICT(signature) DO UPDATE SET
                last_seen = excluded.last_seen,
                count = failures.count + 1
            """,
            (signature, taxonomy, ts, ts, json.dumps(payload)),
        )
        self._conn.commit()

    def has_seen_failure(self, signature: str) -> bool:
        cur = self._conn.execute("SELECT 1 FROM failures WHERE signature = ?", (signature,))
        return cur.fetchone() is not None

    def stats(self) -> dict[str, int]:
        def count(table: str) -> int:
            return int(self._conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])

        return {
            "runs": count("runs"),
            "events": count("events"),
            "evals": count("evals"),
            "failures": count("failures"),
        }
