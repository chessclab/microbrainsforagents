"""Recorder facade: one run directory, one hash-chained log, blobs and index.

A run directory is portable and self-verifying::

    <run_dir>/
        manifest.json     # run metadata (agent, platform, schema version)
        events.jsonl      # hash-chained event log
        blobs/            # content-addressed payloads
        index.db          # SQLite metadata (runs, events, evals, failures)
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

from .events import Actor, Event, EventKind, SCHEMA_VERSION
from .log import EventLog
from .store import BlobStore, Index


class Recorder:
    """Records one agent run.

    Recording fails open by design: a recorder error must never take down the
    agent it observes. Gates built on top of the recording fail closed instead.
    """

    def __init__(self, run_dir: Path | str, run_id: str | None = None, agent: str = "unknown") -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log = EventLog(self.run_dir / "events.jsonl", run_id=run_id)
        self.run_id = self.log.run_id
        self.blobs = BlobStore(self.run_dir / "blobs")
        self.index = Index(self.run_dir / "index.db")
        self.agent = agent
        self._closed = False

    @classmethod
    def open(
        cls,
        run_dir: Path | str,
        agent: str = "unknown",
        run_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        parent_run_id: str | None = None,
    ) -> Recorder:
        """Open (or continue) a run directory and record ``run.start``."""
        recorder = cls(run_dir, run_id=run_id, agent=agent)
        metadata = metadata or {}
        manifest_path = recorder.run_dir / "manifest.json"
        if not manifest_path.exists():
            manifest = {
                "run_id": recorder.run_id,
                "agent": agent,
                "parent_run_id": parent_run_id,
                "created_at": time.time(),
                "schema_version": SCHEMA_VERSION,
                "python": sys.version,
                "platform": platform.platform(),
                **metadata,
            }
            manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        recorder.index.add_run(
            recorder.run_id, agent, time.time(), str(recorder.run_dir), parent_run_id=parent_run_id
        )
        recorder.record(
            EventKind.RUN_START,
            {
                "agent": agent,
                "cwd": str(Path.cwd()),
                "platform": platform.platform(),
                **({"parent_run_id": parent_run_id} if parent_run_id else {}),
                **metadata,
            },
            actor=Actor.SYSTEM,
        )
        return recorder

    # -- recording ---------------------------------------------------------

    def record(
        self,
        kind: EventKind,
        payload: dict[str, Any] | None = None,
        actor: Actor = Actor.AGENT,
        refs: list[str] | None = None,
    ) -> Event:
        event = Event(seq=0, run_id=self.run_id, kind=kind, actor=actor, payload=payload or {}, refs=refs or [])
        sealed = self.log.append(event)
        self.index.add_event(sealed)
        return sealed

    def note(self, message: str, **payload: Any) -> Event:
        return self.record(EventKind.NOTE, {"message": message, **payload})

    def error(self, message: str, **payload: Any) -> Event:
        return self.record(EventKind.RUN_ERROR, {"message": message, **payload}, actor=Actor.SYSTEM)

    # -- blobs -------------------------------------------------------------

    def blob(self, data: bytes) -> str:
        return self.blobs.put(data)

    def blob_text(self, text: str) -> str:
        return self.blobs.put_text(text)

    def record_blob(
        self,
        kind: EventKind,
        payload: dict[str, Any],
        text: str,
        actor: Actor = Actor.AGENT,
        filename: str | None = None,
    ) -> Event:
        digest = self.blob_text(text)
        enriched = {**payload, "blob": digest}
        if filename is not None:
            enriched["filename"] = filename
        return self.record(kind, enriched, actor=actor, refs=[digest])

    # -- lifecycle ---------------------------------------------------------

    def close(self, status: str = "completed") -> None:
        if self._closed:
            return
        self.record(EventKind.RUN_END, {"status": status}, actor=Actor.SYSTEM)
        self.index.finish_run(self.run_id, time.time(), status)
        self.index.close()
        self._closed = True

    def __enter__(self) -> Recorder:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close(status="failed" if exc is not None else "completed")
