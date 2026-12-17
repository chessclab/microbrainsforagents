"""Append-only, hash-chained JSONL event log for a single run."""

from __future__ import annotations

import json
import sys
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from .events import Event


class ChainError(RuntimeError):
    """Raised when a log has been tampered with or is internally inconsistent."""


_THREAD_LOCKS: dict[Path, threading.RLock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


def _thread_lock_for(path: Path) -> threading.RLock:
    resolved = path.resolve()
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[resolved] = lock
        return lock


@contextmanager
def _serialized_append_lock(log_path: Path, timeout_s: float = 10.0) -> Iterator[None]:
    """Serialize appends across threads and independent EventLog instances/processes."""
    tlock = _thread_lock_for(log_path)
    lock_path = log_path.with_name(log_path.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with tlock:
        fh = lock_path.open("a+b")
        locked = False
        try:
            if fh.tell() == 0:
                fh.write(b"0")
                fh.flush()
            deadline = time.monotonic() + timeout_s
            if sys.platform == "win32":
                import msvcrt

                while True:
                    try:
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.005)
            else:
                import fcntl

                while True:
                    try:
                        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        locked = True
                        break
                    except BlockingIOError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(0.005)
            yield
        finally:
            if locked:
                try:
                    if sys.platform == "win32":
                        import msvcrt

                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl

                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                except OSError as exc:
                    _ = exc
            fh.close()


class EventLog:
    """One run's event log.

    The file is the source of truth: one JSON event per line, each carrying the
    hash of its predecessor. Opening an existing log continues the chain.
    """

    def __init__(self, path: Path | str, run_id: str | None = None) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        last: Event | None = None
        last_stat: tuple[int, int] | None = None
        if self.path.exists():
            last, last_stat = self._read_tail_with_stat()
        self._last = last
        self._last_stat = last_stat
        self._explicit_run_id = run_id is not None
        self.run_id = run_id or (last.run_id if last else uuid.uuid4().hex)

    def _read_tail_with_stat(self) -> tuple[Event | None, tuple[int, int] | None]:
        if not self.path.exists():
            return None, None
        st = self.path.stat()
        events = list(self.iter_events())
        last = events[-1] if events else None
        return last, (st.st_size, st.st_mtime_ns)

    @property
    def last(self) -> Event | None:
        return self._last

    def append(self, event: Event) -> Event:
        """Seal an event into the chain and persist it under a serialized lock."""
        with _serialized_append_lock(self.path):
            if self.path.exists():
                st = self.path.stat()
                cur_stat = (st.st_size, st.st_mtime_ns)
                if self._last_stat != cur_stat:
                    last, cur_stat = self._read_tail_with_stat()
                    self._last = last
                    self._last_stat = cur_stat
                    if last is not None and not self._explicit_run_id:
                        self.run_id = last.run_id
            else:
                self._last = None
                self._last_stat = None

            seq = 0 if self._last is None else self._last.seq + 1
            prev_hash = None if self._last is None else self._last.hash
            sealed = event.model_copy(
                update={
                    "seq": seq,
                    "run_id": self.run_id,
                    "prev_hash": prev_hash,
                }
            ).sealed()
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(sealed.model_dump(mode="json"), ensure_ascii=False) + "\n")
                fh.flush()
            st_after = self.path.stat()
            self._last = sealed
            self._last_stat = (st_after.st_size, st_after.st_mtime_ns)
            return sealed

    def iter_events(self) -> Iterator[Event]:
        with self.path.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    yield Event.model_validate_json(line)
                except ValueError as exc:  # pragma: no cover - corrupted input
                    raise ChainError(f"{self.path}:{line_no}: invalid event") from exc

    def verify(self) -> int:
        """Check hashes and linkage; return the number of verified events."""
        prev: Event | None = None
        count = 0
        for event in self.iter_events():
            if prev is None:
                if event.seq != 0:
                    raise ChainError(f"first event has seq {event.seq}, expected 0")
                if event.prev_hash is not None:
                    raise ChainError("first event has a prev_hash")
            else:
                if event.run_id != prev.run_id:
                    raise ChainError(
                        f"run_id mismatch at seq {event.seq}: expected {prev.run_id!r}, got {event.run_id!r}"
                    )
                if event.seq != prev.seq + 1:
                    raise ChainError(f"seq gap after {prev.seq}: got {event.seq}")
                if event.prev_hash != prev.hash:
                    raise ChainError(f"broken chain at seq {event.seq}")
            if not event.verify():
                raise ChainError(f"hash mismatch at seq {event.seq}")
            prev = event
            count += 1
        return count
