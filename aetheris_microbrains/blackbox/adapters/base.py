"""Adapter protocol and shared import helpers.

Adapters translate an external agent's logs into Black Box events. They are
deliberately tolerant: a malformed line becomes a skipped count plus one short
error string, never an exception. They are also deliberately shy: prompt text,
message content and secret-shaped fields never reach the event log or the blob
store -- only a length and a SHA-256 digest do.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field

from ..events import Actor, Event, EventKind, canonical_json
from ..recorder import Recorder

# Keys that may never be stored verbatim. Matching is substring-based on a
# normalized key (lowercase, alphanumerics only), so ``api-key``, ``apiKey`` and
# ``API_KEY`` all collide with ``api_key``.
SENSITIVE_KEY_PARTS: tuple[str, ...] = (
    "prompt",
    "content",
    "messages",
    "api_key",
    "token",
    "secret",
    "password",
    "authorization",
    "env",
)

# Fields that are content even when their key is not in the mandatory list.
# Black Box records evidence, not prose: these are hashed like secrets.
CONTENT_KEYS: frozenset[str] = frozenset(
    {
        "detail",
        "error",
        "last_error",
        "message",
        "output",
        "rationale_summary",
        "response",
        "result_preview",
        "stderr",
        "stdout",
        "summary",
        "text",
        "traceback",
    }
)

MAX_FIELD_CHARS = 16_000  # last-resort cap on one value before it becomes a digest
MAX_BLOB_CHARS = 4_000  # whole payload larger than this goes to the blob store
MAX_ERRORS = 100  # short error strings kept in an ImportReport
_MAX_LIST_ITEMS = 512
_MAX_DICT_KEYS = 200
_MAX_DEPTH = 8


class ImportReport(BaseModel):
    """Outcome of importing one source tree."""

    adapter: str
    source: str
    events: int = 0
    skipped: int = 0
    errors: list[str] = Field(default_factory=list)


@runtime_checkable
class Adapter(Protocol):
    """One importer: parse a source tree and emit events through a Recorder."""

    name: str

    def import_run(self, source: Path, recorder: Recorder) -> ImportReport: ...


# -- redaction -------------------------------------------------------------


def _normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


_SENSITIVE_PARTS = tuple(part for part in (_normalize_key(p) for p in SENSITIVE_KEY_PARTS) if part)


def is_sensitive_key(key: str) -> bool:
    """True when a payload field name must never be stored verbatim."""
    raw = str(key).lower()
    if raw in CONTENT_KEYS:
        return True
    normalized = _normalize_key(raw)
    return any(part in normalized for part in _SENSITIVE_PARTS)


def _as_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    try:
        return canonical_json(value)
    except (TypeError, ValueError):
        return f"<{type(value).__name__}>"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def redact_value(value: Any) -> dict[str, Any]:
    """Replace a value with its shape: type, length and SHA-256 digest."""
    text = _as_text(value)
    return {
        "redacted": True,
        "type": type(value).__name__,
        "chars": len(text),
        "sha256": _sha256(text),
    }


def _is_scalar_number(value: Any) -> bool:
    # A number cannot carry a secret string; keeping token *counts* is safe.
    return value is None or isinstance(value, (int, float, bool))


def compact(value: Any, limit: int = MAX_FIELD_CHARS) -> Any:
    """Keep small values, replace oversized ones with a digest descriptor."""
    text = _as_text(value)
    if len(text) <= limit:
        return value
    return {"type": type(value).__name__, "chars": len(text), "sha256": _sha256(text)}


def sanitize(value: Any, *, depth: int = 0) -> Any:
    """Recursively redact sensitive keys and bound the size of every value."""
    if depth > _MAX_DEPTH:
        return compact(value)
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= _MAX_DICT_KEYS:
                out["_truncated_keys"] = len(value) - _MAX_DICT_KEYS
                break
            name = str(key)
            if is_sensitive_key(name) and not _is_scalar_number(item):
                out[name] = redact_value(item)
            else:
                out[name] = sanitize(item, depth=depth + 1)
        return compact(out)
    if isinstance(value, (list, tuple)):
        items = [sanitize(item, depth=depth + 1) for item in list(value)[:_MAX_LIST_ITEMS]]
        if len(value) > _MAX_LIST_ITEMS:
            items.append({"_truncated": len(value) - _MAX_LIST_ITEMS})
        return compact(items)
    if isinstance(value, str):
        return compact(value)
    return value


# -- recording -------------------------------------------------------------


def emit(
    recorder: Recorder,
    kind: EventKind,
    payload: dict[str, Any],
    *,
    actor: Actor = Actor.AGENT,
    filename: str | None = None,
    blob_threshold: int = MAX_BLOB_CHARS,
    refs: list[str] | None = None,
) -> Event:
    """Sanitize a payload and record it, spilling oversized payloads to a blob."""
    safe = sanitize(payload)
    if not isinstance(safe, dict):
        safe = {"value": safe}
    text = canonical_json(safe)
    if len(text) > blob_threshold:
        meta = {"keys": sorted(str(key) for key in safe)[:20], "chars": len(text)}
        digest = recorder.blob_text(text)
        enriched = {**meta, "blob": digest}
        if filename is not None:
            enriched["filename"] = filename
        return recorder.record(kind, enriched, actor=actor, refs=[digest, *(refs or [])])
    return recorder.record(kind, safe, actor=actor, refs=refs)


class ReportBuilder:
    """Accumulates an ImportReport while an adapter walks a source tree."""

    def __init__(self, adapter: str, source: Path | str) -> None:
        self.adapter = adapter
        self.source = str(source)
        self.events = 0
        self.skipped = 0
        self.errors: list[str] = []

    def record(
        self,
        recorder: Recorder,
        kind: EventKind,
        payload: dict[str, Any],
        *,
        actor: Actor = Actor.AGENT,
        filename: str | None = None,
        refs: list[str] | None = None,
    ) -> Event:
        event = emit(recorder, kind, payload, actor=actor, filename=filename, refs=refs)
        self.events += 1
        return event

    def skip(self, message: str) -> None:
        self.skipped += 1
        if len(self.errors) < MAX_ERRORS:
            self.errors.append(message[:240])

    def build(self) -> ImportReport:
        return ImportReport(
            adapter=self.adapter,
            source=self.source,
            events=self.events,
            skipped=self.skipped,
            errors=list(self.errors),
        )


# -- tolerant readers ------------------------------------------------------


def iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any] | None, str | None]]:
    """Yield ``(line_no, record, error)`` for each non-blank JSONL line.

    ``record`` is a dict when the line parsed, ``error`` is a short message when
    it did not. Reading never raises: an unreadable file yields one error.
    """
    try:
        handle = path.open("r", encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        yield 0, None, f"{path.name}: unreadable ({type(exc).__name__})"
        return
    with handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except (TypeError, ValueError) as exc:
                yield lineno, None, f"{path.name}:{lineno}: invalid JSON ({str(exc)[:100]})"
                continue
            if not isinstance(record, dict):
                yield lineno, None, f"{path.name}:{lineno}: not a JSON object"
                continue
            yield lineno, record, None


def read_json(path: Path) -> tuple[Any, str | None]:
    """Read one JSON file without raising; returns ``(value, error)``."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return None, f"{path.name}: unreadable ({type(exc).__name__})"
    try:
        return json.loads(text), None
    except (TypeError, ValueError) as exc:
        return None, f"{path.name}: invalid JSON ({str(exc)[:100]})"
