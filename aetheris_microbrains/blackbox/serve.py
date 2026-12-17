"""Read-only local eval API over a directory of Black Box run directories.

The server exposes one run-directory tree as JSON over HTTP. It is deliberately
small and dependency-free (stdlib ``http.server`` plus pydantic) and read-only:
there are no mutating handlers, and run ids are only ever compared against the
registry's scan results - never joined into a filesystem path.

Endpoints::

    GET /                                -> Observatory Lite web UI (HTML)
    GET /health                          -> {"ok": true, "runs": <count>}
    GET /workspace/summary               -> PilotReport JSON across all runs
    GET /runs                            -> [RunInfo]
    GET /runs/<run_id>                   -> RunInfo (+ "index": Index.stats())
    GET /runs/<run_id>/events?limit=N     -> {"run_id": ..., "events": [...]}
    GET /runs/<run_id>/failures           -> [FailureRecord]
    GET /runs/<run_id>/spend              -> {"<run_id>": {"<unit>": total}}
    GET /runs/<run_id>/verify             -> {"run_id": ..., "ok": bool, "events": int, "error": ...}
    GET /runs/<run_id>/lineage            -> {"run_id": ..., "lineage": [...]}

Unknown runs and paths answer 404; every non-GET method answers 405.
"""

from __future__ import annotations

import json
import math
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from pydantic import BaseModel

from .budget import BudgetLedger
from .events import Event
from .failuredb import FailureDB
from .log import ChainError, EventLog
from .store import Index
from .ui import OBSERVATORY_HTML

__all__ = ["Registry", "RunInfo", "make_server", "serve"]

_DEFAULT_LIMIT = 100
_MAX_LIMIT = 1000


class RunInfo(BaseModel):
    """One run discovered under the registry root."""

    run_id: str
    agent: str
    path: str
    created_at: float | None
    events: int


def _manifest_fields(path: Path) -> tuple[str | None, str, float | None]:
    """(run_id, agent, created_at) from a manifest, with safe fallbacks."""
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return None, "unknown", None
    if not isinstance(data, dict):
        return None, "unknown", None

    run_id = data.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        run_id = None

    agent = data.get("agent")
    if not isinstance(agent, str) or not agent.strip():
        agent = "unknown"

    created = data.get("created_at")
    created_at: float | None = None
    if isinstance(created, (int, float)) and not isinstance(created, bool):
        value = float(created)
        if math.isfinite(value):
            created_at = value
    return run_id, agent, created_at


class Registry:
    """The runs under one root, discoverable by exact run id only.

    ``root`` is the only filesystem path the registry ever uses. ``run()``
    matches ids against the scanned manifests, so an id such as ``"../secret"``
    is just a string that does not match - it is never resolved as a path.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        # events.jsonl -> (mtime_ns, size, parseable event count)
        self._event_counts: dict[Path, tuple[int, int, int]] = {}

    def runs(self) -> list[RunInfo]:
        """Scan ``root`` for directories holding a manifest and an event log."""
        try:
            entries = sorted(self.root.iterdir(), key=lambda entry: entry.name)
        except OSError:
            return []
        found: dict[str, RunInfo] = {}
        for entry in entries:
            if not entry.is_dir():
                continue
            manifest = entry / "manifest.json"
            log = entry / "events.jsonl"
            if not (manifest.is_file() and log.is_file()):
                continue
            run_id, agent, created_at = _manifest_fields(manifest)
            info = RunInfo(
                run_id=run_id or entry.name,
                agent=agent,
                path=str(entry),
                created_at=created_at,
                events=self._count_events(log),
            )
            # A duplicated run id is ambiguous; the first directory (by name)
            # wins so the listing stays deterministic.
            found.setdefault(info.run_id, info)
        return sorted(
            found.values(),
            key=lambda info: (info.created_at is None, -(info.created_at or 0.0), info.run_id),
        )

    def run(self, run_id: str) -> RunInfo | None:
        """The run whose id is exactly ``run_id``, or None. Never a path lookup."""
        for info in self.runs():
            if info.run_id == run_id:
                return info
        return None

    def _count_events(self, path: Path) -> int:
        """Count parseable events, skipping malformed lines.

        Cached per (mtime, size): listing runs must not re-parse a large log on
        every request, but an appended or rewritten log is always re-read.
        """
        try:
            stat = path.stat()
        except OSError:
            return 0
        cached = self._event_counts.get(path)
        if cached is not None and cached[0] == stat.st_mtime_ns and cached[1] == stat.st_size:
            return cached[2]
        count = 0
        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        Event.model_validate_json(line)
                    except ValueError:
                        continue
                    count += 1
        except OSError:
            return 0
        self._event_counts[path] = (stat.st_mtime_ns, stat.st_size, count)
        return count


def _read_events(path: Path, limit: int) -> list[dict[str, Any]]:
    """The newest ``limit`` parseable events, oldest first (newest-last)."""
    if limit <= 0:
        return []
    newest: deque[Event] = deque(maxlen=limit)
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    newest.append(Event.model_validate_json(line))
                except ValueError:
                    continue
    except OSError:
        return []
    return [event.model_dump(mode="json") for event in newest]


def _limit(query: dict[str, list[str]]) -> int:
    """Requested limit, defaulting on garbage and clamping to [0, max]."""
    raw = query.get("limit", [None])[0]
    if raw is None:
        return _DEFAULT_LIMIT
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_LIMIT
    return max(0, min(value, _MAX_LIMIT))


def _index_path(info: RunInfo) -> Path:
    # info.path comes from Registry's own scan of the configured root, never
    # from the request, so joining index.db onto it cannot be steered by a user.
    return Path(info.path) / "index.db"


def _run_detail(info: RunInfo) -> dict[str, Any]:
    detail = info.model_dump(mode="json")
    db = _index_path(info)
    if db.is_file():
        with Index(db) as index:
            detail["index"] = index.stats()
    return detail


def _failure_records(info: RunInfo) -> list[dict[str, Any]]:
    db = _index_path(info)
    if not db.is_file():
        return []
    with Index(db) as index:
        return [record.model_dump(mode="json") for record in FailureDB(index).all()]


def _spend_report(info: RunInfo) -> dict[str, dict[str, float]]:
    db = _index_path(info)
    if not db.is_file():
        return {}
    with Index(db) as index:
        tables = {
            row[0]
            for row in index.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        # Constructing the ledger installs its table on first use; never do that
        # against a run directory this API is only supposed to read.
        if "budget_entries" not in tables:
            return {}
        return BudgetLedger(index).spend_report(info.run_id)


def _verify_run(info: RunInfo) -> dict[str, Any]:
    log = EventLog(Path(info.path) / "events.jsonl")
    try:
        count = log.verify()
    except ChainError as exc:
        return {"run_id": info.run_id, "ok": False, "events": 0, "error": str(exc)}
    return {"run_id": info.run_id, "ok": True, "events": count, "error": None}


def _lineage_report(info: RunInfo) -> dict[str, Any]:
    db = _index_path(info)
    if not db.is_file():
        return {"run_id": info.run_id, "lineage": [info.run_id]}
    with Index(db) as index:
        tables = {
            row[0]
            for row in index.connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if "runs" not in tables:
            return {"run_id": info.run_id, "lineage": [info.run_id]}
        chain = index.lineage(info.run_id)
        return {"run_id": info.run_id, "lineage": chain or [info.run_id]}


class _EvalHandler(BaseHTTPRequestHandler):
    """JSON request handler; one dynamically built subclass per server."""

    server_version = "BlackBoxEval/0.1"
    registry: Registry

    # -- responses ---------------------------------------------------------

    def _send_json(
        self,
        status: int,
        payload: Any,
        headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_html(self, status: int, html: str) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _not_found(self, message: str = "not found") -> None:
        self._send_json(404, {"error": message})

    def _method_not_allowed(self) -> None:
        self._send_json(405, {"error": "method not allowed"}, headers={"Allow": "GET"})

    # Every non-GET method is rejected the same way.
    do_POST = _method_not_allowed
    do_PUT = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_OPTIONS = _method_not_allowed
    do_HEAD = _method_not_allowed

    # -- routing -----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - http.server's naming convention
        try:
            self._route()
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:  # noqa: BLE001 - never leak a traceback to a client
            self.log_error("unhandled error: %r", exc)
            try:
                self._send_json(500, {"error": "internal error"})
            except OSError:
                pass

    def _route(self) -> None:
        parsed = urlsplit(self.path)
        # Decode segments separately: a percent-encoded "../" stays one segment
        # and is then matched as a literal run id, never used as a path.
        parts = [unquote(part) for part in parsed.path.split("/") if part]

        if not parts:
            self._send_html(200, OBSERVATORY_HTML)
            return
        if parts == ["health"]:
            self._send_json(200, {"ok": True, "runs": len(self.registry.runs())})
            return
        if parts == ["workspace", "summary"]:
            from .report import generate_pilot_report

            self._send_json(
                200, generate_pilot_report(self.registry.root).model_dump(mode="json")
            )
            return
        if parts == ["runs"]:
            self._send_json(
                200, [info.model_dump(mode="json") for info in self.registry.runs()]
            )
            return
        if len(parts) < 2 or parts[0] != "runs":
            self._not_found()
            return

        info = self.registry.run(parts[1])
        if info is None:
            self._not_found("unknown run")
            return
        if len(parts) == 2:
            self._send_json(200, _run_detail(info))
            return
        if len(parts) != 3:
            self._not_found()
            return

        action = parts[2]
        if action == "events":
            query = parse_qs(parsed.query, keep_blank_values=True)
            events = _read_events(Path(info.path) / "events.jsonl", _limit(query))
            self._send_json(200, {"run_id": info.run_id, "events": events})
        elif action == "failures":
            self._send_json(200, _failure_records(info))
        elif action == "spend":
            self._send_json(200, _spend_report(info))
        elif action == "verify":
            self._send_json(200, _verify_run(info))
        elif action == "lineage":
            self._send_json(200, _lineage_report(info))
        else:
            self._not_found()


def _handler_for(registry: Registry) -> type[_EvalHandler]:
    return type("EvalHandler", (_EvalHandler,), {"registry": registry})


def make_server(
    root: Path, host: str = "127.0.0.1", port: int = 0
) -> tuple[ThreadingHTTPServer, str]:
    """Bind the eval API and return ``(server, url)`` without serving yet."""
    server = ThreadingHTTPServer((host, port), _handler_for(Registry(root)))
    bound_port = server.server_address[1]
    display_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    return server, f"http://{display_host}:{bound_port}"


def serve(root: Path, host: str = "127.0.0.1", port: int = 8787) -> None:
    """Run the eval API (blocking) until interrupted, printing its URL."""
    server, url = make_server(root, host=host, port=port)
    print(f"Black Box eval API listening on {url}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
