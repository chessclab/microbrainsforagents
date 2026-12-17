"""Pure-stdlib Model Context Protocol (MCP) stdio server for Black Box."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from .failuredb import FailureDB
from .log import ChainError, EventLog
from .report import _run_spend
from .serve import Registry
from .store import Index
from .workspace import check_fix, sync_workspace

__all__ = ["MCPServer"]

_TOOLS: list[dict[str, Any]] = [
    {
        "name": "bb_list_runs",
        "description": "List all recorded Black Box runs under the workspace root.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "bb_verify_run",
        "description": "Verify the hash chain of a specific Black Box run.",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        },
    },
    {
        "name": "bb_search_failures",
        "description": "Search recorded failure signatures across the workspace FailureDB.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": ""},
                "limit": {"type": "integer", "default": 20},
            },
        },
    },
    {
        "name": "bb_check_fix",
        "description": "Check whether a proposed fix has already failed for a failure signature or query.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "signature_or_query": {"type": "string"},
                "proposed_fix": {"type": "string"},
            },
            "required": ["signature_or_query", "proposed_fix"],
        },
    },
    {
        "name": "bb_budget_status",
        "description": "Return token, USD, and compute spend totals for a run.",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        },
    },
]


def _jsonrpc_ok(req_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _jsonrpc_error(req_id: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def _tool_result(payload: Any, *, is_error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, indent=2, ensure_ascii=False)
    return {"content": [{"type": "text", "text": text}], "isError": is_error}


class MCPServer:
    """Newline-delimited JSON-RPC 2.0 MCP server exposing Black Box tools."""

    def __init__(self, root: Path | str, db_path: Path | str | None = None) -> None:
        self.root = Path(root)
        self.db_path = Path(db_path) if db_path is not None else self.root / "workspace.db"

    def _ensure_workspace_db(self) -> Path:
        if not self.db_path.is_file():
            sync_workspace(self.root, self.db_path)
        return self.db_path

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "bb_list_runs":
            runs = [info.model_dump(mode="json") for info in Registry(self.root).runs()]
            return _tool_result({"runs": runs})

        if name == "bb_verify_run":
            run_id = str(args.get("run_id") or "")
            info = Registry(self.root).run(run_id)
            if info is None:
                return _tool_result(f"unknown run: {run_id}", is_error=True)
            log = EventLog(Path(info.path) / "events.jsonl")
            try:
                count = log.verify()
            except ChainError as exc:
                return _tool_result({"run_id": run_id, "ok": False, "events": 0, "error": str(exc)})
            return _tool_result({"run_id": run_id, "ok": True, "events": count, "error": None})

        if name == "bb_search_failures":
            query = str(args.get("query") or "")
            limit = int(args.get("limit") or 20)
            db = self._ensure_workspace_db()
            with Index(db) as index:
                records = [r.model_dump(mode="json") for r in FailureDB(index).search(query, limit=limit)]
            return _tool_result({"failures": records})

        if name == "bb_check_fix":
            sig_or_query = str(args.get("signature_or_query") or "")
            proposed_fix = str(args.get("proposed_fix") or "")
            if not sig_or_query or not proposed_fix:
                return _tool_result(
                    "signature_or_query and proposed_fix are required", is_error=True
                )
            db = self._ensure_workspace_db()
            result = check_fix(db, sig_or_query, proposed_fix)
            return _tool_result(result.model_dump(mode="json"))

        if name == "bb_budget_status":
            run_id = str(args.get("run_id") or "")
            info = Registry(self.root).run(run_id)
            if info is None:
                return _tool_result(f"unknown run: {run_id}", is_error=True)
            run_dir = Path(info.path)
            events = list(EventLog(run_dir / "events.jsonl").iter_events())
            spend = _run_spend(run_dir, info.run_id, events)
            return _tool_result({"run_id": info.run_id, "spend": spend})

        raise KeyError(f"unknown tool: {name}")

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 request or notification."""
        req_id = message.get("id")
        method = message.get("method")
        params = message.get("params")
        if not isinstance(params, dict):
            params = {}

        if req_id is None and isinstance(method, str) and method.startswith("notifications/"):
            return None

        if method == "initialize":
            return _jsonrpc_ok(
                req_id,
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "blackbox-mcp", "version": "0.1.0"},
                },
            )
        if method == "ping":
            return _jsonrpc_ok(req_id, {})
        if method == "tools/list":
            return _jsonrpc_ok(req_id, {"tools": _TOOLS})
        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments")
            if not isinstance(name, str) or not name:
                return _jsonrpc_error(req_id, -32602, "missing tool name")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return _jsonrpc_error(req_id, -32602, "arguments must be an object")
            try:
                return _jsonrpc_ok(req_id, self._call_tool(name, arguments))
            except KeyError as exc:
                return _jsonrpc_error(req_id, -32601, str(exc))
            except Exception as exc:  # noqa: BLE001
                return _jsonrpc_ok(req_id, _tool_result(str(exc), is_error=True))

        if req_id is None:
            return None
        return _jsonrpc_error(req_id, -32601, f"method not found: {method}")

    def run_stdio(
        self,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Serve JSON-RPC 2.0 messages over newline-delimited stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except ValueError as exc:
                resp = _jsonrpc_error(None, -32700, f"parse error: {exc}")
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue
            if not isinstance(msg, dict):
                resp = _jsonrpc_error(None, -32600, "invalid request")
                out_stream.write(json.dumps(resp, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue
            response = self.handle_message(msg)
            if response is not None:
                out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                out_stream.flush()
