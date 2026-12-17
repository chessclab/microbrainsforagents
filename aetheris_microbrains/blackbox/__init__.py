"""Black Box: flight recorder, eval gate and failure database for self-modifying agents."""

from . import adapters, budget, budget_guard, consolidate, failuredb, judge, mcp_server, reconcile, replay, report, sandbox, serve, signing, ui, verdicts, workspace, wrap
from .failuredb import db as failuredb_db, taxonomy as failuredb_taxonomy
from .events import Actor, Event, EventKind, SCHEMA_VERSION, canonical_json, sha256_text
from .log import ChainError, EventLog
from .recorder import Recorder
from .sandbox.policy import SandboxPolicy, SandboxResult
from .store import BlobStore, Index

__all__ = [
    "Actor",
    "BlobStore",
    "ChainError",
    "Event",
    "EventKind",
    "EventLog",
    "Index",
    "Recorder",
    "SCHEMA_VERSION",
    "SandboxPolicy",
    "SandboxResult",
    "adapters",
    "budget",
    "budget_guard",
    "canonical_json",
    "consolidate",
    "failuredb",
    "judge",
    "mcp_server",
    "reconcile",
    "replay",
    "report",
    "sandbox",
    "serve",
    "sha256_text",
    "signing",
    "ui",
    "verdicts",
    "workspace",
    "wrap",
]
