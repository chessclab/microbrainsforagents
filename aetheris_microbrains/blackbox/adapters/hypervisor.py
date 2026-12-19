"""One-way import of bounded, untrusted cooperative-worker audit records."""

import json
import math
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from ...core.runtime_paths import file_lock
from ...evidence_snapshot import (
    Actor,
    WireEvent,
    EventKind as K,
    verify_chain,
    snapshot,
)
from ..recorder import Recorder

MAX_BYTES = 8 << 20
MAX_LINES = 4998
MAX_LINE = 64 << 10
VERSION = "hv1"
KINDS = {
    "run.start": K.RUN_START,
    "run.end": K.RUN_END,
    "run.error": K.RUN_ERROR,
    "agent.start": K.NOTE,
    "agent.exit": K.NOTE,
    "spawn.error": K.RUN_ERROR,
    "protocol.error": K.NOTE,
    "budget.exhausted": K.BUDGET,
    "hypercall": K.TOOL_CALL,
    "hypercall.result": K.TOOL_RESULT,
}


def require(condition):
    if not condition:
        raise ValueError("invalid audit shape")


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs))
    return obj


def finite(s):
    x = float(s)
    require(math.isfinite(x))
    return x


def token(s):
    return isinstance(s, str) and 0 < len(s) <= 128


def preflight(source):
    path = Path(source)
    require(path.is_file() and path.stat().st_size <= MAX_BYTES)
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES and raw.count(b"\n") <= MAX_LINES)
    lines = raw.split(b"\n")
    if lines[-1] == b"":
        lines.pop()
    require(
        2 <= len(lines) <= MAX_LINES
        and all(0 < len(line) <= MAX_LINE for line in lines)
    )
    digest = sha256(raw).hexdigest()
    events = []
    ids = set()
    rows = []
    for n, line in enumerate(lines, 1):
        try:
            text = line.decode("utf8")
            json.loads(
                text,
                object_pairs_hook=unique,
                parse_float=finite,
                parse_constant=finite,
            )
            e = WireEvent.model_validate_json(text)
            require(
                token(e.event_id)
                and token(e.run_id)
                and e.event_id not in ids
                and math.isfinite(e.ts)
            )
            ids.add(e.event_id)
            p = e.payload
            tag = p["event"]
            require(
                KINDS[tag] == e.kind
                and (n == 1) == (tag == "run.start")
                and (n == len(lines)) == (tag == "run.end")
            )
            who = p.get("agent_id")
            if tag == "run.start":
                if "max_parallel" in p:
                    require(type(p["max_parallel"]) is int and p["max_parallel"] > 0)
                agents = p["agents"]
                require(
                    isinstance(agents, list)
                    and 0 < len(agents) <= 512
                    and all(map(token, agents))
                    and len(set(agents)) == len(agents)
                )
                roster = {a: sha256((digest + a).encode()).hexdigest() for a in agents}
            if tag == "run.end":
                require(type(p["agents"]) is int and p["agents"] == len(roster))
            out = dict(
                external_observation=True,
                event=tag,
                source_seq=e.seq,
                source_hash=e.hash,
                source_ts=e.ts,
            )
            if tag.startswith("run."):
                require(e.actor == Actor.SYSTEM and who is None and not e.refs)
            else:
                require(
                    e.actor == Actor.AGENT and who in roster and e.refs in ([], [who])
                )
                out["agent_id"] = roster[who]
            if tag in ("spawn.error", "protocol.error", "run.error"):
                require(token(p["error"]))
            if tag == "budget.exhausted":
                require(isinstance(p["reason"], str) and bool(p["reason"]))
            if tag == "hypercall":
                require(token(p["op"]) and isinstance(p.get("args_summary", {}), dict))
                out["op"] = (
                    p["op"]
                    if p["op"]
                    in (
                        "shell",
                        "fs.read",
                        "fs.write",
                        "memory.recall",
                        "memory.remember",
                        "budget.status",
                    )
                    else "other"
                )
            if tag == "hypercall.result":
                require(
                    type(p["ok"]) is bool
                    and type(p["denied"]) is bool
                    and not (p["ok"] and p["denied"])
                )
                out.update(ok=p["ok"], denied=p["denied"])
            if tag == "agent.exit":
                require(
                    token(p["status"])
                    and (
                        p.get("exit_code") is None
                        or (
                            type(p["exit_code"]) is int
                            and -(2**31) <= p["exit_code"] < 2**32
                        )
                    )
                )
                out["status"] = (
                    p["status"]
                    if p["status"]
                    in ("exited", "killed", "failed", "terminated", "completed")
                    else "other"
                )
                out["exit_code"] = p.get("exit_code")
            events.append(e)
            rows.append(
                (
                    K.NOTE if tag.startswith("run.") or e.kind == K.BUDGET else e.kind,
                    out,
                )
            )
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
            raise ValueError(f"invalid audit line {n}") from exc
    try:
        verify_chain(events)
    except (RecursionError, UnicodeError) as exc:
        raise ValueError("invalid audit encoding") from exc
    return dict(
        source_digest=digest,
        source_head=events[-1].hash,
        source_schema=events[0].schema_version,
        external_observation=True,
        adapter_revision=VERSION,
        roster=list(roster.values()),
    ), rows


class HypervisorAdapter:
    """Own staging so no Recorder can be opened before source validation."""

    @staticmethod
    def publish(source, destination):
        meta, rows = preflight(source)
        dest = Path(destination).absolute()
        parent = dest.parent
        if dest.name in ("", ".", ".."):
            raise ValueError("invalid destination")
        parent.mkdir(parents=True, exist_ok=True)
        run_id = VERSION + "-" + meta["source_digest"]
        with file_lock(parent / "hv-import"):
            if dest.is_symlink() or os.path.lexists(dest) and not dest.is_dir():
                raise ValueError("invalid destination")
            for other in parent.iterdir():
                if not other.is_dir() or other.is_symlink():
                    continue
                manifest = other / "manifest.json"
                if other != dest:
                    if (
                        manifest.is_symlink()
                        or not manifest.is_file()
                        or manifest.stat().st_size > MAX_BYTES
                    ):
                        continue
                    try:
                        info = json.loads(manifest.read_bytes())
                    except (ValueError, RecursionError):
                        continue
                    if not isinstance(info, dict) or info.get("run_id") != run_id:
                        continue
                events, _, _ = snapshot(other, forensic=True, max_bytes=MAX_BYTES)
                require(
                    events[0].run_id == run_id
                    and all(events[0].payload.get(k) == v for k, v in meta.items())
                    and all(not e.refs and e.actor == Actor.AGENT for e in events[1:-1])
                    and [(e.kind, e.payload) for e in events[1:-1]] == rows
                    and events[-1].kind == K.RUN_END
                )
                return dict(
                    run_id=run_id,
                    path=str(other),
                    external_observation=True,
                    created=False,
                )
            with TemporaryDirectory(dir=parent, prefix=".hv-") as tmp:
                stage = Path(tmp) / "run"
                with Recorder.open(
                    stage, agent="hypervisor", run_id=run_id, metadata=meta
                ) as recorder:
                    recorder.index.add_run(
                        run_id, "hypervisor", recorder.log.last.ts, str(dest)
                    )
                    for kind, data in rows:
                        recorder.record(kind, data, actor=Actor.AGENT)
                snapshot(stage, forensic=True, max_bytes=MAX_BYTES)
                stage.rename(dest)
            return dict(
                run_id=run_id, path=str(dest), external_observation=True, created=True
            )
