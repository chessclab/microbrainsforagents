"""Foreground pilot for explicitly trusted, cooperative leaf Python scripts only."""

import asyncio
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid
from .adapters.hypervisor import unique, require
from .coordination import Coordinator
from .events import EventKind as K, Actor
from .recorder import Recorder
from ..core.runtime_paths import file_lock

MAX_FRAME = 16384
OPS = {"budget.status", "memory.recall"}


def decode(line):
    require(len(line) <= MAX_FRAME and line.endswith(b"\n"))
    msg = json.loads(line.decode("utf8"), object_pairs_hook=unique)
    require(isinstance(msg, dict) and set(msg) == {"v", "id", "op", "args"})
    require(
        type(msg["v"]) is int
        and msg["v"] == 1
        and type(msg["id"]) is int
        and 0 <= msg["id"] < 2**53
    )
    require(isinstance(msg["op"], str) and isinstance(msg["args"], dict))
    return msg


async def run_worker(script, agent, root, rec, coord, seconds, authorize):
    generation = uuid.uuid4().hex
    base = dict(agent_id=agent, generation=generation)

    def note(event, **fields):
        rec.record(K.NOTE, dict(base, event=event, **fields), actor=Actor.SYSTEM)

    env = {
        k: os.environ[k]
        for k in ("SystemRoot", "WINDIR", "TEMP", "TMP", "LANG")
        if k in os.environ
    }
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-I",
            "-B",
            "-u",
            str(script),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=MAX_FRAME,
            cwd=root,
            env=env,
        )
    except OSError:
        note("spawn.error")
        return "failed"

    async def serve():
        seen = set()
        for _ in range(256):
            try:
                line = await proc.stdout.readline()
            except (asyncio.LimitOverrunError, ValueError):
                note("protocol.error")
                try:
                    proc.stdin.write(b'{"v":1,"ok":false,"error":"protocol"}\n')
                    await proc.stdin.drain()
                except (OSError, RuntimeError):
                    pass
                return "frame_limit"
            if not line:
                return "exited" if await proc.wait() == 0 else "failed"
            try:
                msg = decode(line)
                request = str(msg["id"])
                require(request not in seen)
                seen.add(request)
            except (ValueError, TypeError, RecursionError):
                note("protocol.error")
                proc.stdin.write(b'{"v":1,"ok":false,"error":"protocol"}\n')
                await proc.stdin.drain()
                continue
            op = msg["op"]
            args = msg["args"]
            info = dict(base, request_id=request, op=op if op in OPS else "unsupported")
            started = time.monotonic_ns()
            rec.record(K.TOOL_CALL, dict(info, event="hypercall"))
            ok = denied = False
            value = None
            try:
                if op not in OPS or authorize(agent, op) is not True:
                    raise PermissionError
                if op == "budget.status":
                    require(not args)
                else:
                    require(
                        set(args) == {"query"}
                        and isinstance(args["query"], str)
                        and 0 < len(args["query"]) <= 256
                    )
                if not coord.reserve(agent, generation, request, msg, {"calls": 1}):
                    raise PermissionError
                try:
                    if op == "budget.status":
                        value = coord.status(agent)
                    else:
                        from ..recall.store import search

                        value = await asyncio.to_thread(
                            search,
                            root,
                            args["query"],
                            approved=True,
                            tokens=200,
                            limit=3,
                        )
                    require(len(json.dumps(value)) <= MAX_FRAME - 256)
                    ok = True
                finally:
                    coord.settle(agent, generation, request, {"calls": 1})
                    rec.record(
                        K.BUDGET,
                        dict(info, host_measured=True, unit="calls", amount=1, calls=1),
                        actor=Actor.SYSTEM,
                    )
            except PermissionError:
                denied = True
            except (ValueError, TypeError, OSError, RuntimeError, ImportError):
                pass
            rec.record(
                K.TOOL_RESULT,
                dict(
                    info,
                    event="hypercall.result",
                    ok=ok,
                    denied=denied,
                    elapsed_ns=time.monotonic_ns() - started,
                ),
            )
            proc.stdin.write(
                (
                    json.dumps(
                        dict(
                            v=1,
                            id=msg["id"],
                            ok=ok,
                            denied=denied,
                            result=value if ok else None,
                        )
                    )
                    + "\n"
                ).encode()
            )
            await proc.stdin.drain()
        return "frame_limit"

    status = "cancelled"
    try:
        note("agent.start")
        status = await asyncio.wait_for(serve(), timeout=seconds)
    except asyncio.TimeoutError:
        status = "timeout"
    except (OSError, ValueError, RuntimeError, asyncio.LimitOverrunError):
        status = "failed"
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        # Drain the bounded pipe on cancellation so wait cannot deadlock.
        await proc.communicate()
        note("agent.exit", status=status, exit_code=proc.returncode)
    return status


async def pilot(
    workspace, run_dir, scripts, *, calls=16, per_agent=8, seconds=10, authorize=None
):
    """Trusted leaf processes, no descendants. The host supplies live authorization."""
    root = Path(workspace).resolve(strict=True)
    scripts = [Path(s).resolve(strict=True) for s in scripts]
    require(
        root.is_dir()
        and 1 <= len(scripts) <= 8
        and all(s.is_file() and s.suffix == ".py" for s in scripts)
    )
    require(math.isfinite(seconds) and 0 < seconds <= 300)
    dest = Path(run_dir).absolute()
    with file_lock(dest):
        dest.mkdir(parents=True, exist_ok=False)
    agents = {f"worker-{i}": {"calls": per_agent} for i in range(len(scripts))}
    if authorize is None:

        def authorize(agent, op):
            return op == "budget.status"

    with Recorder.open(
        dest, agent="worker-pilot", metadata={"external_observation": True}
    ) as rec:
        coord = Coordinator(
            dest / "reservations.db", rec.run_id, {"calls": calls}, agents
        )
        tasks = [
            asyncio.create_task(run_worker(s, a, root, rec, coord, seconds, authorize))
            for a, s in zip(agents, scripts)
        ]
        try:
            statuses = await asyncio.gather(*tasks)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        return dict(zip(agents, statuses))


def register(sub):
    p = sub.add_parser(
        "workers", help="Run explicitly trusted leaf Python scripts without isolation"
    )
    p.add_argument("--trusted-script", type=Path, action="append", required=True)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--seconds", type=float, default=10)
    p.add_argument("--calls", type=int, default=16)
    p.add_argument("--per-agent", type=int, default=8)
    p.add_argument("--allow-approved-recall", action="store_true")
    p.set_defaults(func=command)


def command(args):
    try:
        result = asyncio.run(
            pilot(
                args.workspace,
                args.run_dir,
                args.trusted_script,
                calls=args.calls,
                per_agent=args.per_agent,
                seconds=args.seconds,
                authorize=lambda agent, op: (
                    op == "budget.status"
                    or (op == "memory.recall" and args.allow_approved_recall)
                ),
            )
        )
    except (ValueError, OSError, RuntimeError):
        print(json.dumps({"error": "worker pilot unavailable"}))
        return 2
    print(json.dumps(result))
    return int(any(status != "exited" for status in result.values()))
